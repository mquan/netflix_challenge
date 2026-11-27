"""Estimate changes in movie affinity around a query date from original training ratings."""
from pathlib import Path

import numpy as np

import own_neighbor_experiment as ne
import own_session_moments as session
import own_supported_stack as stable

OUT = Path('artifacts/own-recent-taste-20261127')
PARENT = Path('experiments/OWN-calibration-peer-union-20261127.json')
DESCRIPTION = ('Compare same-day, prior 60-day, and following 60-day exposure and '
               'star-weighted affinity to the lifetime profile along eight own co-rating '
               'graph axes. Fit the standard fold-excluded residual correction and gate.')


class Design(session.Design):
    def features(self, data, probe, queries, users):
        folder = ne.ROOT/'own-session-latent-20261126'
        manifest = stable.read(folder/'graph.json')
        path = folder/'graph-coordinates.npy'
        assert not manifest['uses_rating_values'] and ne.sha(path) == manifest['embedding_sha256']
        emb = np.load(path)[:, -8:].clip(-4, 4)
        movie = np.r_[probe['item'], queries['item']].astype(int)-1
        days = np.r_[probe['day'], queries['day']]
        order = np.argsort(users, kind='stable')
        offsets = data['train_offsets']
        query_offsets = np.r_[0, np.bincount(users, minlength=data['users']).cumsum()]
        result = np.zeros((len(users), 9), 'f')
        for start in range(0, data['users'], 512):
            end = min(start+512, data['users'])
            lo, hi = map(int, offsets[[start, end]])
            if hi == lo:
                continue
            count = np.diff(offsets[start:end+1]).astype(int)
            uid = np.repeat(np.arange(end-start), count)
            keys = uid*65536 + data['train_days'][lo:hi].astype(int)
            idx = keys.argsort(kind='stable')
            keys = keys[idx]
            stars = data['train_ratings'][lo:hi][idx]
            means = np.bincount(uid, stars, minlength=len(count))/np.maximum(count, 1)
            v = emb[data['train_items'][lo:hi][idx].astype(int)-1]
            rows = order[query_offsets[start]:query_offsets[end]]
            u = users[rows].astype(int)-start
            target = emb[movie[rows]]
            q = u*65536 + days[rows].astype(int)
            begin = offsets[start:end].astype(int)[u]-lo
            finish = begin+count[u]
            left = np.searchsorted(keys, q)
            right = np.searchsorted(keys, q, side='right')
            windows = [(left, right), (np.maximum(begin, np.searchsorted(keys, q-60)), left),
                       (right, np.minimum(finish, np.searchsorted(keys, q+61)))]
            for k, values in enumerate((v, v*(stars-means[uid])[:, None])):
                prefix = np.empty((len(values)+1, values.shape[1]), dtype=float)
                prefix[0] = 0
                np.cumsum(values, axis=0, out=prefix[1:])
                lifetime = (prefix[finish]-prefix[begin])/np.maximum(count[u, None], 1)
                for j, (a, b) in enumerate(windows):
                    n = b-a
                    change = (prefix[b]-prefix[a]-n[:, None]*lifetime)/(n[:, None]+8)
                    result[rows, 3*j+k] = np.einsum('ij,ij->i', change, target)/8
                    if k == 0:
                        result[rows, 3*j+2] = np.log1p(n)/4
        assert np.isfinite(result).all()
        return result

    def block(self, rows):
        anchor = self.anchor[rows]
        score = anchor-3.5
        x = self.x[rows].astype(float)
        return np.column_stack((np.ones(len(rows)), score, x, x*score[:, None],
                                x[:, ::3]*x[:, 1::3], x[:, 1::3]*x[:, 2::3])), anchor


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
