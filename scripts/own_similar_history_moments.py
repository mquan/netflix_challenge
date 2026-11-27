"""Estimate user affinity and support among movies with similar co-rating profiles."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-similar-history-20261127')
PARENT = Path('experiments/OWN-local-calibration-weights-20261127.json')
DESCRIPTION = ('Partition movie co-rating coordinates with six seeded random-hyperplane hash '
               'tables of four bits each. Within matching buckets, estimate a user’s rating bias '
               'after subtracting leave-one-out movie means and their overall bias. Summarize '
               'support, mean and variation across tables. Use original training ratings and '
               'the established cross-user development gate.')


class Design(session.Design):
    def embedding(self, data):
        folder = session.ne.ROOT/'own-session-latent-20261126'
        path = folder/'graph-coordinates.npy'
        manifest = session.stable.read(folder/'graph.json')
        assert not manifest['uses_rating_values'] and session.ne.sha(path)==manifest['embedding_sha256']
        return np.load(path)

    def features(self, data, probe, queries, users):
        emb = self.embedding(data)
        projections = np.random.default_rng(31473).normal(size=(emb.shape[1], 24))
        bits = ((emb@projections)>0).reshape(-1, 6, 4)
        buckets = (bits@np.array([1, 2, 4, 8])).astype('u1')
        movie = data['train_items']
        rating = data['train_ratings']
        size = data['items']+1
        total, count = np.zeros((2, size))
        for a in range(0, len(movie), 500000):
            sl = slice(a, a+500000)
            total += np.bincount(movie[sl], weights=rating[sl], minlength=size)
            count += np.bincount(movie[sl], minlength=size)
        target = np.r_[probe['item'], queries['item']].astype(int)-1
        order = np.argsort(users, kind='stable')
        qoff = np.r_[0, np.bincount(users, minlength=data['users']).cumsum()]
        off = data['train_offsets']
        result = np.zeros((len(users), 8), 'f')
        for start in range(0, data['users'], 1024):
            end = min(start+1024, data['users'])
            lo, hi = map(int, off[[start, end]])
            n = np.diff(off[start:end+1]).astype(int)
            u = np.repeat(np.arange(len(n)), n)
            m = movie[lo:hi].astype(int)
            r = rating[lo:hi]
            residual = r-(total[m]-r+35)/(count[m]+9)
            personal = np.bincount(u, weights=residual, minlength=len(n))/(n+8)
            rows = order[qoff[start]:qoff[end]]
            qu = users[rows].astype(int)-start
            tables = []
            for k in range(6):
                key = u*16+buckets[m-1, k]
                ix = qu*16+buckets[target[rows], k]
                num = np.bincount(key, minlength=len(n)*16)[ix]
                s = np.bincount(key, weights=residual, minlength=len(n)*16)[ix]
                mass = num/(num+8)
                tables.append(((s-num*personal[qu])/(num+8), mass))
            local, mass = np.array(tables).transpose(1, 2, 0)
            wt = mass.sum(1)
            avg = local.mean(1)
            result[rows] = np.column_stack((avg, local.std(1), mass.mean(1), mass.std(1),
                                      (local*mass).sum(1)/(wt+.1), local.min(1), local.max(1),
                                      personal[qu]))
        return result

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        return np.column_stack((np.ones(len(rows)), z, x, x*z[:, None], x*x[:, 2, None],
                                x[:, 0]*x[:, 1], x[:, 0]*x[:, 7])), a


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
