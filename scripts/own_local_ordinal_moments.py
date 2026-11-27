"""Local changes in user rating thresholds after accounting for the movies being rated."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-local-ordinal-20261127')
PARENT = Path('experiments/OWN-popularity-response-20261127.json')
DESCRIPTION = ('Use original training ratings to estimate movie probabilities of exceeding the '
               'four star thresholds, leaving out the current training observation. Compare a '
               'user’s deviations from those probabilities on the query day and within 45 days '
               'with their lifetime deviations. Match residuals on these shifts, target movie '
               'probabilities and forecast level using the standard held-user ridge correction.')


class Design(session.Design):
    def features(self, data, probe, queries, users):
        limits = np.arange(1, 5)
        movie = data['train_items']
        rating = data['train_ratings']
        hist = np.zeros((data['items']+1, 5))
        for lo in range(0, len(movie), 500000):
            sl = slice(lo, lo+500000)
            key = 5*movie[sl].astype(int)+rating[sl]-1
            hist += np.bincount(key, minlength=hist.size).reshape(hist.shape)
        count = hist.sum(axis=1)
        hits = np.cumsum(hist[:, ::-1], axis=1)[:, -2::-1]
        prior = hits.sum(axis=0)/count.sum()
        totals = hits+12*prior
        target = np.r_[probe['item'], queries['item']]
        self.prob = ((totals/(count[:, None]+12))[target]).astype('f')
        days = np.r_[probe['day'], queries['day']]
        order = np.argsort(users, kind='stable')
        qoff = np.r_[0, np.bincount(users, minlength=data['users']).cumsum()]
        off = data['train_offsets']
        result = np.zeros((len(users), 8), 'f')
        for start in range(0, data['users'], 1024):
            end = min(start+1024, data['users'])
            lo, hi = map(int, off[[start, end]])
            if lo == hi:
                continue
            n = np.diff(off[start:end+1]).astype(int)
            key = np.repeat(np.arange(len(n)), n)*65536+data['train_days'][lo:hi].astype(int)
            idx = np.argsort(key, kind='stable')
            key = key[idx]
            film = movie[lo:hi][idx]
            observed = rating[lo:hi][idx, None] > limits
            residual = observed-(totals[film]-observed)/(count[film, None]+11)
            prefix = np.empty((hi-lo+1, 4))
            prefix[0] = 0
            np.cumsum(residual, axis=0, out=prefix[1:])
            rows = order[qoff[start]:qoff[end]]
            u = users[rows].astype(int)-start
            begin = off[start:end].astype(int)[u]-lo
            finish = begin+n[u]
            lifetime = (prefix[finish]-prefix[begin])/(n[u, None]+6)
            q = u*65536+days[rows]
            for j, radius in enumerate((0, 45)):
                a = np.maximum(begin, np.searchsorted(key, q-radius))
                b = np.minimum(finish, np.searchsorted(key, q+radius, side='right'))
                ns = (b-a)[:, None]
                result[rows, j*4:j*4+4] = (prefix[b]-prefix[a]-ns*lifetime)/(ns+6)
        return result

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        p = self.prob[rows].astype(float)
        return np.column_stack((np.ones(len(rows)), z, p, x, z[:, None]*x,
                                x[:, :4]*p, x[:, 4:]*p, x[:, :4]*x[:, 4:])), a


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
