"""Measure how a user's star ratings change across movie popularity and polarization."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-popularity-response-20261127')
PARENT = Path('experiments/OWN-recent-taste-20261127.json')
DESCRIPTION = ('Estimate each user’s rating bias relative to the training movie mean in five '
               'popularity groups and five polarization groups. Use leave-one-rating-out movie '
               'statistics for historical examples. Shrink conditional user bias toward personal bias '
               'and match cross-user forecast residuals by bias, exposure and target group. '
               'Use the standard ridge, dose and four-fold improvement gate.')


def groups(n, variance):
    # Fixed cutoffs avoid learning category boundaries from the evaluation movies.
    return (np.searchsorted([200, 1000, 5000, 20000], n),
            np.searchsorted([.65, .85, 1., 1.2], variance))


class Design(session.Design):
    def features(self, data, probe, queries, users):
        movies = data['train_items']
        stars = data['train_ratings']
        size = data['items']+1
        count, total, squared = np.zeros((3, size))
        for a in range(0, len(stars), 500000):
            sl = slice(a, a+500000)
            items = movies[sl]
            r = stars[sl].astype(float)
            for acc, weights in ((count, None), (total, r), (squared, r*r)):
                acc += np.bincount(items, weights=weights, minlength=size)
        target = np.r_[probe['item'], queries['item']]
        movie_mean = (total+35)/(count+10)
        # Ten prior ratings with mean 3.5 and variance one.
        movie_var = (squared+132.5)/(count+10)-movie_mean**2
        target_groups = groups(count[target], movie_var[target])
        response = np.empty((data['users'], 2, 5, 2), 'f')
        offsets = data['train_offsets']
        for start in range(0, data['users'], 2048):
            end = min(start+2048, data['users'])
            lo, hi = map(int, offsets[[start, end]])
            n = np.diff(offsets[start:end+1]).astype(int)
            u = np.repeat(np.arange(len(n)), n)
            item = movies[lo:hi]
            r = stars[lo:hi].astype(float)
            c = count[item]-1
            avg = (total[item]-r+35)/(c+10)
            var = (squared[item]-r*r+132.5)/(c+10)-avg**2
            residual = r-avg
            bias = np.bincount(u, weights=residual, minlength=len(n))/(n+10)
            for axis, group in enumerate(groups(c, var)):
                key = u*5+group
                freq = np.bincount(key, minlength=5*len(n)).reshape(-1, 5)
                sums = np.bincount(key, weights=residual, minlength=5*len(n)).reshape(-1, 5)
                response[start:end, axis, :, 0] = (sums-freq*bias[:, None])/(freq+10)
                response[start:end, axis, :, 1] = (freq+1)/(n[:, None]+5)
        self.users = users
        self.response = response
        self.groups = np.array(target_groups, dtype='u1')
        return np.column_stack((np.log1p(count[target])/10, movie_mean[target]-3.5, movie_var[target])).astype('f')

    def block(self, rows):
        anchor = self.anchor[rows]
        z = anchor-3.5
        v = self.x[rows].astype(float)
        u = self.users[rows]
        cols = [np.ones(len(rows)), z, v]
        pairs = []
        for axis in range(2):
            g = self.groups[axis, rows]
            pair = self.response[u, axis, g].astype(float)
            pairs.append(pair)
            indicator = (g[:, None] == np.arange(5))
            cols.extend((pair, pair*z[:, None], pair*v[:, axis*2, None], indicator*pair[:, :1],
                         indicator*pair[:, 1:2]))
        cols.append(pairs[0]*pairs[1])
        return np.column_stack(cols), anchor


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
