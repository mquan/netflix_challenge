"""Calibrate predictions by each user's day-of-week rating habits."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-weekly-habits-20261127')
PARENT = Path('experiments/OWN-local-ordinal-20261127.json')
DESCRIPTION = ('Compare user and movie ratings for the query weekday against lifetime ratings. '
               'Estimate user weekday bias after subtracting leave-one-out movie means. Include weekday '
               'exposure and interaction with movie weekday demand. Use only original training stars '
               'and the standard held-user calibration gate.')


class Design(session.Design):
    def features(self, data, probe, queries, users):
        movie = data['train_items']
        rating = data['train_ratings']
        days = data['train_days']
        size = data['items']+1
        count, total = np.zeros((2, size*7))
        for a in range(0, len(movie), 500000):
            sl = slice(a, a+500000)
            key = movie[sl].astype(int)*7+days[sl]%7
            count += np.bincount(key, minlength=size*7)
            total += np.bincount(key, weights=rating[sl], minlength=size*7)
        count = count.reshape(-1, 7)
        total = total.reshape(-1, 7)
        nmovie = count.sum(1)
        smovie = total.sum(1)
        avg = (smovie+35)/(nmovie+10)
        self.movie_bias = (total-count*avg[:, None])/(count+20)
        self.movie_freq = (7*count+14)/(nmovie[:, None]+14)
        self.habits = np.zeros((data['users'], 7, 3), 'f')
        off = data['train_offsets']
        for start in range(0, data['users'], 1024):
            end = min(start+1024, data['users'])
            lo, hi = map(int, off[[start, end]])
            n = np.diff(off[start:end+1]).astype(int)
            u = np.repeat(np.arange(len(n)), n)
            key = u*7+days[lo:hi]%7
            m = movie[lo:hi]
            r = rating[lo:hi]
            resid = r-(smovie[m]-r+35)/(nmovie[m]+9)
            def by_day(values):
                return np.bincount(key, weights=values, minlength=len(n)*7).reshape(-1, 7)
            freq = by_day(None)
            for i, vals in enumerate((resid, (r==1)|(r==5))):
                sums = by_day(vals)
                shift = sums-freq*(sums.sum(1)/n.clip(1))[:, None]
                self.habits[start:end, :, i] = shift/(freq+8)
            self.habits[start:end, :, 2] = (7*freq+7)/(n[:, None]+7)
        self.users = users
        self.movie = np.r_[probe['item'], queries['item']]
        self.day = np.r_[probe['day'], queries['day']]%7

    def block(self, rows):
        u, m, d = self.users[rows], self.movie[rows], self.day[rows]
        a = self.anchor[rows]
        z = a-3.5
        h = self.habits[u, d].astype(float)
        v = np.column_stack((self.movie_bias[m, d], self.movie_freq[m, d]-1, h))
        indicator = (d[:, None]==np.arange(7))
        return np.column_stack((np.ones(len(rows)), z, v, v*z[:, None], indicator,
                    indicator*z[:, None], h*self.movie_bias[m, d, None],
                    h*(self.movie_freq[m, d, None]-1))), a


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
