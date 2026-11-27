"""Estimate a user's local rating-scale slope from other visible ratings in the query cohort."""
from pathlib import Path
import numpy as np
import own_peer_moments as peer

OUT = Path('artifacts/own-peer-scale-20261127')
PARENT = Path('experiments/OWN-popularity-response-20261127.json')
DESCRIPTION = ('Estimate the local scale and bias of each user’s observed peer ratings relative to '
               'their common own-model forecasts. Use uniform and 45-day exponential date weights. '
               'Fit features for dispersion, covariance, target extrapolation, and peer scale use. '
               'Exclude the target, reproduce role-specific peer visibility, and use the standard '
               'fold-excluded donor correction and four-fold gate.')


class Design(peer.Design):
    def __init__(self):
        super().__init__()
        self.n = self.c.n

    def block(self, rows):
        c = self.c
        peers = c.anchors[c.u[rows]]
        ids = peers.clip(min=0)
        mask = (peers >= 0) & (peers != rows[:, None])
        if self.mode == 1:
            mask &= c.seen[ids]
        else:
            assert self.mode == 2
        rating = c.rows['rating'][ids].astype(float)
        pred = self.anchor[ids]
        target = self.anchor[rows]
        error = rating-pred
        days = np.abs(c.day[ids].astype(int)-c.day[rows, None])
        activity = self.activity[c.u[rows]]
        cols = [np.ones(len(rows)), target-3.5, activity]
        for weight in (mask, mask*np.exp(-days/45)):
            mass = weight.sum(1)
            denom = mass.clip(1e-12)
            avg = (weight*pred).sum(1)/denom
            bias = (weight*error).sum(1)/denom
            dx = pred-avg[:, None]
            dy = error-bias[:, None]
            spread = (weight*dx*dx).sum(1)
            cov = (weight*dx*dy).sum(1)
            slope = cov/(1.5+spread)
            shift = (target-avg)*slope
            noise = (weight*dy*dy).sum(1)/(2+mass)
            support = mass/(2+mass)
            mean = bias*support
            endpoint = (weight*((rating==1)|(rating==5))).sum(1)/(2+mass)
            cols.extend((support, mean, slope, shift, shift*activity, shift*mean,
                         shift*support, noise, noise*(target-3.5), noise*mean,
                         endpoint, endpoint*(target-3.5), endpoint*mean))
        return np.column_stack(cols), target


if __name__ == '__main__':
    peer.run(Design, OUT, PARENT, DESCRIPTION)
