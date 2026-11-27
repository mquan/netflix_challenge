"""Test within-user ordering of query movies across independent families of own predictors."""
from pathlib import Path
import numpy as np
import own_slate_moments as slate
import own_nonlinear_moments as nonlinear
from own_forecast_moments import ne, stable

OUT = Path('artifacts/own-relative-rank-20261127')
PARENT = Path('experiments/OWN-cosine-affinity-20261127.json')
DESCRIPTION = ('Compare the common anchor, J3 factor model, K1 user-neighborhood model and local '
               'Gaussian process on the relative ordering of a user’s other query addresses. '
               'Estimate cross-family rank, disagreement, margin and same-day rank. Use only '
               'address information and original-history forecasts, then apply the held-user gate.')


class Design(slate.Design):
    def __init__(self):
        super().__init__()
        src = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
        assert not src['query_outcomes_read']
        j = src['models']['J3-joint128-reg005']
        gp = stable.read(Path('experiments/OWN-profile-gp-20261127.json'))
        knn = stable.read(Path('experiments/OWN-k1-session-20261127.json'))
        read = nonlinear.refit.read_float
        self.views = [self.anchor,read(j['vector'],j['vector_sha256']),
                      read(nonlinear.refit.knn.OUT/'combined.f32',knn['raw_vector_sha256']),
                      read(ne.ROOT/'own-gp-contrast-20261127/gp.1.f32',gp['raw_sha256'])]
        assert all(len(v)==len(self.anchor) for v in self.views)

    def block(self, rows):
        c = self.c
        grid = c.grid[c.u[rows]]
        valid = (grid>=0)&(grid!=rows[:,None])
        ids = grid.clip(min=0)
        count = valid.sum(1)
        den = count.clip(1)
        same = valid&(c.day[ids]==c.day[rows,None])
        rank, margin, votes = [], [], []
        for v in self.views:
            delta = v[rows,None]-v[ids]
            vote = np.sign(delta)
            votes.append(vote)
            rank.append((valid*vote).sum(1)/den)
            margin.append((valid*np.tanh(2*delta)).sum(1)/den)
        support = np.mean(votes,axis=0)
        a = self.anchor[rows]
        z = a-3.5
        x = np.column_stack((np.column_stack(rank),np.column_stack(margin),
            (same*support).sum(1)/same.sum(1).clip(1), (valid*abs(support)).sum(1)/den,
            (valid*(abs(support)==1)).sum(1)/den, np.std(rank,axis=0), count/8))
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],
                                x[:,:4]*x[:,9,None],x[:,:4]*x[:,12,None])),a


if __name__=='__main__':
    slate.session.run(Design,OUT,PARENT,DESCRIPTION)
