"""Match conditional forecast residuals using a fixed nonlinear basis of model disagreements."""
from pathlib import Path
import numpy as np
import own_forecast_moments as fm
import own_neighbor_experiment as ne
import own_cohort_refits as refit
import own_session_moments as session
import own_supported_stack as stable

OUT=Path('artifacts/own-nonlinear-moments-20261127')
PARENT=Path('experiments/OWN-neighbor-moments-20261127.json')
DESCRIPTION=('Use 64 deterministic soft thresholds on random projections of first-generation factor, '
    'history-network, RBM, GP and user-neighborhood disagreements, date, activity, popularity and level. '
    'Set centers and scales from original Probe forecast covariates only. Match conditional residuals '
    'from disjoint donor users and within-fold unlabeled forecasts, at ridge .0025 per row, 35% dose '
    'and a .063 cap. Require lower pooled error and at least four improving user folds.')


class Design(fm.Design):
    def __init__(self):
        super().__init__()
        gp=stable.read(Path('experiments/OWN-profile-gp-20261127.json'))
        knn=stable.read(Path('experiments/OWN-k1-session-20261127.json'))
        self.gp=refit.read_float(ne.ROOT/'own-gp-contrast-20261127/gp.1.f32',gp['raw_sha256'])
        self.knn=refit.read_float(refit.knn.OUT/'combined.f32',knn['raw_vector_sha256'])
        rng=np.random.default_rng(271125)
        raw,_=self.inputs(np.sort(rng.choice(self.n,65536,replace=False)))
        self.center=raw.mean(0)
        self.scale=raw.std(0).clip(.025)
        self.proj=rng.normal(size=(raw.shape[1],64))/np.sqrt(raw.shape[1])
        self.bias=rng.uniform(-1.25,1.25,64)

    def inputs(self,rows):
        raw=np.column_stack([v[rows] for v in self.raw]).astype(float)
        j=self.joint_count
        fac=raw[:,:j].mean(1);hn=raw[:,j:j+3].mean(1);rbm=raw[:,j+3:].mean(1)
        knn,gp=self.knn[rows],self.gp[rows]
        anchor=.4*fac+.2*hn+.15*rbm+.125*gp+.125*knn
        level=anchor-3.5
        x=np.column_stack((level,self.activity[rows],self.pop[rows],self.day[rows],
            fac-anchor,hn-anchor,rbm-anchor,knn-anchor,gp-anchor,raw-raw.mean(1)[:,None]))
        return x,anchor

    def block(self,rows):
        raw,anchor=self.inputs(rows)
        x=np.clip((raw-self.center)/self.scale,-4,4)
        return np.column_stack((np.ones(len(rows)),x,np.tanh(x@self.proj+self.bias))),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
