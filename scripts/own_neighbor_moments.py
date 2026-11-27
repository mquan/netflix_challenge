"""Match residuals across original Probe and target users using both neighborhood forecasts."""
from pathlib import Path
import numpy as np
import own_gp_support as gp
import own_cohort_refits as refit
import own_neighbor_experiment as ne
import own_retained_history as ret
import own_session_moments as session
import own_supported_stack as stable
from gbdt_blend import load,PROBE

OUT=Path('artifacts/own-neighbor-moments-20261127')
PARENT=gp.PARENT
DESCRIPTION=('Use the same two original-history predictors for donors and targets: '
    'the K1 user neighborhood and the J3 implicit Gaussian process. Match forecast residuals conditional '
    'on their disagreement, adjustments relative to each original predictor, similarity mass, '
    'effective neighbor count, score and interactions. Hold entire users out of labeled donors. '
    'Ridge .0025 per row, dose .35, absolute cap .063; require lower pooled and four improved folds.')


class Design:
    def __init__(self):
        manifest=stable.read(Path('experiments/OWN-k1-session-20261127.json'))
        self.knn=refit.read_float(refit.knn.OUT/'combined.f32',manifest['raw_vector_sha256'])
        folder=ne.ROOT/'own-joint-cohort-source-20261126'
        src=stable.read(folder/'manifest.json')
        k1=src['models'][refit.K1]
        self.k1=refit.read_float(k1['vector'],k1['vector_sha256'])
        self.gp=gp.Signals(stable.read(PARENT)).raw
        ds=Path('data/processed/netflix.bin')
        assert ne.sha(ds)==src['training_data_sha256']
        probe=load(ds)['probe']
        q=np.fromfile(folder/'zero-queries.bin',PROBE)
        assert not q['rating'].any() and len(q)==2817131
        self.labels=probe['rating'].astype(float)
        self.n=len(probe)
        dense=ne.history('trainx','uidx_to_uid')
        mapping=np.load(ret.QUAL/'dataset/dense-to-raw-user.npy')
        ids=np.searchsorted(dense,mapping)
        np.testing.assert_array_equal(dense[ids],mapping)
        self.fold=ne.user_folds(ids[np.r_[probe['user'],q['user']]])

    def block(self,rows):
        joint,low,mid,high,avg,mass,strong,count=[v[rows].astype(float) for v in self.gp]
        k=self.knn[rows].astype(float)
        anchor=.5*(mid+k)
        level=(anchor-3.5).clip(-2.5,1.5)
        shift=np.column_stack((mid-joint,k-self.k1[rows],mid-k,low-mid,high-mid,avg-mid))*4
        sup=np.tanh(np.log1p(mass)-1)
        strongest=(4*strong-1).clip(-1,2)
        effective=((count-20)/12).clip(-2,1)
        return np.column_stack((np.ones(len(rows)),level,level**2,shift,
            np.abs(shift[:,:3]),shift[:,:3]**2,sup,strongest,effective,level*sup,
            shift*level[:,None],shift[:,:3]*sup[:,None],shift[:,:3]*strongest[:,None])),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
