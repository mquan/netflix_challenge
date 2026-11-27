"""Match user rating errors conditional on the similarity of available peer movies."""
from pathlib import Path
import numpy as np
import own_neighbor_experiment as ne
import own_peer_moments as peer
import own_supported_stack as stable

OUT=Path('artifacts/own-peer-geometry-moments-20261127')
PARENT=Path('experiments/OWN-taste-moments-20261127.json')
DESCRIPTION=('Estimate residual calibration as a function of other original Probe ratings available for '
    'the target user, weighted by cosine similarity in our address-only movie co-rating graph, '
    'same-session membership and recency. Always exclude the target and the target user fold from '
    'labeled donors. Donor peer visibility matches target visibility in each role. '
    'Ridge .0025 per row, 35% dose, cap .063. Require lower pooled RMSE and four better user folds.')


class Design(peer.Design):
    def __init__(self):
        super().__init__()
        self.n=self.c.n
        path=ne.ROOT/'own-session-latent-20261126/graph-coordinates.npy'
        ref=stable.read(path.parent/'graph.json')
        assert not ref['uses_rating_values'] and ne.sha(path)==ref['embedding_sha256']
        g=np.load(path)
        self.g=g/np.linalg.norm(g,axis=1,keepdims=True).clip(.0001)

    def block(self,rows):
        c=self.c
        tab=c.anchors[c.u[rows]]
        ix=np.maximum(tab,0)
        mask=(tab>=0)&(tab!=rows[:,None])
        if self.mode==1:
            mask &= c.seen[ix]
        else:
            assert self.mode==2
        delta=c.rows['rating'][ix].astype(float)-self.anchor[ix]
        z=(self.anchor[rows]-3.5).clip(-2.5,1.5)
        sim=np.einsum('ik,ijk->ij',self.g[c.m[rows]],self.g[c.m[ix]]).clip(-1,1)
        dist=np.abs(c.day[rows,None].astype(int)-c.day[ix].astype(int))
        age=np.exp(-dist/30)
        n=mask.sum(1)
        denom=n.clip(1)
        def avg(x):
            return (x*mask).sum(1)/denom
        local=np.exp(3*(sim-1))*mask
        mass=local.sum(1)
        means=np.column_stack((avg(delta*sim),avg(delta*sim**2),avg(delta*age*sim),
             avg(delta*(dist==0)*sim),avg(delta.clip(-4,0)*sim),avg(delta.clip(0,4)*sim),
             (local*delta).sum(1)/(mass+.25),(local*age*delta).sum(1)/(.25+(local*age).sum(1))))
        support=np.column_stack((avg(sim),avg(sim**2),mass/(1+mass),n/8,avg(dist==0)))
        return np.column_stack((np.ones(len(rows)),z,means,support,means*z[:,None],
                    means*support[:,2,None],means*support[:,3,None])),self.anchor[rows]


if __name__=='__main__':
    peer.run(Design,OUT,PARENT,DESCRIPTION)
