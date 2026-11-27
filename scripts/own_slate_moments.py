"""Calibrate ratings using the other movie addresses in the user's original evaluation group."""
from pathlib import Path
import numpy as np
import own_peer_moments as peer
import own_session_moments as session

OUT=Path('artifacts/own-slate-moments-20261127')
PARENT=Path('experiments/OWN-neighbor-moments-20261127.json')
DESCRIPTION=('Match original Probe donor residuals to unlabeled target residuals conditional on other '
    'movies in each user’s evaluation group. Use all original Probe and qualifying addresses together, '
    'remove the target, and summarize only dates, training popularity and original-history forecasts. '
    'Exclude the target user fold from labeled donors; ridge .0025 per row, dose .35, cap .063. '
    'Require lower pooled RMSE and four improving development folds.')


class Design(peer.Design):
    def __init__(self):
        super().__init__()
        self.n=self.c.n
        pop=np.bincount(self.c.d['train_items'],minlength=self.c.d['items']+1)
        self.pop=np.log1p(pop[1:])/10

    def block(self,rows):
        c=self.c
        g=c.grid[c.u[rows]]
        mask=(g>=0)&(g!=rows[:,None])
        ids=np.maximum(g,0)
        count=mask.sum(1)
        denom=count.clip(1)
        anchor=self.anchor[rows]
        delta=self.anchor[ids]-anchor[:,None]
        dt=c.day[ids].astype(int)-c.day[rows,None].astype(int)
        near=np.exp(-np.abs(dt)/30)*mask
        pop=self.pop[c.m[ids]]-self.pop[c.m[rows],None]
        def avg(x):
            return (x*mask).sum(1)/denom
        z=(anchor-3.5).clip(-2.5,1.5)
        x=np.column_stack((count/8,avg(delta),avg(delta**2),avg(pop),avg(pop*delta),
            avg(dt==0),avg(dt<0),np.log1p(avg(abs(dt)))/6,near.sum(1)/denom,
            (near*delta).sum(1)/(1+near.sum(1)),(near*pop).sum(1)/(1+near.sum(1))))
        return np.column_stack((np.ones(len(rows)),z,z**2,x,x*z[:,None],
                                x[:,1]*x[:,5],x[:,1]*x[:,0],x[:,3]*x[:,5])),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
