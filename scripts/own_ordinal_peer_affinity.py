"""Estimate rating-scale surprises on the user's available peer movies."""
from pathlib import Path
import numpy as np
import own_cf_messages as messages
import own_peer_geometry_moments as geometry

OUT = Path('artifacts/own-ordinal-peer-affinity-20261127')
PARENT = Path('experiments/OWN-cosine-affinity-20261127.json')
DESCRIPTION = ('Estimate movie star frequencies on original training ratings. Exponentially tilt '
               'each peer movie distribution toward its own-model forecast. For each of four rating '
               'thresholds aggregate observed-minus-expected indicators over visible peers, over '
               'similar peers and over peers rated near the query date. Always exclude the target. '
               'Replicate peer visibility in both roles and apply the standard user-fold gate.')


class Design(geometry.Design):
    def __init__(self):
        super().__init__()
        c = self.c
        hist = np.zeros((c.d['items'],5))
        for lo in range(0,len(c.d['train_ratings']),500000):
            sl = slice(lo,lo+500000)
            key = (c.d['train_items'][sl].astype(int)-1)*5+c.d['train_ratings'][sl]-1
            hist += np.bincount(key,minlength=hist.size).reshape(hist.shape)
        hist += 20*hist.sum(0)/hist.sum()
        hist /= hist.sum(1,keepdims=True)
        self.surprise = np.empty((c.n,4),'f')
        thresholds = np.arange(1,5)
        for lo in range(0,c.n,32768):
            sl = slice(lo,min(lo+32768,c.n))
            p = messages.tilt(hist[c.m[sl]],self.anchor[sl].clip(1.05,4.95))
            self.surprise[sl] = (c.rows['rating'][sl,None]>thresholds)-(1-np.cumsum(p[:,:4],axis=1))

    def block(self, rows):
        c = self.c
        table = c.anchors[c.u[rows]]
        ix = table.clip(min=0)
        valid = (table>=0)&(table!=rows[:,None])
        if self.mode==1:
            valid &= c.seen[ix]
        else:
            assert self.mode==2
        sim = np.einsum('ik,ijk->ij',self.g[c.m[rows]],self.g[c.m[ix]]).clip(-1,1)
        lag = np.abs(c.day[rows,None].astype(int)-c.day[ix].astype(int))
        s = self.surprise[ix].astype(float)
        z = self.anchor[rows]-3.5
        features = [np.ones(len(rows)),z]
        for weight in (valid,valid*((1+sim)*.5)**4,valid*(30/(30+lag))):
            mass = weight.sum(1)
            score = np.einsum('ij,ijk->ik',weight,s)/(.5+mass[:,None])
            features.extend((score,score*z[:,None],mass/(1+mass)))
        return np.column_stack(features),self.anchor[rows]


if __name__=='__main__':
    geometry.peer.run(Design,OUT,PARENT,DESCRIPTION)
