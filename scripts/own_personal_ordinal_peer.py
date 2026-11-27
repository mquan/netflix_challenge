"""Transfer peer threshold errors according to a user's typical star use and the target distribution."""
from pathlib import Path
import numpy as np
import own_ordinal_peer_affinity as ordinal

OUT = Path('artifacts/own-personal-ordinal-peer-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('Multiply smoothed movie star frequencies by each user’s smoothed relative star '
               'frequencies, then tilt to the own-model forecast. Weight visible peer threshold '
               'errors by the target rating’s covariance with each threshold indicator. Use original '
               'training stars and the existing target-exclusion, peer visibility and user-fold rules.')


class Design(ordinal.geometry.Design):
    def __init__(self):
        super().__init__()
        c = self.c
        movie_hist = np.zeros((c.d['items'],5))
        user_hist = np.empty((c.d['users'],5),'f')
        off = c.d['train_offsets']
        for start in range(0,c.d['users'],2048):
            end = min(start+2048,c.d['users'])
            lo,hi = map(int,off[[start,end]])
            r = c.d['train_ratings'][lo:hi].astype(int)-1
            m = c.d['train_items'][lo:hi].astype(int)-1
            movie_hist += np.bincount(5*m+r,minlength=movie_hist.size).reshape(movie_hist.shape)
            u = np.repeat(np.arange(end-start),np.diff(off[start:end+1]).astype(int))
            user_hist[start:end] = np.bincount(5*u+r,minlength=(end-start)*5).reshape(-1,5)
        prior = movie_hist.sum(0)/movie_hist.sum()
        movie_hist += 20*prior
        movie_hist /= movie_hist.sum(1,keepdims=True)
        user_hist += 30*prior
        user_hist /= user_hist.sum(1,keepdims=True)
        user_hist /= prior
        self.surprise = np.empty((c.n,4),'f')
        self.response = np.empty((len(c.rows),4),'f')
        stars = np.arange(1,6)
        for lo in range(0,len(c.rows),32768):
            hi = min(lo+32768,len(c.rows))
            sl = slice(lo,hi)
            prob = movie_hist[c.m[sl]]*user_hist[c.u[sl]]
            prob /= prob.sum(1,keepdims=True)
            prob = ordinal.messages.tilt(prob,self.anchor[sl].clip(1.05,4.95))
            mu = prob@stars
            self.response[sl] = -np.cumsum((stars-mu[:,None])*prob,axis=1)[:,:4]
            if lo<c.n:
                n = min(hi,c.n)-lo
                obs = c.rows['rating'][lo:lo+n,None]>stars[:4]
                self.surprise[lo:lo+n] = obs-(1-np.cumsum(prob[:n,:4],axis=1))

    def block(self, rows):
        c = self.c
        tab = c.anchors[c.u[rows]]
        ix = tab.clip(min=0)
        mask = (tab>=0)&(tab!=rows[:,None])
        if self.mode==1:
            mask &= c.seen[ix]
        else:
            assert self.mode==2
        dist = np.abs(c.day[rows,None].astype(int)-c.day[ix].astype(int))
        sim = np.einsum('ik,ijk->ij',self.g[c.m[rows]],self.g[c.m[ix]]).clip(-1,1)
        z = self.anchor[rows]-3.5
        response = self.response[rows].astype(float)
        features = [np.ones(len(rows)),z,response]
        for w in (mask,mask*((1+sim)*.5)**4,mask*(30/(30+dist))):
            mass = w.sum(1)
            delta = np.einsum('ij,ijk->ik',w,self.surprise[ix])/(.5+mass[:,None])
            change = delta*response
            features.extend((delta,change,change*z[:,None],mass/(mass+1)))
        return np.column_stack(features),self.anchor[rows]


if __name__=='__main__':
    ordinal.geometry.peer.run(Design,OUT,PARENT,DESCRIPTION)
