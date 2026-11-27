"""Match local changes in a user's response to movie consensus and popularity."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-local-movie-slope-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('Fit local linear responses to movie consensus and popularity from original '
               'training ratings. Use leave-one-out movie means, fixed ridge shrinkage and '
               'separate same-day and +/-60-day windows. Evaluate local minus lifetime '
               'response at the target movie. Require pooled and four held-fold improvements.')


def slopes(sums, count):
    # Each column pair gives covariance of the residual with a movie feature and feature variance.
    n = count.clip(1)[:,None]
    x = sums[:,1:3]
    cov = sums[:,3:5]-x*sums[:,:1]/n
    var = (sums[:,5:7]-x*x/n).clip(0)
    return cov/(8+var), x/n


class Design(session.Design):
    def features(self, data, probe, queries, users):
        movies, stars = data['train_items'],data['train_ratings']
        size = data['items']+1
        totals, counts = np.zeros((2,size))
        for a in range(0,len(stars),500000):
            sl = slice(a,a+500000)
            totals += np.bincount(movies[sl],weights=stars[sl],minlength=size)
            counts += np.bincount(movies[sl],minlength=size)
        target = np.r_[probe['item'],queries['item']]
        days = np.r_[probe['day'],queries['day']]
        target_x = np.column_stack(((totals[target]+35)/(counts[target]+10)-3.5,
                                    (np.log1p(counts[target])-8)/2))
        order = np.argsort(users,kind='stable')
        qoff = np.r_[0,np.bincount(users,minlength=data['users']).cumsum()]
        off = data['train_offsets']
        result = np.zeros((len(users),12),'f')
        for start in range(0,data['users'],1024):
            end=min(start+1024,data['users'])
            lo,hi=map(int,off[[start,end]])
            if lo==hi:
                continue
            n=np.diff(off[start:end+1]).astype(int)
            key=np.repeat(np.arange(len(n)),n)*65536+data['train_days'][lo:hi].astype(int)
            idx=np.argsort(key,kind='stable')
            key=key[idx]; m=movies[lo:hi][idx]; r=stars[lo:hi][idx]
            mean=(totals[m]-r+35)/(counts[m]+9)
            dx=np.column_stack((mean-3.5,(np.log(counts[m])-8)/2))
            resid=r-mean
            v=np.column_stack((resid,dx,dx*resid[:,None],dx*dx))
            prefix=np.empty((len(v)+1,7));prefix[0]=0
            np.cumsum(v,axis=0,out=prefix[1:])
            rows=order[qoff[start]:qoff[end]]
            u=users[rows].astype(int)-start
            begin=off[start:end].astype(int)[u]-lo
            finish=begin+n[u]
            long,center=slopes(prefix[finish]-prefix[begin],n[u])
            q=u*65536+days[rows]
            for j,radius in enumerate((0,60)):
                a=np.maximum(begin,np.searchsorted(key,q-radius))
                b=np.minimum(finish,np.searchsorted(key,q+radius,side='right'))
                short,local_center=slopes(prefix[b]-prefix[a],b-a)
                support=(b-a)/(b-a+8)
                delta=short-long*support[:,None]
                effect=delta*(target_x[rows]-center)
                result[rows,6*j:6*j+6]=np.column_stack((effect,delta,
                    ((local_center-center)*short).sum(1),support))
        return result

    def block(self,rows):
        a=self.anchor[rows];z=a-3.5
        x=self.x[rows].astype(float)
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],x[:,:4]*x[:,5,None],
                                x[:,6:10]*x[:,11,None])),a


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
