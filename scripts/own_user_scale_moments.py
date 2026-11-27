"""Calibrate forecasts by how a user applies the five-star rating scale."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-user-scale-moments-20261127')
PARENT = Path('experiments/OWN-k1-session-20261127.json')
DESCRIPTION = ('From original training ratings estimate each user’s smoothed star frequencies, spread, '
    'and response to high- and low-rated movies, using movie means with the current observation removed. '
    'Match residuals conditional on these features and score interactions, using disjoint donor users. '
    'Fixed ridge 0.0025 per row, dose 0.35, cap 0.063, and lower pooled RMSE with four better user folds.')


class Design(session.Design):
    def features(self,data,probe,queries,users):
        offsets = data['train_offsets']
        movies = data['train_items']
        stars = data['train_ratings']
        size = data['items']+1
        sums = np.zeros(size)
        counts = np.zeros(size)
        for lo in range(0,len(stars),1_000_000):
            sl=slice(lo,lo+1_000_000)
            sums+=np.bincount(movies[sl],weights=stars[sl],minlength=size)
            counts+=np.bincount(movies[sl],minlength=size)
        scale=np.empty((data['users'],11),'f')
        for lo in range(0,data['users'],4096):
            hi=min(lo+4096,data['users'])
            a,b=map(int,offsets[[lo,hi]])
            n=np.diff(offsets[lo:hi+1]).astype(int)
            labels=stars[a:b].astype(float)
            film=movies[a:b]
            mean=(sums[film]-labels+35)/(counts[film]+9)
            shifted=mean-3.5
            user=np.repeat(np.arange(len(n)),n)
            def reduce(x):
                return np.bincount(user,weights=x,minlength=len(n))
            prob=np.column_stack([(reduce(labels==s)+2)/(n+10) for s in range(1,6)])
            lev=prob@np.arange(1,6)
            var=(prob*(np.arange(1,6)-lev[:,None])**2).sum(1)
            bias=reduce(labels-mean)/(n+10)
            center=reduce(shifted)/(n+10)
            slope=(reduce(shifted*(labels-mean))-center*reduce(labels-mean))/(12+reduce(shifted**2)-center*reduce(shifted))
            scale[lo:hi]=np.column_stack((prob,lev-3.5,var,bias,center,slope,np.log1p(n)/6))
        return scale[users]

    def block(self,rows):
        x=self.x[rows].astype(float)
        anchor=self.anchor[rows]
        z=(anchor-3.5).clip(-2.5,1.5)
        return np.column_stack((np.ones(len(rows)),z,z**2,x,x*z[:,None],
                               x[:,:5]*(z*z)[:,None],x[:,8]*x[:,9],x[:,6]*x[:,10])),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
