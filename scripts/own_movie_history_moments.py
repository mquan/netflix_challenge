"""Calibrate the ensemble by movie popularity and changes in its audience and ratings."""
from pathlib import Path
import numpy as np
import own_session_moments as session

OUT = Path('artifacts/own-movie-history-moments-20261127')
PARENT = Path('experiments/OWN-k1-session-20261127.json')
DESCRIPTION = ('Aggregate original training ratings into 14-day bins for each movie. '
    'Compare local and lifetime popularity, movie star distributions, audience-adjusted star means, '
    'and date percentiles. Match forecast residuals to original Probe donors outside the target user fold. '
    'Fixed ridge 0.0025 per row, dose 0.35, cap 0.063. Require lower pooled RMSE and four better user folds.')


class Design(session.Design):
    def features(self,data,probe,queries,users):
        items = np.r_[probe['item'],queries['item']].astype(int)
        times = np.r_[probe['day'],queries['day']].astype(int)//14
        bins = max(int(data['train_days'].max())//14,int(times.max()))+1
        movie_count = data['items']+1
        hist = np.zeros((4,movie_count,bins+1),dtype=float)
        offsets = data['train_offsets']
        for start in range(0,data['users'],8192):
            end = min(start+8192,data['users'])
            lo,hi = map(int,offsets[[start,end]])
            count = np.diff(offsets[start:end+1]).astype(int)
            r = data['train_ratings'][lo:hi].astype(float)
            cum = np.r_[0,r.cumsum()]
            user_mean = (np.diff(cum[offsets[start:end+1].astype(int)-lo])+17.5)/(count+5)
            key = data['train_items'][lo:hi].astype(int)*(bins+1)+data['train_days'][lo:hi]//14+1
            key_order = np.argsort(key,kind='stable')
            uniq,first = np.unique(key[key_order],return_index=True)
            for grid,values in zip(hist,(np.ones(len(r)),r,r-np.repeat(user_mean,count),(r-3.5)**2)):
                grid.ravel()[uniq] += np.add.reduceat(values[key_order],first)
        np.cumsum(hist,axis=2,out=hist)
        result = np.empty((len(items),9),'f')
        for a in range(0,len(items),32768):
            sl=slice(a,a+32768); m=items[sl]; t=times[sl]
            total=hist[:,m,-1]
            local=hist[:,m,np.minimum(t+2,bins)]-hist[:,m,np.maximum(t-1,0)]
            broad=hist[:,m,np.minimum(t+7,bins)]-hist[:,m,np.maximum(t-6,0)]
            n=total[0]
            avg=(total[1]+35)/(n+10)
            adjusted=(total[2]/(n+10))
            trend=(local[1]-local[0]*avg)/(local[0]+30)
            adjtrend=(local[2]-local[0]*adjusted)/(local[0]+30)
            demand=np.log((local[0]+3)/(broad[0]+13)*(13/3))
            age=(hist[0,m,t]+.5*(hist[0,m,t+1]-hist[0,m,t]))/n.clip(1)
            result[sl]=np.column_stack((np.log1p(n)/10,avg-3.5,adjusted,
                total[3]/(n+10)-(avg-3.5)**2,age,np.log1p(local[0])/7,demand,trend,adjtrend))
        return result

    def block(self,rows):
        x=self.x[rows].astype(float)
        pop,avg,adjusted,var,age,local,demand,trend,adjtrend=x.T
        anchor=self.anchor[rows]
        level=(anchor-3.5).clip(-2.5,1.5)
        return np.column_stack((np.ones(len(rows)),level,x,level[:,None]*x,
            pop*var,pop*trend,age*age,age*trend,var*demand,demand*trend,local*adjtrend)),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
