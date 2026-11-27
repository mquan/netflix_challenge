"""Calibrate using movie similarity and the time separating two user ratings."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
import own_similar_history_moments as history

OUT = Path('artifacts/own-dated-neighbors-20261127')
PARENT = Path('experiments/OWN-similar-history-20261127.json')
DESCRIPTION = ('Project movie co-rating coordinates onto 32 seeded hyperplanes. Use exponential '
               'Hamming similarity to weight original training residuals in same-day, 1–60 day and '
               'more distant bands. Subtract the personal residual mean. Exclude the target movie. '
               'Use the standard user-fold gate before qualifying scoring.')


class Design(history.Design):
    source = Path('scripts/own_dated_neighbors.cpp')
    library = OUT/'neighbors.dylib'
    symbol = 'dated_neighbors'
    width = 6

    def signatures(self, emb):
        proj = np.random.default_rng(724623).normal(size=(emb.shape[1],32))
        bits = emb@proj>0
        signatures = np.zeros(len(emb)+1,'<u4')
        signatures[1:] = np.sum(bits*(np.uint32(1)<<np.arange(32,dtype='u4')),axis=1,dtype='u4')
        return signatures

    def features(self, data, probe, queries, users):
        source = self.source
        libpath = self.library
        if not libpath.exists():
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(libpath)],check=True)
        native = getattr(ctypes.CDLL(str(libpath.resolve())), self.symbol)
        native.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*11
        native.restype = None
        emb = self.embedding(data)
        signatures = self.signatures(emb)
        size = len(signatures)
        sums, counts = np.zeros((2,size))
        for a in range(0,len(data['train_items']),500000):
            sl = slice(a,a+500000)
            m = data['train_items'][sl]
            sums += np.bincount(m,weights=data['train_ratings'][sl],minlength=size)
            counts += np.bincount(m,minlength=size)
        items = np.r_[probe['item'],queries['item']]
        days = np.r_[probe['day'],queries['day']]
        output = np.empty((len(users),self.width),'f')
        args = [data['train_offsets'],data['train_items'],data['train_days'],data['train_ratings'],
                signatures,sums,counts,users,items,days,output]
        dtypes = ['<u8','<u2','<u2','u1','<u4','<f8','<f8','<u4','<u2','<u2','<f4']
        args = [np.ascontiguousarray(v,dtype=t) for v,t in zip(args,dtypes,strict=True)]
        native(len(users),*[v.ctypes.data for v in args])
        assert np.isfinite(output).all()
        return output

    def block(self,rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        bias, support = x[:, ::2], x[:, 1::2]
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],bias*support,
                                bias[:,0]*support[:,1],bias[:,1]*support[:,2],
                                (bias[:,0]-bias[:,2])*support[:,0]*support[:,2])),a


if __name__=='__main__':
    history.session.run(Design,OUT,PARENT,DESCRIPTION)
