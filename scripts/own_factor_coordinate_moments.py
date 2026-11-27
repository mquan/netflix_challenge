"""Calibrate forecast errors along the learned user and movie axes of two verified factor models."""
from pathlib import Path
import struct
import numpy as np
import own_session_moments as session
import own_supported_stack as stable
import own_neighbor_experiment as ne

OUT=Path('artifacts/own-factor-coordinate-moments-20261127')
PARENT=Path('experiments/OWN-taste-moments-20261127.json')
DESCRIPTION=('Read explicit user and movie factors and user drift from J2 and PQ2 trained on original Netflix '
    'ratings. Project them onto eight leading movie-factor axes per model. Match residuals by these coordinates, '
    'the user-movie products and forecast level; use users outside each target fold as donors. '
    'Fixed ridge .0025 per row, 35% dose, .063 maximum, lower pooled RMSE and four improving user folds.')


def factor_matrices(path,users,movies,indices):
    with path.open('rb') as stream:
        magic,_,rank,_=struct.unpack('<QQII',stream.read(24))
        assert magic in (0x4E46504A4F494E31,0x4E46504A4F494E32,0x4E46504A4F494E33) and 8<=rank<=2048
        matrices={}
        for i in range(12):
            n,=struct.unpack('<Q',stream.read(8))
            if i in indices:
                rows=movies if i in (9,10) else users
                assert n==rank*rows
                matrices[i]=np.memmap(path,'<f4','r',offset=stream.tell(),shape=(rows,rank))
            stream.seek(4*n,1)
    return matrices


def coordinates(path,users,movies):
    matrices=factor_matrices(path,users,movies,(8,9,11))
    movie=np.asarray(matrices[9],dtype=float)
    movie-=movie.mean(axis=0)
    _,axes=np.linalg.eigh(movie.T@movie)
    proj=axes[:,-8:].astype('f')
    def norm(x):
        return ((x-x.mean(0,dtype=float))/x.std(0,dtype=float).clip(1e-6)).clip(-5,5).astype('f')
    return norm(movie@proj),norm(matrices[8]@proj),norm(matrices[11]@proj)


class Design(session.Design):
    def features(self,data,probe,queries,users):
        manifest=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
        self.u=users
        self.m=np.r_[probe['item'],queries['item']].astype(int)-1
        self.components=[]
        for name in ('J2-joint128-reg02','PQ2-factor200-frequency'):
            src=manifest['models'][name]
            assert ne.sha(src['training_receipt'])==src['receipt_sha256']
            cp=src['model_artifact'];path=Path(cp['path'])
            assert ne.sha(path)==cp['sha256']
            self.components.append(coordinates(path,data['users'],data['items']))

    def block(self,rows):
        u,m=self.u[rows],self.m[rows]
        a=self.anchor[rows];z=(a-3.5).clip(-2.5,1.5)
        cols=[np.ones(len(rows)),z,z*z]
        for items,people,drift in self.components:
            x=items[m].astype(float);y=people[u].astype(float);t=drift[u].astype(float)
            cols.extend([x,y,t,x*y,x*t,x*z[:,None],y*z[:,None]])
        return np.column_stack(cols),a


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
