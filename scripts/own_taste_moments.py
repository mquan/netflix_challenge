"""Calibrate the user's affinity for groups of movies commonly rated in the same session."""
from pathlib import Path
import numpy as np
import own_neighbor_experiment as ne
import own_session_moments as session
import own_supported_stack as stable

OUT=Path('artifacts/own-taste-moments-20261127')
PARENT=Path('experiments/OWN-slate-nonlinear-pair-20261127.json')
DESCRIPTION=('Use twelve leading axes of our movie co-rating graph, derived solely from Netflix rating '
    'addresses. Estimate each user’s movie mix and mean-centered star affinity along those axes from '
    'original training ratings. Match forecast residuals conditional on user and movie coordinates, their '
    'products, and the common forecast; exclude donor users in the target fold. Ridge .0025 per row, '
    'dose .35 and absolute cap .063. Require lower pooled error and four improved user folds.')


class Design(session.Design):
    def features(self,data,probe,queries,users):
        folder=ne.ROOT/'own-session-latent-20261126'
        manifest=stable.read(folder/'graph.json')
        path=folder/'graph-coordinates.npy'
        assert not manifest['uses_rating_values'] and ne.sha(path)==manifest['embedding_sha256']
        self.emb=np.ascontiguousarray(np.load(path)[:,-12:].clip(-4,4),dtype='f')
        assert len(self.emb)==data['items']
        self.user=users
        self.movie=np.r_[probe['item'],queries['item']].astype(int)-1
        latent=self.emb.shape[1]
        mix=np.zeros((data['users'],latent),'f')
        taste=np.zeros_like(mix)
        offsets=data['train_offsets']
        for start in range(0,data['users'],2048):
            end=min(start+2048,data['users'])
            lo,hi=map(int,offsets[[start,end]])
            count=np.diff(offsets[start:end+1]).astype(int)
            positive=count>0
            if not positive.any():
                continue
            first=(offsets[start:end].astype(int)-lo)[positive]
            v=self.emb[data['train_items'][lo:hi].astype(int)-1]
            stars=data['train_ratings'][lo:hi].astype('f')
            s=np.add.reduceat(stars,first)
            # Center each user's training ratings before accumulating rating-weighted movie vectors.
            mean=np.zeros(len(count),'f');mean[positive]=s/count[positive]
            mix[start:end][positive]=np.add.reduceat(v,first,axis=0)/(count[positive,None]+12)
            v=v*(stars-np.repeat(mean,count))[:,None]
            taste[start:end][positive]=np.add.reduceat(v,first,axis=0)/(count[positive,None]+12)
        self.mix=mix
        self.taste=taste

    def block(self,rows):
        g=self.emb[self.movie[rows]].astype(float)
        u=self.user[rows]
        mix=self.mix[u].astype(float)
        taste=self.taste[u].astype(float)
        products=g*taste
        anchor=self.anchor[rows]
        z=(anchor-3.5).clip(-2.5,1.5)
        return np.column_stack((np.ones(len(rows)),z,z**2,g,mix,taste,products,g*mix,
            products.mean(1)*z,g*z[:,None],np.linalg.norm(taste,axis=1))),anchor


if __name__=='__main__':
    session.run(Design,OUT,PARENT,DESCRIPTION)
