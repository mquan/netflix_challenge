"""Separate broad and fine movie co-rating similarities in historical user preferences."""
from pathlib import Path
import numpy as np
import own_cosine_affinity as cosine

OUT = Path('artifacts/own-multiscale-affinity-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('Estimate two cosine kernels using the leading sixteen and remaining thirty-two '
               'movie co-rating coordinates, normalizing each group separately. Split each '
               'kernel’s weights over complementary near and far time components with scale '
               '45 days. Exclude the target movie and require lower pooled and four better folds.')


class Design(cosine.Design):
    source = Path('scripts/own_multiscale_affinity.cpp')
    library = OUT/'multiscale.dylib'
    symbol = 'multiscale_affinity'
    width = 8

    def signatures(self, emb):
        assert emb.shape[1]==48
        packed = np.zeros((len(emb)+1,48),'i1')
        for sl in (slice(0,32),slice(32,48)):
            v = emb[:,sl]
            v = v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-6)
            packed[1:,sl] = np.rint(127*v).astype('i1')
        return packed.view('<u4')

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        bias, support = x[:,::2], x[:,1::2]
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],bias*support,
                            (bias[:,:2]-bias[:,2:])*support[:,:2]*support[:,2:])),a


if __name__=='__main__':
    cosine.dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
