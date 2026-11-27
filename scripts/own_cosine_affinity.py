"""Test a direct cosine kernel over the leading sixteen movie co-rating coordinates."""
from pathlib import Path
import numpy as np
import own_dated_neighbors as dated

OUT = Path('artifacts/own-cosine-affinity-20261127')
PARENT = Path('experiments/OWN-dated-neighbors-20261127.json')
DESCRIPTION = ('Use a degree-eight shifted cosine kernel on the leading sixteen normalized movie '
               'co-rating coordinates, quantized to signed bytes. Estimate user residual affinity '
               'in three date bands, exclude the target movie and apply the usual held-user gate.')


class Design(dated.Design):
    source = Path('scripts/own_exact_movie_affinity.cpp')
    library = OUT/'cosine.dylib'
    symbol = 'exact_affinity'

    def signatures(self, emb):
        v = emb[:, -16:]
        v = v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-6)
        packed = np.zeros((len(emb)+1,16),'i1')
        packed[1:] = np.rint(127*v).astype('i1')
        return packed.view('<u4')


if __name__=='__main__':
    dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
