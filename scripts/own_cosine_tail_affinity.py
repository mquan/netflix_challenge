"""Compare local and lifetime probabilities of rating a movie above its usual score."""
from pathlib import Path
import numpy as np
import own_cosine_affinity as cosine

OUT = Path('artifacts/own-cosine-tail-affinity-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('For each user measure how frequently ratings of similar movies exceed their '
               'leave-one-out movie means by -1.2, -0.4, 0.4 and 1.2 stars. Subtract the user’s '
               'lifetime rates. Compute separate cosine-weighted estimates within and beyond '
               '60 days. Exclude the target movie and apply the standard held-user gate.')


class Design(cosine.Design):
    source = Path('scripts/own_cosine_tail_affinity.cpp')
    library = OUT/'tails.dylib'
    symbol = 'cosine_tails'
    width = 10

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],
                                x[:,:4]*x[:,4,None],x[:,5:9]*x[:,9,None],
                                x[:,:4]*x[:,5:9])),a


if __name__=='__main__':
    cosine.dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
