"""Test the information in agreement among the closest movies rated by a user."""
from pathlib import Path
import numpy as np
import own_dated_neighbors as dated

OUT = Path('artifacts/own-neighbor-agreement-20261127')
PARENT = Path('experiments/OWN-dated-neighbors-20261127.json')
DESCRIPTION = ('Take the eight closest rated movies by co-rating signature Hamming distance, '
               'averaging tied neighbors at the boundary. Repeat within 60 days of the query. '
               'Use leave-one-out movie residual mean, residual variance, extreme-star frequency '
               'and mean similarity to calibrate the parent. Exclude the target movie and use '
               'the standard held-user gate before qualification.')


class Design(dated.Design):
    source = Path('scripts/own_neighbor_agreement.cpp')
    library = OUT/'agreement.dylib'
    symbol = 'neighbor_agreement'
    width = 8

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        mean, var, ends, sim = (x[:, k::4] for k in range(4))
        return np.column_stack((np.ones(len(rows)), z, x, x*z[:, None], mean*var,
                                mean*ends, mean*sim, var*sim, ends*sim)), a


if __name__ == '__main__':
    dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
