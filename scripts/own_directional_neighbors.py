"""Estimate movie-specific affinity before, on and after a user's query date."""
from pathlib import Path
import numpy as np
import own_dated_neighbors as dated

OUT = Path('artifacts/own-directional-neighbors-20261127')
PARENT = Path('experiments/OWN-dated-neighbors-20261127.json')
DESCRIPTION = ('Separate original user history before, on, and after each target date. '
               'Apply reciprocal time decay with scale 30 days to movie-similarity-weighted '
               'residuals and estimate a separate local baseline in each direction. Exclude '
               'the target movie. Use the established held-user gate before qualifying scoring.')


class Design(dated.Design):
    source = Path('scripts/own_directional_neighbors.cpp')
    library = OUT/'directional.dylib'
    symbol = 'directional_neighbors'
    width = 9

    def block(self, rows):
        anchor = self.anchor[rows]
        z = anchor-3.5
        x = self.x[rows].astype(float)
        local, baseline, mass = (x[:, k::3] for k in range(3))
        support = mass[:,0]*mass[:,2]
        return np.column_stack((np.ones(len(rows)), z, x, x*z[:,None], local*mass,
                                baseline*mass, (local[:,2]-local[:,0])*support,
                                (baseline[:,2]-baseline[:,0])*support)), anchor


if __name__=='__main__':
    dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
