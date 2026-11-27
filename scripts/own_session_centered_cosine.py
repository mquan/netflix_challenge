"""Separate similar-movie affinity from a user's day-specific rating bias."""
from pathlib import Path
import numpy as np
import own_cosine_affinity as cosine

OUT = Path('artifacts/own-session-centered-cosine-20261127')
PARENT = Path('experiments/OWN-cosine-affinity-20261127.json')
DESCRIPTION = ('Estimate the baseline for each historical rating from that user’s other ratings '
               'on its date, with five pseudocounts at their leave-one-out personal residual mean. '
               'Within three date bands aggregate excess over that baseline and the baseline shift '
               'using the frozen cosine kernel. Exclude the query movie and gate on held-user folds.')


class Design(cosine.Design):
    source = Path('scripts/own_session_centered_cosine.cpp')
    library = OUT/'session-centered.dylib'
    symbol = 'session_centered'
    width = 9

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        local, shift, mass = (x[:,k::3] for k in range(3))
        return np.column_stack((np.ones(len(rows)),z,x,x*z[:,None],local*mass,shift*mass,
                                local*shift)),a


if __name__=='__main__':
    cosine.dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
