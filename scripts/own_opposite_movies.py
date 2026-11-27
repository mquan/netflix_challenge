"""Calibrate on the user's response to similarly and oppositely oriented learned movie factors."""
from pathlib import Path
import numpy as np
import own_dated_neighbors as dated
import own_factor_history_moments as factor

OUT = Path('artifacts/own-opposite-movies-20261127')
PARENT = Path('experiments/OWN-dated-neighbors-20261127.json')
DESCRIPTION = ('Project the centered and normalized J2 and PQ2 movie factors onto 32 seeded '
               'hyperplanes. Compare each user’s residual ratings of similar and oppositely '
               'oriented movies, separately within and outside 60 days. Exclude the target '
               'movie, shrink low-support estimates, and use the standard held-user gate.')


class Design(dated.Design):
    source = Path('scripts/own_opposite_movies.cpp')
    library = OUT/'opposite.dylib'
    symbol = 'opposite_movies'
    width = 8
    embedding = factor.Design.embedding

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        x = self.x[rows].astype(float)
        bias, support = x[:, ::2], x[:, 1::2]
        diff = bias[:, ::2]-bias[:, 1::2]
        both = support[:, ::2]*support[:, 1::2]
        return np.column_stack((np.ones(len(rows)), z, x, x*z[:, None], bias*support,
                                diff*both, diff*z[:, None], both)), a


if __name__ == '__main__':
    dated.history.session.run(Design,OUT,PARENT,DESCRIPTION)
