"""Estimate model-family calibration separately across user-history sizes and movie popularity."""
from pathlib import Path
import numpy as np

import own_nonlinear_moments as nonlinear
from own_nonlinear_moments import fm, ne, refit, session, stable

OUT = Path('artifacts/own-activity-disagreement-20261127')
PARENT = Path('experiments/OWN-popularity-response-20261127.json')
DESCRIPTION = ('Partition users into four history-size groups and movies into three popularity groups '
               'using original Probe covariate quantiles. Within each crossed group calibrate signed '
               'deviations of five own-trained family forecasts from a common reference, their spread '
               'and forecast level. Use the standard held-user ridge correction and four-fold gate.')


class Design(fm.Design):
    def __init__(self):
        super().__init__()
        gp = stable.read(Path('experiments/OWN-profile-gp-20261127.json'))
        knn = stable.read(Path('experiments/OWN-k1-session-20261127.json'))
        self.gp = refit.read_float(ne.ROOT/'own-gp-contrast-20261127/gp.1.f32', gp['raw_sha256'])
        self.knn = refit.read_float(refit.knn.OUT/'combined.f32', knn['raw_vector_sha256'])
        self.activity_cut = np.quantile(self.activity[:self.n], [.25, .5, .75])
        self.pop_cut = np.quantile(self.pop[:self.n], [1/3, 2/3])

    def block(self, rows):
        x, anchor = nonlinear.Design.inputs(self, rows)
        # inputs columns 4 through 8 are the five family deviations in rating units.
        delta = x[:, 4:9].clip(-1, 1)*4
        level = anchor-3.5
        cov = np.column_stack((np.ones(len(rows)), level, delta, np.std(delta, axis=1)))
        group = (3*np.searchsorted(self.activity_cut, self.activity[rows])
                 + np.searchsorted(self.pop_cut, self.pop[rows]))
        cols = np.zeros((len(rows), 12, cov.shape[1]))
        cols[np.arange(len(rows)), group] = cov
        return np.column_stack((cov, cols.reshape(len(rows), -1))), anchor


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
