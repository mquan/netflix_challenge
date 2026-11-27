"""Calibrate the implicit and effective user coordinates learned by our two factor models."""
from pathlib import Path

import numpy as np

import own_factor_coordinate_moments as factors
from own_factor_coordinate_moments import ne, session, stable

OUT = Path('artifacts/own-implicit-coordinate-20261127')
PARENT = Path('experiments/OWN-recent-taste-20261127.json')
DESCRIPTION = ('Project J2 and PQ2 movie, personal and implicit factors onto their eight leading '
               'movie axes. Sum each user’s implicit movie vectors over original rating addresses '
               'with inverse square-root count normalization. Use implicit and effective user '
               'coordinates and movie interactions to calibrate forecast errors across users. '
               'Apply the existing fold, ridge, dose and clipping rules.')


def standardize(x):
    return ((x-x.mean(0, dtype=float))/x.std(0, dtype=float).clip(1e-6)).clip(-5, 5).astype('f')


def projected_profiles(path, data):
    matrices = factors.factor_matrices(path, data['users'], data['items'], (8, 9, 10))
    movie = np.array(matrices[9], dtype=float)
    movie -= movie.mean(0)
    _, axes = np.linalg.eigh(movie.T@movie)
    axes = axes[:, -8:].astype('f')
    values = matrices[10]@axes
    implicit = np.zeros((data['users'], axes.shape[1]), dtype='f')
    offsets = data['implicit_offsets']
    for start in range(0, len(implicit), 1024):
        end = min(start+1024, len(implicit))
        lo, hi = map(int, offsets[[start, end]])
        counts = np.diff(offsets[start:end+1]).astype(int)
        active = counts > 0
        if active.any():
            indices = data['implicit_items'][lo:hi].astype(int)-1
            first = offsets[start:end][active].astype(int)-lo
            summed = np.add.reduceat(values[indices], first, axis=0, dtype=float)
            implicit[start:end][active] = summed/np.sqrt(counts[active, None])
    effective = matrices[8]@axes + implicit
    return standardize(movie@axes), standardize(implicit), standardize(effective)


class Design(session.Design):
    def features(self, data, probe, queries, users):
        manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
        self.user = users
        self.movie = np.r_[probe['item'], queries['item']].astype(int)-1
        self.profiles = []
        for name in ('J2-joint128-reg02', 'PQ2-factor200-frequency'):
            model = manifest['models'][name]
            assert ne.sha(model['training_receipt']) == model['receipt_sha256']
            artifact = model['model_artifact']
            path = Path(artifact['path'])
            assert ne.sha(path) == artifact['sha256']
            self.profiles.append(projected_profiles(path, data))

    def block(self, rows):
        anchor = self.anchor[rows]
        z = anchor-3.5
        cols = [np.ones(len(rows)), z, z*z]
        for movies, implicit, effective in self.profiles:
            m = movies[self.movie[rows]].astype(float)
            i = implicit[self.user[rows]].astype(float)
            e = effective[self.user[rows]].astype(float)
            cols.extend((i, e, m*i, m*e, i*z[:, None], e*z[:, None]))
        return np.column_stack(cols), anchor


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
