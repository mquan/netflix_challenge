"""Estimate local rating bias among films with similar learned factor-model features."""
from pathlib import Path
import numpy as np
import own_similar_history_moments as history
from own_factor_coordinate_moments import factor_matrices

OUT = Path('artifacts/own-factor-history-20261127')
PARENT = Path('experiments/OWN-similar-history-20261127.json')
DESCRIPTION = ('Compare user rating biases within movie neighborhoods defined by the movie factors '
               'of J2 and PQ2. Center movie factors and normalize each movie within each model before '
               'concatenation. Use the same seeded random partitions and held-user calibration protocol '
               'as the co-rating graph experiment. Test on top of that verified ensemble.')


class Design(history.Design):
    def embedding(self, data):
        ne, stable = history.session.ne, history.session.stable
        manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
        views = []
        for name in ('J2-joint128-reg02', 'PQ2-factor200-frequency'):
            r = manifest['models'][name]
            assert ne.sha(r['training_receipt'])==r['receipt_sha256']
            artifact = r['model_artifact']
            path = Path(artifact['path'])
            assert ne.sha(path)==artifact['sha256']
            movie = np.array(factor_matrices(path,data['users'],data['items'],(9,))[9], dtype=float)
            movie -= movie.mean(0)
            views.append(movie/np.linalg.norm(movie,axis=1,keepdims=True).clip(1e-6))
        return np.column_stack(views)


if __name__=='__main__':
    history.session.run(Design,OUT,PARENT,DESCRIPTION)
