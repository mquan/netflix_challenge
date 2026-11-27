"""Share calibration slopes within movie clusters learned from the rating-address graph."""
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
import own_session_moments as session

OUT = Path('artifacts/own-movie-cluster-moments-20261127')
PARENT = Path('experiments/OWN-popularity-response-20261127.json')
DESCRIPTION = ('Learn 24 clusters from normalized movie co-rating graph coordinates with fixed '
               'seed and no rating values. Share score, date and user activity calibration slopes '
               'within each cluster. Use the standard fold-excluded donor correction and gate.')


class Design(session.Design):
    def features(self, data, probe, queries, users):
        folder = session.ne.ROOT/'own-session-latent-20261126'
        path = folder/'graph-coordinates.npy'
        manifest = session.stable.read(folder/'graph.json')
        assert not manifest['uses_rating_values'] and session.ne.sha(path)==manifest['embedding_sha256']
        x = np.load(path)
        x = x/np.linalg.norm(x, axis=1, keepdims=True).clip(.0001)
        _, group = kmeans2(x, 24, iter=24, seed=8291, minit='++', missing='raise')
        self.group = group[np.r_[probe['item'], queries['item']].astype(int)-1]
        self.activity = np.tanh((np.log1p(np.diff(data['train_offsets'])[users])-5)/1.5)
        self.day = (np.r_[probe['day'], queries['day']].astype('f')-1900)/850

    def block(self, rows):
        a = self.anchor[rows]
        z = a-3.5
        v = np.column_stack((np.ones(len(rows)), z, z*z, self.day[rows], self.activity[rows]))
        local = np.zeros((len(rows), 24, v.shape[1]))
        local[np.arange(len(rows)), self.group[rows]] = v
        return np.column_stack((v, local.reshape(len(rows), -1))), a


if __name__ == '__main__':
    session.run(Design, OUT, PARENT, DESCRIPTION)
