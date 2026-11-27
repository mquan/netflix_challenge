"""Test robust held-user reweighting of the recent movie-history and peer corrections."""
from pathlib import Path
import own_local_calibration_weights as calibration

STAGES = ['local-calibration-weights','similar-history','dated-neighbors','cosine-affinity','ordinal-peer-affinity']
OUT = Path('artifacts/own-neighborhood-calibration-weights-20261127')
RECEIPT = Path('experiments/OWN-neighborhood-calibration-weights-20261127.json')
RULE = ('Fit additional weights for four successive frozen movie-history and ordinal peer corrections. '
        'Use ridge 12 per user fold, bounds [-0.35,0.75], and the median of other-fold fits for held '
        'predictions. Require lower pooled RMSE and four improving folds before qualifying audit.')


if __name__=='__main__':
    calibration.run(STAGES,OUT,RULE,RECEIPT,'Reweighted movie history and ordinal peer corrections')
