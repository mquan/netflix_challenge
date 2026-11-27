"""Gate the mean rank-128 correction on the agreement between its two forecasts."""
from pathlib import Path
import numpy as np
from own_bayes_single_transfer import RECEIPT, blend, development_inputs, ne, ret, save, stable


def main():
    parent, _, base, directions, y, folds, _ = development_inputs()
    a, b = directions['B3'], directions['B4']
    mean = (a+b)/2
    # This bounded covariate equals zero at a disagreement of 0.15 stars.
    gap = np.abs(a-b)
    agreement = (.15-gap)/(.15+gap)
    x = np.column_stack((mean, mean*agreement))
    def fit(mask):
        z = x[mask]
        return np.linalg.solve(z.T@z+np.diag([100,400]), z.T@(y-base)[mask])
    held = base.copy()
    for k in range(5):
        val = folds == k
        common, slope = fit(~val)
        held[val] += mean[val]*np.clip(common+slope*agreement[val],0,1)
    score = blend.metrics(ne.clipped(held),y,folds)
    ref = stable.read(RECEIPT)
    assert ref['parent_sha256']==parent['selected_sha256']
    fixed = ref['arms']['mean']['score']
    accepted = ret.qualifies(score,fixed)
    save(Path('experiments/OWN-bayes-agreement-screen-20261127.json'),dict(
        model='Mean B3/B4 minus B2 with fitted agreement-dependent weight',
        parent_sha256=parent['selected_sha256'],source_screen_sha256=ne.sha(RECEIPT),
        fixed=fixed,candidate=score,coefficients=fit(slice(None)).tolist(),accepted=bool(accepted)))
    print(score,accepted)


if __name__=='__main__':
    main()
