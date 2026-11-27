"""Fit joint weights for factor-based and time-banded movie neighborhoods."""
from pathlib import Path

import own_dated_neighbors as dated
import own_factor_history_moments as factor
import own_profile_pair as pair

OUT = Path('artifacts/own-history-neighborhood-pair-20261127')

if __name__ == '__main__':
    assert dated.PARENT == factor.PARENT
    stages = [factor.OUT, dated.OUT]
    if all(pair.stable.read(stage/'freeze.json')['selected'] == 'candidate' for stage in stages):
        pair.run(dated.PARENT, stages, ['factor', 'dated'], OUT)
