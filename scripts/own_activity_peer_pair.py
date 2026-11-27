"""Combine activity-dependent forecast disagreement with the peer rating-scale adjustment."""
from pathlib import Path
import own_activity_disagreement_moments as activity
import own_peer_scale_moments as scale
import own_profile_pair as pair

OUT = Path('artifacts/own-activity-peer-pair-20261127')

if __name__ == '__main__':
    assert activity.PARENT == scale.PARENT
    stages = [activity.OUT, scale.OUT]
    if all(pair.stable.read(stage/'freeze.json')['selected'] == 'candidate' for stage in stages):
        pair.run(activity.PARENT, stages, ['activity', 'peer_scale'], OUT)
