"""Test whether ordinal peer ratings and within-user model ranks add complementary information."""
from pathlib import Path
import own_agreement_signed_pair as pair
import own_ordinal_peer_affinity as peer
import own_relative_rank_moments as rank

OUT = Path('artifacts/own-rank-peer-pair-20261127')
RECEIPT = Path('experiments/OWN-rank-peer-pair-20261127.json')

if __name__=='__main__':
    assert rank.PARENT==peer.PARENT
    pair.run(rank.PARENT,[rank.OUT,peer.OUT],['relative_rank','ordinal_peer'],OUT,RECEIPT,
             'Within-user rank agreement and ordinal peer effects')
