"""Combine personal peer-star calibration and the two scales of co-rating similarity."""
from pathlib import Path
import own_agreement_signed_pair as pair
import own_multiscale_affinity as affinity
import own_personal_ordinal_peer as personal

OUT = Path('artifacts/own-personal-multiscale-pair-20261127')
RECEIPT = Path('experiments/OWN-personal-multiscale-pair-20261127.json')

if __name__=='__main__':
    assert personal.PARENT==affinity.PARENT
    pair.run(personal.PARENT,[personal.OUT,affinity.OUT],['personal_peer','multiscale'],OUT,RECEIPT,
             'Personal peer-star calibration and broad/fine movie affinities')
