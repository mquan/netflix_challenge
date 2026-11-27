"""Test joint conditional star-distribution corrections for peers and rated movie history."""
from pathlib import Path
import own_agreement_signed_pair as pair
import own_history_star_peer as neural
import own_cosine_tail_affinity as tails

OUT = Path('artifacts/own-history-star-tail-pair-20261127')
RECEIPT = Path('experiments/OWN-history-star-tail-pair-20261127.json')

if __name__=='__main__':
    assert neural.PARENT==tails.PARENT
    pair.run(neural.PARENT,[neural.OUT,tails.OUT],['neural_peer','history_tails'],OUT,RECEIPT,
             'Neural peer-rating probabilities and similar-movie rating tails')
