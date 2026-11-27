"""Fit a joint mixture if direct movie similarity and directional timing clear development."""
from pathlib import Path
import own_agreement_signed_pair as pair
import own_cosine_affinity as cosine
import own_directional_neighbors as directional

OUT = Path('artifacts/own-directional-cosine-pair-20261127')
RECEIPT = Path('experiments/OWN-directional-cosine-pair-20261127.json')

if __name__=='__main__':
    assert cosine.PARENT==directional.PARENT
    pair.run(cosine.PARENT,[directional.OUT,cosine.OUT],['directional','cosine'],OUT,RECEIPT,
             'Directional timing and direct movie cosine similarity')
