"""Test the joint contribution of day-centered history and peer rating thresholds."""
from pathlib import Path
import own_agreement_signed_pair as pair
import own_ordinal_peer_affinity as peer
import own_session_centered_cosine as centered

OUT = Path('artifacts/own-session-ordinal-pair-20261127')
RECEIPT = Path('experiments/OWN-session-ordinal-pair-20261127.json')

if __name__=='__main__':
    assert centered.PARENT==peer.PARENT
    pair.run(centered.PARENT,[centered.OUT,peer.OUT],['centered','ordinal_peer'],OUT,RECEIPT,
             'Day-centered movie history and ordinal peer effects')
