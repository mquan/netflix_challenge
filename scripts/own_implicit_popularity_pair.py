"""Test whether the two user-profile corrections improve on each other."""
from pathlib import Path
import own_implicit_coordinate_moments as implicit
import own_popularity_response_moments as popularity
import own_profile_pair as pair

OUT = Path('artifacts/own-implicit-popularity-pair-20261127')

if __name__ == '__main__':
    assert implicit.PARENT == popularity.PARENT
    pair.run(implicit.PARENT, [implicit.OUT, popularity.OUT], ['implicit', 'popularity'], OUT)
