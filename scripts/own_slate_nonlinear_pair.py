"""Test group-address and nonlinear disagreement corrections against both individual fits."""
from pathlib import Path
import own_nonlinear_moments as nonlinear
import own_profile_pair as pair
import own_slate_moments as slate

OUT=Path('artifacts/own-slate-nonlinear-pair-20261127')


if __name__=='__main__':
    assert slate.PARENT==nonlinear.PARENT
    pair.run(slate.PARENT,[slate.OUT,nonlinear.OUT],['slate','nonlinear'],OUT)
