"""Test activity-dependent implicit GP correction after the epoch-23 K1 neighborhood blend."""
from pathlib import Path
import numpy as np
import own_profile_gp as profile
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

PARENT=Path('experiments/OWN-epoch23-k1-neighbors-20261127.json')
ROOT=Path('artifacts/own-epoch23-gp-transfer-20261127')
RESULT=Path('experiments/OWN-epoch23-gp-transfer-20261127.json')


def main():
    parent=stable.read(PARENT)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    original=stable.read(Path('experiments/OWN-profile-gp-20261127.json'))
    source=stable.read(profile.gp.OUT/'freeze.json')
    assert source['selected']=='GP-implicit-outputs'
    arm=source['arms'][source['selected']]
    entry=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models'][arm['reference']]
    anchor=joint.read_float(entry['vector'],original['reference_sha256'])
    raw=joint.read_float(profile.gp.OUT/'gp.1.f32',original['raw_sha256'])
    n=original['original_probe_replay_rows']
    np.testing.assert_array_equal(raw[:n],joint.read_float(arm['original'],arm['sha256']))
    ix=ret.map_rows()
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),raw[ix].astype(float)-anchor[ix])
    rec=dict(model='Gaussian process correction conditioned on original user and movie rating counts',
             parent_sha256=parent['selected_sha256'],source_sha256=original['raw_sha256'],reference_sha256=original['reference_sha256'],
             control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        delta=raw[n:].astype(float)-anchor[n:]
        old_parent=stable.read(profile.PARENT)
        old_base=joint.read_float(old_parent['qualifying_vector'],original['parent_sha256'])
        expected=joint.read_float(original['qualifying_vector'],original['selected_sha256'])
        np.testing.assert_array_equal(ne.clipped(old_base.astype(float)+original['weight']*delta).astype('<f4'),expected)
        base=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,base,delta,w)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
