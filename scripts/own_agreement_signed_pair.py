"""Test and replay a joint blend of nearest-neighbor agreement and signed factor similarity."""
from pathlib import Path
import numpy as np
import own_neighbor_agreement as agreement
import own_opposite_movies as signed
import own_profile_pair as pair

OUT = Path('artifacts/own-agreement-signed-pair-20261127')
RECEIPT = Path('experiments/OWN-agreement-signed-pair-20261127.json')


def main():
    assert agreement.PARENT==signed.PARENT
    stages = [agreement.OUT, signed.OUT]
    if not all(pair.stable.read(stage/'freeze.json')['selected']=='candidate' for stage in stages):
        return
    pair.run(agreement.PARENT, stages, ['agreement', 'signed'], OUT)
    r = pair.stable.read(OUT/'freeze.json')
    if r['selected']=='control':
        pair.save(RECEIPT,r)
        return
    parent = pair.stable.read(agreement.PARENT)
    q = pair.refit.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    children = [pair.refit.read_float(stage/'selected.f32',
                pair.stable.read(stage/'freeze.json')['qualifying_hashes']['selected']) for stage in stages]
    frozen = pair.refit.read_float(OUT/'selected.f32',r['qualifying_hashes']['selected'])
    for start in range(0,len(q),8192):
        sl = slice(start,start+8192)
        base = q[sl].astype(float)
        pred = base.copy()
        for v,w in zip(children,r['weights']):
            pred += w*(v[sl].astype(float)-base)
        np.testing.assert_array_equal(pair.ne.clipped(pred).astype('<f4'),frozen[sl])
    pair.save(RECEIPT,dict(model='Neighbor agreement with signed factor similarity',
              development=r['candidate'],qualifying=pair.stable.read(OUT/'audit.json')['selected'],
              parent_sha256=parent['selected_sha256'],selected_sha256=r['qualifying_hashes']['selected'],
              weights=r['weights'],components=[pair.ne.sha(stage/'selected.f32') for stage in stages],
              qualifying_vector=str(OUT/'selected.f32'),known_vector=str(OUT/'known-selected.npy'),
              known_sha256=pair.ne.sha(OUT/'known-selected.npy'),different_float32_values=0,reconstructed_rows=len(q)))


if __name__=='__main__':
    main()
