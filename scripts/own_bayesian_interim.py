"""Apply the frozen B3 transfer weight to its first 16 retained posterior draws."""
import hashlib
import importlib.util
import os
from pathlib import Path
import struct

import numpy as np

from own_integrated_anchor import joint, ne, ret, save, stable
from own_regularization_bayes_mean import PARENT, SCREEN, average, single

ROOT = Path('artifacts/own-b3-interim-20261127')
RESULT = Path('experiments/OWN-b3-interim-20261127.json')


def extract(path, expected_fingerprint, count):
    # The native saver publishes with atomic rename. Keep one descriptor for the entire read.
    with path.open('rb') as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            sha.update(chunk)
        digest = sha.hexdigest()
        f.seek(0)
        magic, fingerprint, rank, sweep, kept = struct.unpack('<QQIII', f.read(28))
        assert (magic, fingerprint, rank, sweep, kept) == (0x4E46504241595331, expected_fingerprint,128,32,16)
        f.seek(8*12 + 2*4 + 2*8, os.SEEK_CUR)
        for _ in range(8):
            f.seek(16, os.SEEK_CUR)
            for width in (4,4,8,8):
                length, = struct.unpack('<Q', f.read(8))
                f.seek(length*width, os.SEEK_CUR)
        length, = struct.unpack('<Q', f.read(8))
        assert length == count
        sums = np.fromfile(f,'<f8',length)
        rng_size, = struct.unpack('<Q',f.read(8))
        assert 0 < rng_size == os.fstat(f.fileno()).st_size-f.tell()
        assert np.isfinite(sums).all()
        return (sums/kept).astype('<f4'), digest


def main():
    parent = stable.read(PARENT)
    screen = stable.read(SCREEN)
    assert screen['parent_sha256'] == parent['selected_sha256']
    arm = screen['arms']['B3']
    assert arm['admitted']
    weight, = arm['weights']
    refit = stable.read(average.OUT/'refit.json')
    cmd = refit['command']
    assert cmd[cmd.index('--seed')+1] == '7'
    assert ne.sha(cmd[0]) == refit['binary_sha256']
    assert ne.sha(cmd[cmd.index('--data')+1]) == refit['data_sha256']
    log = (average.OUT/'training.log').read_text()
    fingerprint = int(log.split(' fingerprint=')[1].split()[0])
    q = joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
    b2info = stable.read(single.bayes.blend.OUT/'ablation-06/freeze.json')['qual_sources']['bayes']
    b2 = joint.read_float(ret.OUT/'bayes/model.f32', b2info['sha256'])
    raw, checkpoint_sha = extract(average.OUT/'model.bin', fingerprint, len(q))
    ROOT.mkdir(exist_ok=True)
    raw.tofile(ROOT/'posterior.f32')
    path = ROOT/'selected.f32'
    ne.clipped(q + weight*(raw.astype(float)-b2)).astype('<f4').tofile(path)
    hashes = dict(selected=ne.sha(path))
    rec = dict(model=__doc__, parent_sha256=parent['selected_sha256'], transferred_weight=weight,
               weight_screen_sha256=ne.sha(SCREEN), source_refit_sha256=ne.sha(average.OUT/'refit.json'),
               checkpoint_sha256=checkpoint_sha, fingerprint=fingerprint, sweep=32, kept=16,
               source_sha256=ne.sha(ROOT/'posterior.f32'), anchor_sha256=b2info['sha256'],
               qualifying_hashes=hashes, selected_sha256=hashes['selected'], qualifying_vector=str(path),
               matching_development_snapshot_available=False)
    save(ROOT/'freeze.json',rec)
    frozen = joint.read_float(path,hashes['selected'])
    replay = joint.read_float(ROOT/'posterior.f32',rec['source_sha256'])
    for i in range(0,len(q),4096):
        sl = slice(i,i+4096)
        np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+weight*(replay[sl].astype(float)-b2[sl])).astype('<f4'))
    ne.audit(ROOT,ne.LABELS)
    spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rec.update(qualifying=verifier.verify_audit(ROOT,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(RESULT,rec)
    print(rec['qualifying'])


if __name__ == '__main__':
    main()
