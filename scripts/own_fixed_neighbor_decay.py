"""Test a 180-day half-life for the learned rank-64 neighborhood at inference."""
from pathlib import Path
import struct
import subprocess

import numpy as np

from own_epoch32_snapshot_mix import PARENT, continuation
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT = Path('artifacts/own-fixed-neighbor-decay-20261127')
RESULT = Path('experiments/OWN-fixed-neighbor-decay-20261127.json')


def main(mode='decay'):
    root = ROOT if mode=='decay' else Path(f'artifacts/own-neighbor-{mode}-20261127')
    result = RESULT if mode=='decay' else Path(f'experiments/OWN-neighbor-{mode}-20261127.json')
    root.mkdir(exist_ok=True)
    parent = stable.read(PARENT)
    protocol = stable.read(continuation.OUT/'protocol.json')
    assert protocol == stable.read(Path('experiments/OWN-integrated-continuation-protocol-20261127.json'))
    binary = protocol['command'][0]
    assert ne.sha(binary) == protocol['binary_sha256']
    model = continuation.OUT/'epoch32.bin'
    original = Path(str(model)+'.nbr').read_bytes()
    assert struct.unpack('<Q',original[:8])[0] == 0x4E46494E54474E31
    local = root/'model.bin'
    if not local.exists():
        local.symlink_to(model.resolve())
    assert local.resolve() == model.resolve()
    sidecar = Path(str(local)+'.nbr')
    nuser = len(ne.history('trainx','user_cnts'))
    beta = np.full(nuser,np.log(2)/180,dtype='<f4')
    if mode=='decay':
        sidecar.write_bytes(struct.pack('<Q',0x4E46494E54474E32)+original[8:]+beta.tobytes())
    else:
        # Native checkpoint stores the explicit and implicit edge-weight arrays consecutively.
        edges = len(ne.history('trainx','item_cnts'))*64
        assert len(original)==16+2*edges*4
        weights = np.frombuffer(original,dtype='<f4',offset=16).copy().reshape(2,edges)
        weights[0 if mode=='omit-explicit' else 1].fill(0)
        sidecar.write_bytes(original[:16]+weights.tobytes())
    output = root/'combined.f32'
    cmd = [binary,'eval-integrated','--data','data/processed/netflix.bin','--model',str(local),
           '--graph','artifacts/neighbors64.bin','--append-unlabeled-queries',
           str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),'--predictions',str(output)]
    subprocess.run(cmd,check=True)
    raw = np.memmap(output,'<f4','r')
    ref = np.memmap(continuation.OUT/'combined.f32','<f4','r')
    n = 1408395
    assert len(raw)==len(ref)==4225526 and np.isfinite(raw).all()
    np.testing.assert_array_equal(ref[:n],joint.read_float(continuation.OUT/'epoch32.f32',parent['probe_sha256']))
    np.testing.assert_array_equal(ref,np.memmap(Path(parent['qualifying_vector']).parent/'combined.f32','<f4','r'))
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    rows = ret.map_rows()
    held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),raw[rows].astype(float)-ref[rows])
    rec = dict(model=__doc__,half_life_days=180,command=cmd,parent_sha256=parent['selected_sha256'],
               checkpoint_sha256=ne.sha(model),static_neighbors_sha256=ne.sha(str(model)+'.nbr'),
               temporal_neighbors_sha256=ne.sha(sidecar),source_sha256=ne.sha(output),reference_sha256=ne.sha(continuation.OUT/'combined.f32'),
               control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if mode!='decay':
        rec.update(model=f'Reweight the isolated {mode[5:]} neighborhood contribution from integrated epoch 32')
        rec.pop('half_life_days')
        rec['modified_neighbors_sha256'] = rec.pop('temporal_neighbors_sha256')
    if ok:
        q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(root,rec,held,q,raw[n:].astype(float)-ref[n:],w)
    save(result,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['decay','omit-explicit','omit-implicit'],default='decay')
    main(parser.parse_args().mode)
