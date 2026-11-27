"""Modulate the implicit neighborhood correction by exact per-query neighbor coverage."""
import ctypes
from pathlib import Path
import struct
import subprocess

import numpy as np

from gbdt_blend import PROBE, load
from own_epoch32_snapshot_mix import continuation
from own_integrated_anchor import freeze, gates, joint, ne, ret, save, screen, stable

ROOT = Path('artifacts/own-implicit-neighbor-support-20261127')
PARENT = Path('experiments/OWN-neighbor-omit-implicit-20261127.json')
RESULT = Path('experiments/OWN-implicit-neighbor-support-20261127.json')


def main(split=False, temporal=False, explicit=False):
    ROOT.mkdir(exist_ok=True)
    parent = stable.read(PARENT)
    static = joint.read_float(continuation.OUT/'combined.f32',parent['reference_sha256'])
    omitted = joint.read_float(Path(parent['qualifying_vector']).parent/'combined.f32',parent['source_sha256'])
    effect = static.astype(float)-omitted
    data = load('data/processed/netflix.bin')
    graph = Path('artifacts/neighbors64.bin')
    assert ne.sha(graph)==stable.read(Path('experiments/G1-residual-neighbors64.json'))['graph_artifact']['sha256']
    with graph.open('rb') as f:
        magic,_,movies,k = struct.unpack('<QQII',f.read(24))
        assert magic==0x4E46475241504831 and movies==data['items'] and k==64
        adj = np.fromfile(f,'<u2',movies*k)
        similarity = np.fromfile(f,'<f4',movies*k)
    sidecar = continuation.OUT/'epoch32.bin.nbr'
    assert ne.sha(sidecar)==parent['static_neighbors_sha256']
    weights = np.fromfile(sidecar,'<f4',offset=16+movies*k*4)
    assert len(weights)==movies*k
    queries = np.fromfile(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin',PROBE)
    assert np.all(queries['rating']==0)
    users = np.r_[data['probe']['user'],queries['user']]
    items = np.r_[data['probe']['item'],queries['item']]
    rows = np.argsort(users,kind='stable').astype('i')
    offsets = np.r_[0,np.bincount(users,minlength=data['users']).cumsum()].astype('int64')
    counts = np.empty(len(rows),'u1')
    direct = np.empty(len(rows),'f')
    libpath = ROOT/'support.dylib'
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC','scripts/own_implicit_neighbor_support.cpp','-o',str(libpath)],check=True)
    func = ctypes.CDLL(str(libpath.resolve())).neighbor_support
    address_only = np.empty_like(direct)
    same_day = np.empty_like(direct)
    direction, adjacent = np.empty_like(direct),np.empty_like(direct)
    query_day = np.r_[data['probe']['day'],queries['day']]
    arrays = [data['implicit_offsets'],data['implicit_items'],offsets,rows,items,adj,similarity,weights,direct,counts,
              data['train_offsets'],data['train_items'],data['train_days'],query_day,address_only,same_day,direction,adjacent]
    assert all(a.flags.c_contiguous for a in arrays)
    func.argtypes = [ctypes.c_int]*2+[ctypes.c_void_p]*len(arrays)
    func.restype = None
    func(data['users'],movies,*[a.ctypes.data for a in arrays])
    # The native scorer rounds the full prediction before the subtraction.
    largest = float(np.max(np.abs(direct-effect)))
    assert largest < 2e-6
    ix = ret.map_rows()
    n = len(data['probe'])
    def design(role):
        index = ix if role=='probex' else slice(n,None)
        coverage = np.tanh(np.log1p(counts[index].astype(float))-2.)
        return np.column_stack((np.ones(len(coverage)),coverage,coverage**2))
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    if split or temporal or explicit:
        arms = [('address-only',address_only,'Implicit contribution from neighbors with no observed training rating'),
                ('same-day',same_day,'Implicit contribution from neighbors with an observed training rating on the query day')]
        if temporal or explicit:
            p = stable.read(Path('experiments/OWN-implicit-same-day-20261127.json'))
            assert p['parent_sha256']==parent['selected_sha256'] and ne.sha(p['known_vector'])==p['known_sha256']
            parent = p
            arms = [('direction',direction,'Earlier minus later observed implicit neighbor weights, excluding the query day'),
                    ('adjacent-week',adjacent,'Observed implicit neighbor weights within seven days, excluding the query day')]
        if explicit:
            weights = np.fromfile(sidecar,'<f4',count=movies*k,offset=16)
            full,today,low,when = [np.empty_like(direct) for _ in range(4)]
            lib = ctypes.CDLL(str(libpath.resolve()))
            ptrs = [data['train_offsets'],data['train_items'],data['train_days'],data['train_ratings'],
                    offsets,rows,items,query_day,adj,similarity,weights,full,today,low,when]
            assert all(a.flags.c_contiguous for a in ptrs)
            lib.explicit_signals.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_double]+[ctypes.c_void_p]*len(ptrs)
            lib.explicit_signals.restype = None
            lib.explicit_signals(data['users'],movies,data['mean'],*[a.ctypes.data for a in ptrs])
            receipt = stable.read(Path('experiments/OWN-neighbor-omit-explicit-20261127.json'))
            no_stars = joint.read_float(ne.ROOT/'own-neighbor-omit-explicit-20261127/combined.f32',receipt['source_sha256'])
            largest = float(np.max(np.abs(static.astype(float)-no_stars-full)))
            assert largest < 2e-6
            arms = [('explicit-day',today,'Contribution from observed same-day neighbor rating residuals'),
                    ('explicit-below',low,'Contribution from below-baseline neighbor ratings'),
                    ('explicit-direction',when,'Earlier minus later observed neighbor rating residuals')]
        for name,signal,description in arms:
            output = Path(f'artifacts/own-implicit-{name}-20261127')
            result = Path(f'experiments/OWN-implicit-{name}-20261127.json')
            held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),signal[ix].astype(float))
            rec = dict(model=description,parent_sha256=parent['selected_sha256'],control=ctrl,development=score,
                       weights=w.tolist(),accepted=bool(ok),native_effect_check_max=largest,native_effect_check_rows=len(effect),
                       development_nonzero=int(np.count_nonzero(signal[ix])),qualifying_nonzero=int(np.count_nonzero(signal[n:])))
            if ok:
                q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
                freeze(output,rec,held,q,signal[n:].astype(float),w)
            save(result,rec)
            print(name,ok,score,rec.get('qualifying'),flush=True)
        return
    held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),effect[ix],design)
    rec = dict(model=__doc__,parent_sha256=parent['selected_sha256'],weights=w.tolist(),control=ctrl,development=score,
               accepted=bool(ok),native_effect_check_max=largest,native_effect_check_rows=len(effect))
    if ok:
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,effect[n:],w,design)
    save(RESULT,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', action='store_true')
    parser.add_argument('--temporal', action='store_true')
    parser.add_argument('--explicit', action='store_true')
    args = parser.parse_args()
    main(args.split,args.temporal,args.explicit)
