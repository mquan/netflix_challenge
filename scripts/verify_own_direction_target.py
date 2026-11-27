"""Verify the frozen target against original query addresses, both recovered groups and training receipts."""
import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from gbdt_blend import PROBE

EXP = Path('experiments')
ART = Path('artifacts')
WIN = EXP/'OWN-implicit-explicit-direction-20261127.json'
REPORT = EXP/'OWN-direction-target-verification-20261127.json'
TARGET = .85725


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def check(p, digest):
    assert sha(p)==digest, p


def ancestry():
    registry = {}
    for path in EXP.glob('OWN*.json'):
        d = read(path)
        if isinstance(d,dict) and d.get('selected_sha256') and d.get('qualifying_vector'):
            registry[d['selected_sha256']] = path
    visited = {}
    def visit(h):
        if h in visited or h not in registry:
            return
        p = registry[h]
        d = read(p)
        check(d['qualifying_vector'],h)
        visited[h] = {'receipt':str(p),'receipt_sha256':sha(p)}
        for key in ('parent_sha256','incumbent_sha256'):
            if d.get(key):
                visit(d[key])
    visit(read(WIN)['selected_sha256'])
    stable = read(EXP/'OWN-final-overnight-20261126.json')['stable_subspace_diagnostic']
    earliest = read(EXP/'OWN-cohort-calibration-20261127.json')
    assert earliest['selected_sha256'] in visited and earliest['parent_sha256']==stable['sha256']
    check(stable['qualifying_vector'],stable['sha256'])
    check(stable['freeze'],stable['freeze_sha256'])
    root = read(stable['freeze'])
    assert root['qualifying_labels_used_for_fitting_or_selection'] is False
    assert root['parent'].endswith('/ablation-06')
    ablation = read(Path(root['parent'])/'freeze.json')
    assert not ablation['qualifying_labels_used_for_fitting']
    for v in ablation['qual_sources'].values():
        check(v['path'],v['sha256'])
    history = read(EXP/'OWN-overnight-20261126.json')
    check(history['baseline_receipt'],history['baseline_receipt_sha256'])
    assert Path(history['baseline_receipt']).name=='OWN17X-cf96-context-tree-20261124.json'
    base = read(history['baseline_receipt'])
    check(ART/'own17x-cf96-20261124/followup/freeze.json',base['freeze_sha256'])
    for p,h in history['additional_training_lineage_receipts'].items():
        check(p,h)
    producers = read(ART/'own-producer-bank-20261126/sources.json')
    producer_receipts = set()
    for entry in producers.values():
        receipt = read(entry['receipt'])
        assert receipt['provenance']=='Fresh execution of pinned upstream source; no released prediction inputs'
        assert receipt['command'] and receipt['finished']
        producer_receipts.add(entry['receipt'])
        for path,h in zip(entry['paths'],entry['sha256'],strict=True):
            assert h in receipt['outputs'].values()
            check(path,h)
    trajectories = read(ART/'own-trajectory-bank-20261126/sources.json')['predictions']
    for entry in trajectories.values():
        origin = read(entry['receipt'])
        assert origin['qualifying_labels_read'] is False and origin['source_sha256']
        for path,h in zip(entry['paths'],entry['sha256'],strict=True):
            check(path,h)
    rank = read(ART/'rank1000-knnf-20261125/inputs.json')
    assert rank['rank_parent_training_verified'] and rank['qualifying_targets_zero']
    native = read(ART/'own-joint-cohort-source-20261126/manifest.json')
    assert not native['query_outcomes_read']
    check('data/processed/netflix.bin',native['training_data_sha256'])
    for entry in native['models'].values():
        check(entry['training_receipt'],entry['receipt_sha256'])
        cmd = read(entry['training_receipt'])['command']
        assert cmd[1]=='joint' and cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        check(entry['vector'],entry['vector_sha256'])
    return dict(distinct_fresh_producer_receipts=len(producer_receipts),checked_paired_producer_columns=len(producers),
                checked_paired_trajectory_columns=len(trajectories),checked_native_factor_sources=len(native['models']),
                verified_prediction_receipts=visited,stable_subspace_sha256=stable['sha256'],
                stable_parent=root['parent'],checked_ablation_sources=len(ablation['qual_sources']),
                training_inventories=history['additional_training_lineage_receipts'],
                foundation=history['baseline_receipt'],foundation_receipt_sha256=history['baseline_receipt_sha256'])


def verify_rows(pred):
    dataset = ART/'qualifying/dataset'
    meta = read(dataset/'manifest.json')
    raw = Path(meta['qualifying'])
    check(raw,meta['qualifying_sha256'])
    for name in ('dense-to-raw-user.npy','qualifying-order.npy'):
        check(dataset/name,meta['outputs'][name])
    users = np.load(dataset/'dense-to-raw-user.npy')
    queries = np.fromfile(ART/'own-joint-cohort-source-20261126/zero-queries.bin',PROBE)
    order = np.load(dataset/'qualifying-order.npy')
    assert len(pred)==len(queries)==len(order)==2_817_131 and not queries['rating'].any()
    np.testing.assert_array_equal(users[queries['user']],order[order.dtype.names[0]])
    for field in ('item','day'):
        np.testing.assert_array_equal(queries[field],order[field])
    labels = ART/'private-audit/public619-meta-ridge-20261116/qual_ratings.csv.gz'
    label_hash = 'f52ba6e3d5a86818502d374e2a03bf95cf9b756f82d5c644450ee5171d592ec5'
    check(labels,label_hash)
    def addresses():
        movie = None
        dates = {}
        origin = datetime.date(1999,1,1)
        with raw.open() as f:
            for line in f:
                if line.rstrip().endswith(':'):
                    movie=int(line.rstrip()[:-1])
                else:
                    uid,iso = line.strip().split(',')
                    if iso not in dates:
                        dates[iso]=(datetime.date.fromisoformat(iso)-origin).days
                    yield int(uid),movie,dates[iso]
    chunks=[[],[]]
    partial=[[],[]]
    counts=[0,0]
    with gzip.open(labels,'rt') as f:
        assert next(f).strip()=='rating,is_test'
        for addr,row,label,p in zip(addresses(),order,f,pred,strict=True):
            assert tuple(row)==addr
            rating,group=map(int,label.split(','))
            assert group in (0,1) and 1<=rating<=5 and math.isfinite(p) and 1<=p<=5
            chunks[group].append((float(p)-rating)**2)
            counts[group]+=1
            if len(chunks[group])==4096:
                partial[group].append(math.fsum(chunks[group]))
                chunks[group].clear()
    assert counts==[1408789,1408342]
    out={}
    for group in range(2):
        partial[group].append(math.fsum(chunks[group]))
        out[f'source{group}']=dict(rows=counts[group],rmse=math.sqrt(math.fsum(partial[group])/counts[group]))
    return out,label_hash,meta['qualifying_sha256']


def main():
    winner=read(WIN)
    assert winner['accepted'] and winner['reconstructed_rows']==2817131 and winner['different_float32_values']==0
    path=Path(winner['qualifying_vector'])
    frozen=read(path.parent/'freeze.json')
    assert 'qualifying' not in frozen
    for key in ('weights','development','parent_sha256','selected_sha256'):
        assert frozen[key]==winner[key]
    check(path,winner['selected_sha256'])
    lineage=ancestry()
    scores,label_hash,query_hash=verify_rows(np.memmap(path,'<f4','r'))
    for group in scores:
        assert scores[group]['rows']==winner['qualifying'][group]['rows']
        assert abs(scores[group]['rmse']-winner['qualifying'][group]['rmse'])<1e-12
        assert scores[group]['rmse']<=TARGET
    report=dict(target=TARGET,both_recovered_groups_meet_target=True,qualifying=scores,
                frozen_vector=str(path),selected_sha256=winner['selected_sha256'],freeze_sha256=sha(path.parent/'freeze.json'),
                checked_original_query_addresses=len(np.memmap(path,'<f4','r')),labels_sha256=label_hash,
                original_qualifying_txt_sha256=query_hash,final_recipe_replay_float32_mismatches=winner['different_float32_values'],
                independent_score_method='math.fsum of squared errors by recovered group, after rowwise original-address checks',
                lineage=lineage,official_or_untouched_evaluation=False)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(scores)


if __name__=='__main__':
    main()
