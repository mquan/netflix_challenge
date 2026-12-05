#!/usr/bin/env python3
"""Resource-admitted original Tx20, independent of the active RBM50 native job."""
import datetime as dt
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np
import upstream_latent90_local as original
import upstream_latent90_early_support as early

u=original.u
OLD_RUN,OLD_TREE,OLD_REPORT=original.RUN,original.TREE,original.REPORT
ORIGINAL_PREPARE=original.prepare
REAL_POPEN=subprocess.Popen
RUN=u.ROOT/'artifacts/upstream-tx20lat-parallel'
TREE=RUN/'source'
REPORT=u.ROOT/'experiments/upstream-tx20lat-parallel'
PARAMS=dict(original.JOBS['tx20lat'][1])
COMMAND=['./target/release/fit','tx','tx20lat','-p','pipeline-new.toml','--final','--preds','preds_new']
MARKER=OLD_TREE/'preds_new/tx20lat.delegated.json'

def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()

def process(pid):
    row=subprocess.run(['ps','-p',str(pid),'-o','ppid=,stat=,lstart=,command='],capture_output=True,text=True).stdout.strip()
    if not row:return None
    fields=row.split(None,7)
    if len(fields)!=8 or fields[1].startswith('Z'):return None
    return dict(ppid=int(fields[0]),state=fields[1],identity=' '.join(fields[2:7]),command=fields[7])

def same_owner(left,right):
    return bool(left and right and all(left[k]==right[k] for k in ['identity','command']))

def parent_plan():
    saved=original.RUN,original.TREE,original.REPORT
    original.RUN,original.TREE,original.REPORT=OLD_RUN,OLD_TREE,OLD_REPORT
    try:return ORIGINAL_PREPARE()
    finally:original.RUN,original.TREE,original.REPORT=saved

def verify():
    plan=u.read(REPORT/'plan.json')
    for rel,digest in plan['bound_files'].items():
        if u.sha(u.ROOT/rel)!=digest:raise ValueError('Private Tx source/input changed: '+rel)
    if plan['model_environment']!=PARAMS or plan['model_command']!=COMMAND:raise ValueError('Original Tx recipe changed')
    if np.any(np.load(TREE/'data/qual/ratings.npy',mmap_mode='r')):raise ValueError('Nonzero qualifying targets')
    return plan

def prepare():
    if (REPORT/'plan.json').exists():return verify()
    if RUN.exists() or REPORT.exists():raise ValueError('Partial private Tx setup preserved')
    base=parent_plan();bindings=dict(base['bound_files'])
    RUN.mkdir();REPORT.mkdir();TREE.mkdir()
    # Copy code and the exact verified executables, never old prediction values.
    for rel,digest in base['bound_files'].items():
        path=u.ROOT/rel
        if not path.is_relative_to(OLD_TREE):continue
        name=path.relative_to(OLD_TREE)
        if name.parts[0] in {'data','preds_new'}:continue
        target=TREE/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        if u.sha(target)!=digest:raise ValueError('Private source copy differs')
        bindings[str(target.relative_to(u.ROOT))]=digest
    (TREE/'data').symlink_to(OLD_TREE/'data',target_is_directory=True)
    for path in [Path(__file__),OLD_REPORT/'plan.json',Path(original.__file__),Path(early.__file__)]:
        bindings[str(path.relative_to(u.ROOT))]=u.sha(path)
    plan=dict(created=stamp(),source_pin=u.PIN,bound_files=bindings,model_command=COMMAND,model_environment=PARAMS,
        original_registry_job=base['original_registry_jobs']['tx20lat'],original_plan_sha256=u.sha(OLD_REPORT/'plan.json'),
        capacity=dict(factors=20,neighbors=25,epochs_per_phase=20,seed='unchanged original default42'),
        admission=base['admission'],qualifying_labels_read=False,
        delegation='Reserve the old Tx prefix only at actual native launch, while its RBM child remains live. Its frozen serial supervisor may retire at the existing partial-output guard after RBM completes; no native child is stopped. Publish only fully verified actual Tx outputs with explicit reuse lineage. Never fabricate a completed training receipt.')
    u.write(REPORT/'plan.json',plan);return verify()

def reserve():
    if MARKER.exists():raise ValueError('Existing delegation reservation preserved')
    status=u.read(OLD_REPORT/'status.json');pid=status.get('pid');child=process(pid) if pid else None
    if (status.get('job')!='rbm50lat' or not child or child['ppid']!=70300 or
            'fit rbm rbm50lat' not in child['command']):
        raise RuntimeError('Original serial owner has advanced; do not launch a duplicate Tx')
    out=OLD_TREE/'preds_new'
    if list(out.glob('tx20lat.*')):raise ValueError('Existing original Tx outputs preserved')
    u.write(MARKER,dict(state='delegated_not_complete',created=stamp(),producer_plan_sha256=u.sha(REPORT/'plan.json'),
        producer_report=str(REPORT.relative_to(u.ROOT)),rule='Prevent duplicate serial Tx start; original RBM training continues. This marker is not a model completion receipt.'))
    after=process(pid)
    if not same_owner(child,after):
        MARKER.unlink()
        raise RuntimeError('RBM owner changed during reservation; original scheduler retained')
    u.write(REPORT/'delegation.json',dict(state='reserved_while_original_rbm_native_live',observed=stamp(),
        rbm_pid=pid,actual_rbm_process=child,no_native_job_stopped=True))

def launch(command,*args,**kwargs):
    if command!=COMMAND:return REAL_POPEN(command,*args,**kwargs)
    reserve()
    try:child=REAL_POPEN(command,*args,**kwargs)
    except BaseException:
        # No Tx was started. Restore the baseline serial scheduler's namespace.
        MARKER.unlink();raise
    u.write(REPORT/'native-launch.json',dict(pid=child.pid,command=command,observed=stamp(),
        plan_sha256=u.sha(REPORT/'plan.json')))
    return child

def publish():
    record=u.read(REPORT/'tx20lat-receipt.json')
    if record['plan_sha256']!=u.sha(REPORT/'plan.json'):raise ValueError('Private native receipt plan mismatch')
    text=(REPORT/'tx20lat.log').read_text();prefix=early.first_phase_prefix(text)
    if prefix is None or [int(v) for v in re.findall(r'^Epoch\s+(\d+)(?:\s|$)',text.split('fulltrain => qual\n',1)[1],re.M)]!=list(range(1,21)):
        raise ValueError('Both original20-epoch Tx phases required')
    for rel,digest in record['outputs'].items():
        if not (rel.startswith('preds_new/tx20lat.') or rel.startswith('preds_new/lat/tx20lat.')):
            raise ValueError('Unexpected publication path')
        source=TREE/rel;target=OLD_TREE/rel
        if u.sha(source)!=digest:raise ValueError('Completed private output changed')
        if target.exists():
            if u.sha(target)!=digest:raise ValueError('Existing original output differs; preserve both')
        else:
            target.parent.mkdir(parents=True,exist_ok=True);u.link_or_copy(source,target)
        if u.sha(target)!=digest:raise ValueError('Published private output differs')
    shutil.copyfile(REPORT/'tx20lat.log',OLD_REPORT/'tx20lat.log')
    publication=dict(record,fit_performed=False,reused_from=dict(source_report=str(REPORT),
        producer_receipt_sha256=u.sha(REPORT/'tx20lat-receipt.json'),producer_plan_sha256=u.sha(REPORT/'plan.json')))
    temp=OLD_REPORT/'tx20lat-receipt.publication.tmp';u.write(temp,publication)
    temp.replace(OLD_REPORT/'tx20lat-receipt.json')
    if MARKER.exists():MARKER.unlink()
    u.write(REPORT/'publication.json',dict(state='verified_complete_original_tx_published',observed=stamp(),
        original_publication_receipt_sha256=u.sha(OLD_REPORT/'tx20lat-receipt.json'),both_phases_epochs=20,
        no_native_training_interrupted=True))

def configure():
    original.RUN,original.TREE,original.REPORT=RUN,TREE,REPORT
    original.JOBS={'tx20lat':('tx',PARAMS)}
    original.prepare=verify

def run():
    prepare();configure();subprocess.Popen=launch
    # Reuse the unchanged original single-model control, resource admission,
    # environment filtering, full-capacity native fit and output verification.
    original.run();publish()

def supports(owner_pid):
    prepare();configure()
    report=REPORT/'early-support';report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():raise ValueError('Existing private support watch preserved')
    identity=process(owner_pid)
    if not identity or 'upstream_tx20lat_parallel.py' not in identity['command']:raise ValueError('Actual private Tx owner required')
    early.REPORT=report;early.OUT=TREE/'preds_new/lat-early'
    u.write(report/'plan.json',dict(created=stamp(),producer_plan_sha256=u.sha(REPORT/'plan.json'),
        watcher_sha256=u.sha(Path(__file__)),extractor_sha256=u.sha(Path(early.__file__)),
        feature_columns=40,qualifying_labels_read=False,scope='Exact original Tx first-phase20 user/item components; both query sets use the trainx factors. Full model training continues.'))
    while True:
        log=REPORT/'tx20lat.log';prefix=early.first_phase_prefix(log.read_text()) if log.exists() else None
        if prefix is not None:break
        if not same_owner(identity,process(owner_pid)):raise RuntimeError('Private owner ended before first-phase support output; no restart')
        time.sleep(30)
    result=early.extract('tx20lat',prefix)
    u.write(report/'completion.json',dict(state='complete_original40_paired_supports',observed=stamp(),
        receipt_sha256=u.sha(report/'tx20lat-receipt.json'),feature_columns=40,
        all_rows_independently_replayed_bitwise=result['all_support_rows_independently_replayed_bitwise'],
        native_two_phase_completion_claimed=False))
    # Combine complete source families, without waiting for either second phase.
    rbm= u.ROOT/'experiments/upstream-latent90-early-support/rbm50lat-receipt.json'
    while not rbm.exists():
        if not process(70300) and not (OLD_REPORT/'rbm50lat-receipt.json').exists():
            raise RuntimeError('Original RBM owner ended without its first-phase support receipt')
        time.sleep(30)
    receipts=[u.read(rbm),result];outputs={}
    for receipt in receipts:
        if not receipt['all_support_rows_independently_replayed_bitwise']:raise ValueError('Full support gather proof required')
        for rel,digest in {**receipt['factor_sha256'],**receipt['support_sha256']}.items():
            if u.sha(u.ROOT/rel)!=digest:raise ValueError('Support source/output changed')
        outputs.update(receipt['support_sha256'])
    if len(outputs)!=180:raise ValueError('Expected all90 paired support columns')
    u.write(report/'combined90.json',dict(state='complete_original90_paired_supports',observed=stamp(),
        family_receipts={str(p.relative_to(u.ROOT)):u.sha(p) for p in [rbm,report/'tx20lat-receipt.json']},
        support_sha256=outputs,feature_columns=90,query_vectors=180,all_rows_independently_replayed_bitwise=True,
        qualifying_labels_read=False,native_two_phase_completion_claimed=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--supports':supports(int(sys.argv[2]))
    else:run()
