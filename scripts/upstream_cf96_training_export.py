#!/usr/bin/env python3
"""Export our CF96 training predictions from epoch-95 checkpoints, without fitting."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import traceback

import numpy as np

import upstream_repro as u
from upstream_research_footprints_native_original_scope import footprints

ROOT = u.ROOT
PARENT = ROOT / 'artifacts/upstream-cfnade-checkpoint'
RUN = ROOT / 'artifacts/upstream-cf96-training-export'
REPORT = ROOT / 'experiments/upstream-cf96-training-export'
BANK = ROOT / 'experiments/upstream-cf96-complete-bank'
SOURCE = ROOT / 'research/cfnade_fast/export_training.rs'
PHASES = {'trainx': 'probex', 'fulltrain': 'qual'}
GIB = 2**30
FAMILY = 6 * GIB
TOTAL = 24 * GIB
DISK = int(18.75 * GIB)
RESERVE = 2 * GIB
BASELINE = ROOT / 'experiments/upstream-full-context-catboost-execution-v1/first-scientific-baseline.json'
LANES = (
    ROOT / 'experiments/full-upstream-reproduction/runner.lock',
    ROOT / 'experiments/upstream-source-extension/run.lock',
)


def status(state, **fields):
    u.write(REPORT / 'status.json', dict(state=state, owner_pid=os.getpid(), **fields))


def prepare():
    canonical = u.read(ROOT / 'experiments/upstream-cfnade-parallel/plan.json')
    manifest = u.read(BANK / 'manifest.json')
    proof = u.read(BANK / 'independent-verification.json')
    if u.sha(BANK / 'manifest.json') != proof['manifest_sha256']:
        raise ValueError('Independently verified CF96 bank changed')
    bindings = manifest['source_sha256']
    for path in (RUN, RUN / 'reference', RUN / 'preds_new', RUN / 'data'):
        path.mkdir()
    shutil.copytree(PARENT / 'source/src', RUN / 'src')
    for name in ('Cargo.toml', 'Cargo.lock'):
        shutil.copyfile(PARENT / 'source' / name, RUN / name)
    shutil.copyfile(SOURCE, RUN / 'src/bin/cfnade-export-training.rs')
    for phase, query in PHASES.items():
        source = PARENT / 'parallel-checkpoints' / phase
        target = RUN / 'checkpoints' / phase
        (target / 'epoch-00095').mkdir(parents=True)
        pointer = u.read(source / 'latest.json')
        if pointer['epoch'] != 95:
            raise ValueError('Full epoch-95 checkpoint required')
        epoch = source / 'epoch-00095'
        state = u.read(epoch / 'state.json')
        if state['identity']['train'] != phase or state['identity']['query'] != query:
            raise ValueError('Checkpoint data binding differs')
        inputs = [source / 'owner.json', source / 'latest.json', epoch / 'state.json']
        inputs.extend(epoch / name for name in state['files'])
        for path in inputs:
            expected = bindings[str(path.relative_to(ROOT))]
            if u.sha(path) != expected:
                raise ValueError(f'Checkpoint input changed: {path}')
            os.link(path, target / path.relative_to(source))
        orig = PARENT / 'source/preds_new' / f'cfnade-96.{query}.npy'
        if u.sha(orig) != bindings[str(orig.relative_to(ROOT))]:
            raise ValueError('Held predictions differ from verified bank')
        os.link(orig, RUN / 'reference' / orig.name)
        for split in (phase, query):
            (RUN / 'data' / split).symlink_to(u.FRESH / 'data' / split, target_is_directory=True)

    # Bind the isolated compilation inputs and use the original scientific baseline.
    for rel, digest in bindings.items():
        path = ROOT / rel
        try:
            source_rel = path.relative_to(PARENT / 'source')
        except ValueError:
            continue
        if source_rel.parts[0] == 'src' or source_rel.name in ('Cargo.toml', 'Cargo.lock'):
            if u.sha(RUN / source_rel) != digest:
                raise ValueError(f'Isolated model source mismatch: {source_rel}')
    u.write(REPORT / 'plan.json', dict(
        phases=PHASES, epochs_fitted=0, source_id=canonical['source_id'],
        data_id=canonical['data_id'], data_sha256=canonical['input_sha256'],
        checkpoint_bank_sha256=proof['manifest_sha256'], baseline_sha256=u.sha(BASELINE),
        exporter_sha256=u.sha(SOURCE), runner_sha256=u.sha(Path(__file__)),
        family_bytes=FAMILY, aggregate_bytes=TOTAL, disk_floor_bytes=DISK,
        output_reserve_bytes=RESERVE, reference_replay='bitwise before each export',
        public_prediction_values_read=False, qualifying_labels_read=False,
    ))
    return canonical


def resources():
    vm = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    pages = int(re.search(r'page size of (\d+)', vm)[1])
    compressor = pages * int(re.search(r'Pages occupied by compressor:\s+(\d+)', vm)[1])
    swap = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'vm.swapusage'], text=True)
    value, unit = re.search(r'used\s*=\s*([0-9.]+)([KMGT])', swap).groups()
    swap_bytes = float(value) * 1024**('KMGT'.index(unit) + 1)
    return dict(compressor_bytes=compressor, swap_bytes=swap_bytes,
                disk_free_bytes=shutil.disk_usage(RUN).free)


def admissible(sample, base_swap, reserve):
    return (sample['compressor_bytes'] < (4.5 if reserve else 5) * GIB
            and sample['swap_bytes'] <= base_swap + 128 * 2**20
            and sample['disk_free_bytes'] >= DISK + RESERVE)


def await_admission(lanes, base_swap):
    stable = 0
    while stable < 3:
        sample = resources()
        if not admissible(sample, base_swap, True):
            stable = 0
            status('waiting_for_memory_or_disk', **sample)
        else:
            locked = []
            try:
                for lane in lanes:
                    fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked.append(lane)
                workers = footprints()
                physical = sum(row['bytes'] for row in workers.values())
                rss = sum(row['rss_bytes'] for row in workers.values())
                if max(physical, rss) + FAMILY <= TOTAL:
                    stable += 1
                    status('checking_stable_reservation', stable_samples=stable,
                           aggregate_physical_bytes=physical, aggregate_rss_bytes=rss, **sample)
                else:
                    stable = 0
                    status('waiting_for_aggregate_headroom', **sample)
            except BlockingIOError:
                stable = 0
                status('waiting_for_existing_research_lanes', **sample)
            except (OSError, RuntimeError) as error:
                stable = 0
                status('waiting_for_stable_resource_sample', detail=str(error), **sample)
            if stable < 3:
                for lane in locked:
                    fcntl.flock(lane, fcntl.LOCK_UN)
        if stable < 3:
            time.sleep(10)


def run_owned(label, command, env, lanes, base_swap):
    if lanes is None:
        with (REPORT / f'{label}.log').open('xb') as log:
            child = subprocess.Popen(command, cwd=RUN, env=env, stdout=log,
                                     stderr=subprocess.STDOUT)
            status(label, worker_pid=child.pid, resource_override=True)
            try:
                if child.wait() != 0:
                    raise RuntimeError(f'{label} failed, see its preserved log')
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        return
    with (REPORT / f'{label}.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=RUN, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 pass_fds=tuple(lane.fileno() for lane in lanes))
        try:
            status(label, worker_pid=child.pid)
            while child.poll() is None:
                time.sleep(2)
                if child.poll() is not None:
                    break
                try:
                    sample = resources()
                    rows = footprints(child.pid)
                    own = [row for pid, row in rows.items() if os.getpgid(int(pid)) == child.pid]
                    totals = tuple(sum(row[key] for row in rows.values()) for key in ('bytes', 'rss_bytes'))
                    own_totals = tuple(sum(row[key] for row in own) for key in ('bytes', 'rss_bytes'))
                except (OSError, RuntimeError):
                    if child.poll() is not None:
                        break
                    raise
                if (not admissible(sample, base_swap, False) or max(totals) > TOTAL
                        or max(own_totals) > FAMILY):
                    raise RuntimeError(f'Export exceeded its resource guard: {sample}, {totals}, {own_totals}')
            if child.wait() != 0:
                raise RuntimeError(f'{label} failed, see its preserved log')
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()


def execute(plan, lanes):
    env = u.environment()
    for key in list(env):
        if key.startswith('CF_'):
            env.pop(key)
    env.update(CARGO_TARGET_DIR=str(RUN/'target'), CARGO_NET_OFFLINE='true',
               CARGO_BUILD_JOBS='1', RAYON_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               CF_CHECKPOINT_DIR=str(RUN/'checkpoints'),
               CF_CHECKPOINT_SOURCE=plan['source_id'], CF_CHECKPOINT_DATA=plan['data_id'])
    base_swap = None
    if lanes is not None:
        base_swap = u.read(BASELINE)['swap_used_bytes']
        await_admission(lanes, base_swap)
    for rel, sha in plan['input_sha256'].items():
        if u.sha(ROOT / rel) != sha:
            raise ValueError(f'Original CF96 dataset changed: {rel}')
    cargo = u.BASE / 'toolchain/cargo/bin/cargo'
    run_owned('building_exporter', [str(cargo), 'build', '--release', '--locked', '--offline',
                                   '--bin', 'cfnade-export-training'], env, lanes, base_swap)
    binary = RUN / 'target/release/cfnade-export-training'
    outputs = {}
    for phase in PHASES:
        run_owned(f'exporting_{phase}', [str(binary), phase], env, lanes, base_swap)
        partial = RUN / 'preds_new' / f'cfnade-96.{phase}.partial.npy'
        final = RUN / 'preds_new' / f'cfnade-96.{phase}.npy'
        expected_rows = u.read(RUN/'checkpoints'/phase/'owner.json')['train_rows']
        values = np.load(partial, mmap_mode='r', allow_pickle=False)
        if values.shape != (expected_rows,) or values.dtype != np.float32:
            raise ValueError(f'Wrong original row shape or type: {phase}')
        del values
        digest = u.sha(partial)
        partial.rename(final)
        outputs[phase] = dict(path=str(final), rows=expected_rows, sha256=digest)
    u.write(REPORT / 'receipt.json', dict(state='complete', epochs_fitted=0,
            qualifying_labels_read=False, public_prediction_values_read=False, resource_override=lanes is None,
            binary_sha256=u.sha(binary), outputs=outputs))
    status('complete')


def run_now():
    planned = u.read(REPORT / 'plan.json')
    canonical_path = ROOT / 'experiments/upstream-cfnade-parallel/plan.json'
    canonical = u.read(canonical_path)
    if (planned['phases'] != PHASES
            or planned['source_id'] != canonical['source_id']
            or planned['data_id'] != canonical['data_id']
            or planned['data_sha256'] != canonical['input_sha256']
            or planned['exporter_sha256'] != u.sha(RUN / 'src/bin/cfnade-export-training.rs')):
        raise ValueError('Isolated export preparation differs')
    if any((RUN / 'preds_new').iterdir()) or (REPORT / 'receipt.json').exists():
        raise ValueError('Existing CF96 export outputs preserved')
    with (REPORT / 'direct-run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        override = REPORT / 'resource-override.json'
        if override.exists():
            raise ValueError('Existing direct execution evidence preserved')
        u.write(override, dict(owner_pid=os.getpid(), plan_sha256=u.sha(REPORT / 'plan.json'),
                runner_sha256=u.sha(Path(__file__)), canonical_sha256=u.sha(canonical_path),
                authorization='User requested removal of headroom restrictions for this CF96 export.',
                resource_limits_applied=False, takes_shared_research_lanes=False))
        status('verifying_dataset', resource_override=True)
        execute(canonical, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-now', action='store_true',
                        help='run the existing isolated export without resource admission')
    args = parser.parse_args()
    try:
        if args.run_now:
            run_now()
        else:
            REPORT.mkdir()
            status('preparing_isolated_export')
            plan = prepare()
            with LANES[0].open('rb') as primary, LANES[1].open('rb') as gpu:
                execute(plan, (primary, gpu))
    except (Exception, KeyboardInterrupt) as error:
        status('failed', detail=str(error))
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
