#!/usr/bin/env python3
"""Own the full two-trajectory calibration and independent replay."""

import argparse
from contextlib import ExitStack
import fcntl
import importlib.metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import upstream_full_context_catboost_supervision as supervision
import upstream_remote_weekend_override_runtime as runtime
import upstream_two_remote_trajectories_study_v1 as study


ROOT = runtime.ROOT
FAMILY = supervision.family
BASELINE = supervision.study.BASELINE
BASELINE_SHA = supervision.study.BASELINE_SHA
REPORT = ROOT / 'experiments/upstream-two-remote-trajectories-execution-v1'
PROGRAM = Path(__file__).resolve()
LANES = (ROOT / 'experiments/full-upstream-reproduction/runner.lock',
         ROOT / 'experiments/upstream-source-extension/run.lock')
PHASES = {'known': (study.FIT, study.FIT_STATE), 'freeze': (study.FREEZE, study.FREEZE_STATE),
          'independent': (study.PROOF, study.PROOF_STATE)}
LIMIT = 3 * 2**30
INVENTORY = 256 * 2**20
COMPLETE = 'complete_owned_two_remote_trajectories_full_ridge_pair_and_independent_replay'


def save(name, value):
    runtime.write(REPORT / name, value, exclusive=True)


def status(state, **fields):
    supervision.status(REPORT / 'status.json', dict(state=state, observed=runtime.stamp(), **fields))


def bind(*paths):
    bindings = {}
    for path in paths:
        study.incoming.bind_path(bindings, Path(path))
    return bindings


def declaration():
    sources = bind(PROGRAM, study.__file__, study.inputs.__file__, study.incoming.__file__,
                   study.ridge.__file__, study.replay.__file__, runtime.__file__,
                   supervision.__file__, FAMILY.__file__, FAMILY.resources.__file__,
                   FAMILY.resources.native.__file__, study.terminal.__file__, supervision.study.__file__,
                   supervision.memory.__file__, runtime.identity.__file__, runtime.ops.__file__, BASELINE,
                   ROOT / 'scripts/upstream_factored_rbm_inputs.py',
                   ROOT / 'scripts/upstream_factored_rbm_admission.py',
                   ROOT / 'scripts/upstream_rbm400_latent_cache_reference_v2.py',
                   ROOT / 'scripts/upstream_nonlinear.py',
                   ROOT / 'scripts/verify_upstream_remote_weekend_return.py')
    if sources[str(BASELINE.relative_to(ROOT))] != BASELINE_SHA:
        raise ValueError('Exact original scientific baseline required')
    return dict(phases=list(PHASES), source_sha256=sources, original_baseline_sha256=BASELINE_SHA,
                environment=runtime.ENV, numpy_version=importlib.metadata.version('numpy'),
                worker_memory_limit_bytes=LIMIT, aggregate_memory_limit_bytes=runtime.TOTAL,
                disk_floor_bytes=runtime.FLOOR, output_inventory_bytes=INVENTORY,
                headroom_samples=3, headroom_sample_interval_seconds=10,
                original_local_lanes=[str(path.relative_to(ROOT)) for path in LANES])


def prerequisites():
    tx_queue, tx_report, _ = runtime.paths(study.incoming.TX_JOB)
    rbm = study.incoming.recovery
    bindings = {}
    study.incoming.tx_attestation(bindings, tx_queue, tx_report)
    study.incoming.rbm_attestation(bindings, rbm.QUEUE, rbm.REPORT)
    # Large output files belong to the subsequent admitted scientific worker.
    return {name: digest for name, digest in bindings.items()
            if name.startswith(('experiments/', 'scripts/')) and not name.endswith(('.npy', '.npz', '.f32'))}


def remaining_output():
    used = 0
    for root in (REPORT, study.REPORT, study.ARTIFACTS):
        if root.is_symlink():
            raise ValueError('Owned output roots cannot be symlinked')
        for path in root.rglob('*'):
            if path.is_symlink():
                raise ValueError('Owned output must remain unaliased')
            if path.is_file():
                used += path.stat().st_size
    return runtime.META + max(0, INVENTORY - used)


def require_lanes(fds):
    if len(fds) != len(LANES):
        raise ValueError('Both original inherited lane descriptions required')
    for fd, path in zip(fds, LANES):
        actual, expected = os.fstat(fd), path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError('Exact original inherited lane description required')
        with path.open('a') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError('Original lane was not locked before dispatch')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class CPUControl(supervision.Control):
    def sample(self, extra=0, *, readmission=False):
        self.check()
        reserve = self.reserve(extra)
        workers, group = FAMILY.measured(self.root, self.roles())
        current = supervision.memory.memory()
        free = shutil.disk_usage(ROOT).free
        kwargs = dict(disk_reserve=reserve, limit=LIMIT)
        if readmission:
            allowed = FAMILY.readmission(workers, group, self.root['pid'], current, self.baseline, free, **kwargs)
        else:
            allowed = FAMILY.safe(workers, group, current, self.baseline, free, **kwargs)
        return allowed, dict(family_usage=FAMILY.usage(workers, group), memory=current, free_bytes=free,
                             complete_remaining_output_reservation=reserve)


def headroom(check, phase):
    baseline = runtime.read(BASELINE)
    stable = 0
    while stable < 3:
        check()
        try:
            workers = FAMILY.resources.footprints(os.getpid())
            allowed = runtime.ready(workers, supervision.memory.memory(), baseline,
                                    shutil.disk_usage(ROOT).free, LIMIT, remaining_output())
        except (OSError, ValueError, RuntimeError):
            allowed = False
        stable = stable + 1 if allowed else 0
        status('waiting_original_CPU_headroom', phase=phase, stable_samples=stable)
        if stable < 3:
            time.sleep(10)


def control(phase, gate):
    gate_binding = bind(REPORT / (phase + '-gate.json'))

    def check():
        runtime.check_bindings(gate_binding)
        runtime.check_bindings(gate['authorization_sha256'])
        runtime.check_bindings(gate['predecessor_sha256'])

    return CPUControl(
        gate['worker'], dict, repo=ROOT, baseline_path=BASELINE, owner=gate['owner'], watchdog=gate['watchdog'],
        check_sources=check, remaining_output=remaining_output, emergency_reserve=runtime.META + INVENTORY,
        request_path=REPORT / (phase + '-resource-request.json'))


def science(phase, fds):
    if sys.stdin.buffer.read(1) != b'G':
        raise ValueError('Actual owner authorization required before numerical work')
    require_lanes(fds)
    gate = runtime.read(REPORT / (phase + '-gate.json'))
    captured, owner = gate['worker'], gate['owner']
    actual = runtime.identity.process(os.getpid())
    if (not FAMILY.matches(captured, actual, captured['pid']) or actual['ppid'] != owner['pid']
            or gate['phase'] != phase or gate['watchdog']['ppid'] != owner['pid']
            or any(os.environ.get(name) != value for name, value in runtime.ENV.items())):
        raise ValueError('Exact admitted worker, owner, watchdog and original environment required')
    plan = runtime.read(REPORT / 'plan.json')
    runtime.check_bindings(plan['source_sha256'])
    preceding = list(PHASES)[:list(PHASES).index(phase)]
    expected = {str(path.relative_to(ROOT)) for name in preceding for path in
                (PHASES[name][0], REPORT / (name + '-completion.json'), REPORT / (name + '-gate.json'))}
    if set(gate['predecessor_sha256']) != expected or plan != declaration():
        raise ValueError('Original worker declaration changed')
    guard = supervision.Guard(control(phase, gate))
    guard()
    previous = gate['predecessor_sha256']
    fit_key = str(study.FIT.relative_to(ROOT))
    freeze_key = str(study.FREEZE.relative_to(ROOT))
    if phase == 'known':
        study.fit(guard)
    elif phase == 'freeze':
        study.freeze(previous[fit_key], guard)
    else:
        study.independent(previous[fit_key], previous[freeze_key], guard)
    guard()


def watchdog(fds):
    owner = runtime.read(REPORT / 'owner.json')
    save('watchdog-ready.json', runtime.identity.process(os.getpid()))

    def active():
        path = REPORT / 'worker.json'
        return (runtime.read(path), {}) if path.exists() else None

    supervision.watch(owner, active, lambda: (REPORT / 'owner-release.json').exists(), tuple(fds))


def acquire_lanes(primary, gpu, check):
    while True:
        check()
        try:
            fcntl.flock(primary, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            try:
                fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                fcntl.flock(primary, fcntl.LOCK_UN)
        status('waiting_both_original_lanes')
        time.sleep(10)


def process_args(mode, fds, *args):
    return [sys.executable, '-u', str(PROGRAM), mode, *args, '--lanes', *map(str, fds)]


def run_phase(phase, fds, owner, watch, plan_sources, previous, check):
    headroom(check, phase)
    with (REPORT / (phase + '.log')).open('x') as log:
        child = subprocess.Popen(process_args('--worker', fds, phase), cwd=ROOT,
                                 env={**os.environ, **runtime.ENV}, pass_fds=fds,
                                 start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.PIPE)
        with child.stdin:
            worker = runtime.identity.process(child.pid)
            if worker is None or worker['ppid'] != owner['pid'] or worker['pgid'] != child.pid:
                raise RuntimeError('Dedicated phase worker capture required')
            supervision.status(REPORT / 'worker.json', worker)
            gate = dict(phase=phase, worker=worker, owner=owner, watchdog=watch,
                        authorization_sha256=plan_sources, predecessor_sha256=dict(previous))
            save(phase + '-gate.json', gate)
            cpu = control(phase, gate)
            child.stdin.write(b'G')
        peaks = dict(bytes=0, rss_bytes=0)
        samples = 0
        while child.poll() is None:
            check()
            try:
                allowed, sample = cpu.sample()
            except (OSError, ValueError, RuntimeError):
                allowed, sample = False, None
            if sample is not None:
                for key, used in sample['family_usage'].items():
                    peaks[key] = max(peaks[key], used)
                samples += 1
            actual = runtime.identity.process(child.pid)
            if child.poll() is not None:
                break
            if not allowed or (actual and 'T' in actual['state']):
                if not FAMILY.stop_family(worker, {}):
                    continue
                reserve = cpu.last_reserve
                if cpu.request_path.exists():
                    reserve = max(reserve, runtime.read(cpu.request_path)['complete_remaining_output_reservation'])
                status('same_worker_RAM_preserved_waiting_original_readmission', phase=phase, pid=child.pid)
                resumed = cpu.wait_then_resume(reserve)
                for key, used in resumed['family_usage'].items():
                    peaks[key] = max(peaks[key], used)
                samples += 1
            status(phase, pid=child.pid)
            time.sleep(3)
        if child.returncode != 0:
            raise RuntimeError(f'Owned remote ridge phase {phase} failed with {child.returncode}')
    path, state = PHASES[phase]
    result = runtime.read(path)
    if result['state'] != state or result['qualifying_labels_read'] is not False or FAMILY.live_roles(worker, {}):
        raise ValueError('Successful terminal remote ridge phase and exact scientific proof required')
    save(phase + '-completion.json', dict(worker=worker, proof_sha256=runtime.ops.sha(path),
                                          samples=samples, observed_peaks=peaks, continuous_peak_claimed=False))
    previous.update(bind(path, REPORT / (phase + '-completion.json'), REPORT / (phase + '-gate.json')))
    return result


def start():
    plan = declaration()
    if any(path.exists() for path in (REPORT, study.REPORT, study.ARTIFACTS)):
        raise ValueError('Existing execution or scientific outputs must be retained')
    if shutil.disk_usage(ROOT).free < runtime.FLOOR + runtime.META + INVENTORY:
        raise RuntimeError('Original disk floor plus complete output reserve required')
    runtime.durable_directory(REPORT)
    owner = runtime.identity.process(os.getpid())
    save('plan.json', plan)
    save('owner.json', owner)

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Original remote calibration owner interrupted')

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with ExitStack() as stack:
            primary, gpu = [stack.enter_context(path.open('a')) for path in LANES]
            fds = primary.fileno(), gpu.fileno()
            log = stack.enter_context((REPORT / 'watchdog.log').open('x'))
            watcher = subprocess.Popen(process_args('--watch', fds), cwd=ROOT, pass_fds=fds,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

            def check():
                runtime.check_bindings(plan['source_sha256'])
                if watcher.poll() is not None:
                    raise RuntimeError('Actual remote calibration watchdog must remain live')

            ready = REPORT / 'watchdog-ready.json'
            while not ready.exists():
                check()
                time.sleep(.1)
            watch = runtime.read(ready)
            if not runtime.identity.same_owner(watch, runtime.identity.process(watcher.pid)):
                raise ValueError('Exact original inherited-lane watchdog required')
            while True:
                check()
                try:
                    source = prerequisites()
                    break
                except FileNotFoundError:
                    status('waiting_both_complete_independently_admitted_returns')
                    time.sleep(10)
            save('prerequisites.json', dict(source_sha256=source, qualifying_labels_read=False))
            source.update(bind(REPORT / 'plan.json', REPORT / 'owner.json', REPORT / 'prerequisites.json',
                               REPORT / 'watchdog-ready.json'))
            acquire_lanes(primary, gpu, check)
            previous = {}
            for phase in PHASES:
                result = run_phase(phase, fds, owner, watch, source, previous, check)
            save('completion.json', dict(state=COMPLETE, verification_sha256=runtime.ops.sha(study.PROOF),
                                         completed_phase_sha256=previous, known_rows=result['known_rows'],
                                         qualifying_rows=result['qualifying_rows'], qualifying_labels_read=False))
            save('owner-release.json', dict(state='all_remote_ridge_workers_terminal_after_independent_pair_replay'))
            status(COMPLETE)
    except BaseException as error:
        capture = REPORT / 'worker.json'
        stopped = capture.exists() and runtime.stop(runtime.read(capture))
        save('failure.json', dict(error=repr(error), actual_worker_preserved=stopped, automatic_retry=False))
        if not stopped:
            save('owner-release.json', dict(state='no_live_remote_ridge_worker_at_failure'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--watch', action='store_true')
    modes.add_argument('--worker', choices=PHASES)
    parser.add_argument('--lanes', nargs=2, type=int)
    args = parser.parse_args()
    if args.preflight:
        print(f"Verified declaration with {len(declaration()['source_sha256'])} bound files")
    elif args.start:
        start()
    elif not args.lanes:
        parser.error('Both inherited lane descriptions required')
    elif args.watch:
        watchdog(args.lanes)
    else:
        science(args.worker, args.lanes)
