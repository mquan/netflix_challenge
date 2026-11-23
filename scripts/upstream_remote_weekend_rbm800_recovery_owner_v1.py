#!/usr/bin/env python3
"""Own one full RBM800 recovery attempt with the original local limits."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import upstream_full_context_catboost_supervision as supervision
import upstream_remote_weekend_override_return_queue as original_queue
import upstream_remote_weekend_override_runtime as runtime
import upstream_remote_weekend_rbm800_recovery_v1 as recovery
import upstream_research_footprints_native_original_scope as resources


QUEUE, REPORT, ARTIFACTS = recovery.QUEUE, recovery.REPORT, recovery.ARTIFACTS
BASELINE = recovery.OLD_QUEUE / 'first-scientific-baseline.json'
LANE = runtime.ROOT / 'experiments/full-upstream-reproduction/runner.lock'
PROGRAM = Path(__file__).resolve()
LOCAL_PRIORITY = (
    runtime.ROOT / 'experiments/upstream-rbm400-bag-execution-reference-v4',
    runtime.ROOT / 'experiments/upstream-rbm400-own17-execution-reference-v4',
)
LOCAL_SUCCESS = 'all_original_scientific_children_terminal_after_independent_verification'
PHASE_RESULT = {
    'transport': 'transport-verification.json',
    'independent_admission': 'independent-verification.json',
}


def bind(bindings, *paths):
    runtime.ops.merge_bindings(bindings, {
        str(p.relative_to(runtime.ROOT)): runtime.ops.sha(p) for p in paths
    })


def declaration():
    _, spec, _, bindings = recovery.prepare_context()
    runtime.ops.merge_bindings(bindings, original_queue.prerequisite())
    bind(bindings, PROGRAM, Path(supervision.__file__),
         Path(supervision.family.__file__), Path(resources.__file__), Path(resources.native.__file__),
         *(path / 'monitor.json' for path in LOCAL_PRIORITY))
    return dict(job=recovery.JOB, revision=recovery.REVISION,
                phases=list(runtime.PHASES), source_sha256=bindings,
                baseline_sha256=recovery.TERMINAL_RECEIPTS[BASELINE],
                output_reserve_bytes=len(spec['published_columns']) * 40 * 2**20 + 128 * 2**20)


def remaining_output(plan):
    seen = set()
    used = 0
    for folder in (REPORT, ARTIFACTS):
        if folder.is_symlink():
            raise ValueError('Owned regular recovery output required')
        for path in folder.rglob('*'):
            if path.is_symlink():
                raise ValueError('Owned regular recovery output required')
            if path.is_file():
                stat = path.stat()
                inode = stat.st_dev, stat.st_ino
                if inode not in seen:
                    seen.add(inode)
                    used += stat.st_size
    return max(runtime.META, plan['output_reserve_bytes'] - used)


class Limits:
    def __init__(self, plan, owner, watchdog):
        self.plan = plan
        self.owner = owner
        self.watchdog = watchdog
        self.baseline = runtime.read(BASELINE)
        if self.baseline.keys() != {'compressor_bytes', 'swap_used_bytes'}:
            raise ValueError('Original RBM800 scientific baseline required')
        self.check()

    def check(self):
        runtime.check_bindings(self.plan['source_sha256'])
        if (runtime.ops.sha(BASELINE) != self.plan['baseline_sha256']
                or not runtime.identity.same_owner(self.owner, runtime.identity.process(self.owner['pid']))
                or not runtime.identity.same_owner(self.watchdog, runtime.identity.process(self.watchdog['pid']))):
            raise RuntimeError('Original baseline and exact live recovery owner and watchdog required')

    def sample(self, pid=None, *, admission=False, extra=0):
        free = shutil.disk_usage(runtime.ROOT).free
        reserve = max(extra, remaining_output(self.plan))
        workers = resources.footprints(pid or os.getpid())
        memory = runtime.memory.memory()
        if pid is None:
            allowed = runtime.ready(workers, memory, self.baseline, free, runtime.LIMIT, reserve)
        elif admission:
            allowed = runtime.continuation_ready(workers, pid, memory, self.baseline, free, reserve)
        else:
            own = workers.get(str(pid))
            allowed = bool(own and max(own['bytes'], own['rss_bytes']) <= runtime.LIMIT
                           and runtime.safe(workers, memory, self.baseline, free, disk_reserve=reserve))
        return allowed, dict(memory=memory, free_bytes=free, disk_reserve_bytes=reserve)


def observe(limits, pid=None, *, admission=False, extra=0):
    try:
        return limits.sample(pid, admission=admission, extra=extra)
    except Exception as exc:
        return False, dict(measurement_error=repr(exc))


def status(state, **values):
    runtime.write(QUEUE / 'status.json', dict(state=state, observed=runtime.stamp(), **values))


def wait_headroom(limits, phase, child=None):
    good = 0
    while good < 3:
        limits.check()
        if child is not None and not runtime.same_child(child, runtime.identity.process(child['pid'])):
            raise RuntimeError('Same paused recovery worker must remain live')
        allowed, observed = observe(limits, None if child is None else child['pid'], admission=True)
        good = good + 1 if allowed else 0
        state = 'waiting_original_local_headroom' if child is None else 'waiting_same_worker_original_readmission'
        status(state, phase=phase, stable_samples=good, **observed)
        if good < 3:
            time.sleep(10)


def local_priority_owner():
    """Give the existing bag and own17 chain first use of the original lane."""
    for path in LOCAL_PRIORITY:
        owner = runtime.read(path / 'monitor.json')
        release = path / 'owner-release.json'
        if release.exists() and runtime.read(release)['state'] == LOCAL_SUCCESS:
            continue
        if runtime.identity.same_owner(owner, runtime.identity.process(owner['pid'])):
            return owner
        # If a stage ended without success, its dependents may wait
        # indefinitely. The lane lock still protects any preserved worker.
        break
    return None


def await_local_priority(limits):
    while True:
        limits.check()
        owner = local_priority_owner()
        if owner is None:
            return
        status('waiting_preexisting_local_bag_and_own17_priority', ahead_pid=owner['pid'])
        time.sleep(10)


def watch(lane_fd):
    owner = runtime.read(QUEUE / 'owner.json')
    runtime.write(QUEUE / 'watchdog-ready.json', runtime.identity.process(os.getpid()), exclusive=True)

    def root():
        path = QUEUE / 'worker.json'
        return (runtime.read(path), {}) if path.exists() else None

    supervision.watch(owner, root, lambda: (QUEUE / 'owner-release.json').exists(), (lane_fd,))


def worker(phase, lane_fd, gate_fd):
    with os.fdopen(gate_fd, 'rb') as gate:
        if gate.read(1) != b'G':
            raise RuntimeError('Recovery worker did not receive launch authorization')
    os.set_inheritable(lane_fd, True)
    runtime.validate_lane(lane_fd)
    plan = runtime.read(QUEUE / 'plan.json')
    if plan != declaration() or any(os.environ.get(k) != v for k, v in runtime.ENV.items()):
        raise ValueError('Exact recovery declaration and environment required')
    capture = runtime.read(QUEUE / 'worker.json')
    gate = runtime.read(QUEUE / (phase + '-gate.json'))
    pid = os.getpid()
    if (os.getppid() != gate['owner']['pid'] or pid != capture['pid'] or not runtime.same_child(capture, runtime.identity.process(pid))
            or gate['worker'] != capture or gate['phase'] != phase
            or gate['plan_sha256'] != runtime.ops.sha(QUEUE / 'plan.json')):
        raise ValueError('Exact admitted worker gate required')
    limits = Limits(plan, gate['owner'], gate['watchdog'])
    last_sample = 0.

    def check(extra_disk_bytes=0):
        nonlocal last_sample
        while True:
            if (time.monotonic() - last_sample < 3
                    and shutil.disk_usage(runtime.ROOT).free >= runtime.FLOOR +
                    max(extra_disk_bytes, remaining_output(plan))):
                return
            limits.check()
            allowed, observed = observe(limits, pid, extra=extra_disk_bytes)
            if allowed:
                last_sample = time.monotonic()
                return
            runtime.best_effort(QUEUE / (phase + '-resource-request.json'),
                                dict(worker=capture, observed=runtime.stamp(), **observed))
            last_sample = 0.
            if not runtime.stop(capture):
                raise RuntimeError('Same recovery worker could not be preserved')

    check()
    context, spec, _, _ = recovery.prepare_context()
    if phase == 'transport':
        context.transport.transport(spec, recovery.REVISION, REPORT, ARTIFACTS, check)
    else:
        transport = REPORT / PHASE_RESULT['transport']
        runtime.check_bindings(gate['predecessor_sha256'])
        if gate['predecessor_sha256'] != {str(transport.relative_to(runtime.ROOT)): runtime.ops.sha(transport)}:
            raise ValueError('Exact full preceding archive proof required')
        context.verifier.verify(spec, REPORT, ARTIFACTS, check)
    limits.check()
    check()


def run_phase(phase, lane_fd, limits, predecessor):
    wait_headroom(limits, phase)
    read_fd, write_fd = os.pipe()
    child = None
    captured = None
    try:
        with (QUEUE / (phase + '.log')).open('x') as log:
            child = subprocess.Popen(
                [sys.executable, '-u', str(PROGRAM), '--worker', phase,
                 '--lane-fd', str(lane_fd), '--gate-fd', str(read_fd)],
                cwd=runtime.ROOT, env={**os.environ, **runtime.ENV},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(read_fd, lane_fd),
            )
        captured = runtime.identity.process(child.pid)
        if not captured or captured['pgid'] != captured['pid']:
            raise RuntimeError('Dedicated inherited-lane recovery worker required')
        runtime.write(QUEUE / 'worker.json', captured)
        runtime.write(QUEUE / (phase + '-gate.json'),
                      dict(worker=captured, phase=phase, owner=limits.owner, watchdog=limits.watchdog,
                           predecessor_sha256=predecessor, plan_sha256=runtime.ops.sha(QUEUE / 'plan.json')),
                      exclusive=True)
        os.write(write_fd, b'G')
        while child.poll() is None:
            limits.check()
            actual = runtime.identity.process(child.pid)
            if actual is None:
                time.sleep(.1)
                continue
            if not runtime.same_child(captured, actual):
                raise RuntimeError('Recovery worker identity changed')
            allowed, _ = observe(limits, child.pid)
            if not allowed or 'T' in actual['state']:
                if child.poll() is not None:
                    break
                if not runtime.stop(captured):
                    if child.poll() is not None:
                        break
                    raise RuntimeError('Same recovery worker could not be preserved')
                wait_headroom(limits, phase, captured)
                if not runtime.same_child(captured, runtime.identity.process(child.pid)):
                    raise RuntimeError('Same recovery worker required before continuation')
                os.killpg(child.pid, signal.SIGCONT)
            status(phase, pid=child.pid)
            time.sleep(3)
        if child.returncode:
            raise RuntimeError(f'RBM800 recovery {phase} failed with exit {child.returncode}')
        return captured
    except BaseException:
        if captured is not None:
            runtime.stop(captured)
        raise
    finally:
        os.close(read_fd)
        os.close(write_fd)


def start():
    plan = declaration()
    if any(p.exists() for p in (QUEUE, ARTIFACTS)):
        raise ValueError('Recovery evidence already exists')
    runtime.durable_directory(QUEUE)
    runtime.write(QUEUE / 'plan.json', plan, exclusive=True)
    owner = runtime.identity.process(os.getpid())
    runtime.write(QUEUE / 'owner.json', owner, exclusive=True)
    watch_process = None
    try:
        with LANE.open('a') as lane:
            with (QUEUE / 'watchdog.log').open('x') as log:
                watch_process = subprocess.Popen(
                    [sys.executable, '-u', str(PROGRAM), '--watch', '--lane-fd', str(lane.fileno())],
                    cwd=runtime.ROOT, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lane.fileno(),))
            ready = QUEUE / 'watchdog-ready.json'
            while not ready.exists():
                if watch_process.poll() is not None:
                    raise RuntimeError('Recovery watchdog exited before registration')
                time.sleep(.1)
            watchdog = runtime.read(ready)
            if watchdog['pid'] != watch_process.pid:
                raise RuntimeError('Exact watchdog registration required')
            limits = Limits(plan, owner, watchdog)
            await_local_priority(limits)
            while True:
                limits.check()
                try:
                    fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    status('waiting_original_primary_lane')
                    time.sleep(10)
            predecessor = {}
            for phase in runtime.PHASES:
                capture = run_phase(phase, lane.fileno(), limits, predecessor)
                proof = REPORT / PHASE_RESULT[phase]
                predecessor = {}
                bind(predecessor, proof)
                runtime.write(QUEUE / (phase + '-completion.json'),
                              dict(worker=capture, source_sha256=predecessor, observed=runtime.stamp()), exclusive=True)
            completed = runtime.read(proof)
            _, spec, _, _ = recovery.prepare_context()
            if (completed['state'] != 'complete_independent_weekend_full_source_queries_projection_disjointness_and_all_compact_bits'
                    or completed['job'] != recovery.JOB or completed['remote_commit'] != recovery.REVISION
                    or completed['all_pairs'] != spec['published_columns']
                    or completed['full_native_training_and_factor_payloads_stream_verified'] is not True
                    or completed['qualifying_labels_read'] is not False
                    or completed['numerical_public_features_read'] is not False or completed['score_claimed'] is not False):
                raise ValueError('Complete independently verified original RBM800 return required')
            limits.check()
            bindings = dict(plan['source_sha256'])
            runtime.ops.merge_bindings(bindings, completed['source_sha256'])
            runtime.ops.merge_bindings(bindings, predecessor)
            bind(bindings, QUEUE / 'plan.json', *(QUEUE / (p + '-completion.json') for p in runtime.PHASES))
            runtime.write(QUEUE / 'completion.json', dict(
                state='complete_recovery_full_original_RBM800_archive_and_independent_admission',
                job=recovery.JOB, remote_commit=recovery.REVISION, source_sha256=bindings,
                all_pairs=completed['all_pairs'], qualifying_labels_read=False,
                original_remote_resource_guarantees=False, qualifying_scores_claimed=False,
                automatically_retried=False, observed=runtime.stamp()), exclusive=True)
            status('complete')
            runtime.write(QUEUE / 'owner-release.json', dict(state='all_recovery_workers_terminal'), exclusive=True)
    except BaseException as exc:
        runtime.best_effort(QUEUE / 'failure.json', dict(error=repr(exc), no_automatic_retry=True,
                                                         observed=runtime.stamp()))
        # The watchdog retains the inherited lane for any surviving worker.
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--start', action='store_true')
    mode.add_argument('--watch', action='store_true')
    mode.add_argument('--worker', choices=runtime.PHASES)
    parser.add_argument('--lane-fd', type=int)
    parser.add_argument('--gate-fd', type=int)
    args = parser.parse_args()
    if args.preflight:
        plan = declaration()
        print(f"Recovery declaration verified with {len(plan['source_sha256'])} bound inputs")
    elif args.start:
        start()
    elif args.watch and args.lane_fd is not None:
        watch(args.lane_fd)
    elif args.worker and args.lane_fd is not None and args.gate_fd is not None:
        worker(args.worker, args.lane_fd, args.gate_fd)
    else:
        parser.error('Missing inherited lane or gate descriptor')
