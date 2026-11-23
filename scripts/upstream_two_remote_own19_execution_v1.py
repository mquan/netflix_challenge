#!/usr/bin/env python3
"""Supervise the five owned own19 phases under the original local policy."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import upstream_two_remote_own19_study_v1 as study


provider = study.sources
upstream = provider.remote_owner
runtime, supervision, family = upstream.runtime, upstream.supervision, upstream.FAMILY
ROOT = study.ROOT
REPORT = ROOT / 'experiments/upstream-two-remote-own19-execution-v1'
PROGRAM = Path(__file__).resolve()
PHASES = tuple(study.PHASES)
LANES = upstream.LANES
BASELINE, BASELINE_SHA = upstream.BASELINE, upstream.BASELINE_SHA
LIMIT, INVENTORY = upstream.LIMIT, upstream.INVENTORY
COMPLETE = 'complete_owned_own19_known_only_fit_and_independent_recovered_group_audit'


def status(state, **values):
    supervision.status(REPORT / 'status.json', dict(state=state, observed=runtime.stamp(), **values))


def save(name, value):
    runtime.write(REPORT / name, value, exclusive=True)


def declaration():
    original_policy = upstream.declaration()
    sources = dict(original_policy['source_sha256'])
    runtime.ops.merge_bindings(sources, upstream.bind(
        PROGRAM, study.__file__, study.math.__file__, study.replay.__file__, provider.__file__,
        provider.previous.__file__, provider.previous_owner.__file__, provider.previous_replay.__file__,
        ROOT / 'scripts/verify_upstream_tree_own18_arithmetic_v1.py',
        ROOT / 'scripts/verify_upstream_own15_complete_trajectory_calibration.py'))
    return dict(source_sha256=sources, original_baseline_sha256=BASELINE_SHA, phases=list(PHASES),
                primary=study.PRIMARY, candidates=list(study.CANDIDATES), simplex_supports=study.math.SUPPORTS,
                ridge_equations=study.math.FAMILIES + 1, qualifying_labels_after_preaudit=True,
                target=study.TARGET, environment=runtime.ENV, output_reserve=INVENTORY,
                cpu_memory_limit=LIMIT, local_resource_policy=original_policy)


def prerequisites():
    old = provider.previous_owner.REPORT
    remote = upstream.REPORT
    own_path, release = old / 'completion.json', old / 'owner-release.json'
    skip = old / 'not-needed.json'
    terminal = runtime.read(release)
    if skip.exists():
        if (runtime.read(skip)['state'] != 'own17_primary_passed_both_strict_targets'
                or terminal['state'] != 'no_scientific_worker_started'):
            raise ValueError('Original skip decision and terminal release required')
        return False, upstream.bind(skip, release)
    previous = runtime.read(own_path)
    if (previous['state'] != provider.previous_owner.COMPLETE
            or terminal['state'] != 'all_original_own18_workers_terminal_after_canonical_audit'
            or previous['qualifying_labels_used_for_fitting_or_selection'] is not False):
        raise ValueError('Full original own18 execution and terminal release required')
    if previous['both_groups_below_target'] is True:
        return False, upstream.bind(own_path, release)
    completion, stop = remote / 'completion.json', remote / 'owner-release.json'
    done, released = runtime.read(completion), runtime.read(stop)
    if (done['state'] != upstream.COMPLETE or done['qualifying_labels_read'] is not False
            or released['state'] != 'all_remote_ridge_workers_terminal_after_independent_pair_replay'):
        raise ValueError('Full owned remote pair and terminal release required')
    return True, upstream.bind(own_path, release, completion, stop)


def remaining_output():
    used = 0
    for root in (study.ART, study.REPORT, REPORT):
        if root.is_symlink():
            raise ValueError('Exact owned regular output roots required')
        for path in root.rglob('*'):
            if path.is_symlink():
                raise ValueError('Owned original output must remain unaliased')
            if path.is_file():
                used += path.stat().st_size
    return runtime.META + max(0, INVENTORY - used)


def read_phase(phase, expected, guard):
    result = study.require(phase, expected, guard)
    if result['primary'] != study.PRIMARY:
        raise ValueError('Predeclared own19 primary required')
    if phase == 'canonical':
        groups = result['groups']
        counts = provider.previous_owner.GROUP_COUNTS
        if (set(groups) != set(counts) or any(groups[k]['rows'] != v for k, v in counts.items())
                or result['simplex_supports_examined'] != study.math.SUPPORTS
                or result['ridge_equations'] != study.math.FAMILIES + 1
                or result['all_six_vectors_independently_verified'] is not True
                or result['full_inherited_source_closure_rehashed'] is not True
                or result['qualifying_labels_used_for_fitting_or_selection'] is not False
                or result['official_or_untouched_test'] is not False
                or not all(0 < row['rmse'] < float('inf') for row in groups.values())
                or result['both_groups_below_target'] is not all(row['rmse'] < study.TARGET for row in groups.values())):
            raise ValueError('Complete canonical audit of both full groups required')
    return result


def guard_control(phase, gate):
    frozen_gate = upstream.bind(REPORT / (phase + '-gate.json'))

    def check():
        for evidence in (frozen_gate, gate['authorization_sha256'], gate['predecessor_sha256']):
            runtime.check_bindings(evidence)

    return upstream.CPUControl(gate['worker'], dict, repo=ROOT, baseline_path=BASELINE, owner=gate['owner'],
                               watchdog=gate['watchdog'], check_sources=check, remaining_output=remaining_output,
                               emergency_reserve=runtime.META + INVENTORY,
                               request_path=REPORT / (phase + '-resource-request.json'))


def worker(phase, fds):
    if sys.stdin.buffer.read(1) != b'G':
        raise ValueError('Exact live owner dispatch required before scientific work')
    upstream.require_lanes(fds)
    gate = runtime.read(REPORT / (phase + '-gate.json'))
    actual = runtime.identity.process(os.getpid())
    if (not family.matches(gate['worker'], actual, os.getpid()) or actual['ppid'] != gate['owner']['pid']
            or gate['watchdog']['ppid'] != gate['owner']['pid'] or gate['phase'] != phase
            or any(os.environ.get(k) != v for k, v in runtime.ENV.items())
            or runtime.read(REPORT / 'plan.json') != declaration()):
        raise ValueError('Original live own19 worker, watchdog, owner and configuration required')
    earlier = PHASES[:PHASES.index(phase)]
    phase_shas = gate['phase_sha256']
    if list(phase_shas) != list(earlier) or any(
            gate['predecessor_sha256'].get(str(study.proof_path(name).relative_to(ROOT))) != phase_shas[name]
            for name in earlier):
        raise ValueError('Every full original predecessor must be authorized in order')
    guard = supervision.Guard(guard_control(phase, gate))
    guard()
    if phase == 'known':
        study.fit(guard)
    elif phase == 'freeze':
        study.freeze(phase_shas['known'], guard)
    else:
        {'preaudit': study.preaudit, 'audit': study.audit, 'canonical': study.canonical}[phase](phase_shas, guard)
    guard()


def active_worker():
    pointer = REPORT / 'worker.json'
    return (runtime.read(pointer), {}) if pointer.exists() else None


def watch(fds):
    owner = runtime.read(REPORT / 'owner.json')
    if os.getppid() != owner['pid']:
        raise ValueError('Original owner must start this watchdog')
    save('watchdog-ready.json', runtime.identity.process(os.getpid()))
    supervision.watch(owner, active_worker, lambda: (REPORT / 'owner-release.json').exists(), tuple(fds))


def admission(phase, check):
    baseline = runtime.read(BASELINE)
    stable = 0
    while stable < 3:
        check()
        try:
            allowed = runtime.ready(family.resources.footprints(os.getpid()), supervision.memory.memory(), baseline,
                                    shutil.disk_usage(ROOT).free, LIMIT, remaining_output())
        except (OSError, RuntimeError, ValueError):
            allowed = False
        stable = stable + 1 if allowed else 0
        status('waiting_original_CPU_headroom', phase=phase, stable_samples=stable)
        if stable < 3:
            time.sleep(10)


def command(mode, fds, *args):
    return [sys.executable, '-u', str(PROGRAM), mode, *args, '--lanes', *map(str, fds)]


def execute(phase, owner, watchdog, fds, authorization, completed, phase_shas, check):
    admission(phase, check)
    with (REPORT / (phase + '.log')).open('x') as log:
        child = subprocess.Popen(command('--worker', fds, phase), pass_fds=fds, cwd=ROOT, start_new_session=True,
                                 env={**os.environ, **runtime.ENV}, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        with child.stdin:
            capture = runtime.identity.process(child.pid)
            if not capture or capture['ppid'] != owner['pid'] or capture['pgid'] != child.pid:
                raise RuntimeError('Exact dedicated scientific worker required before dispatch')
            supervision.status(REPORT / 'worker.json', capture)
            gate = dict(phase=phase, worker=capture, owner=owner, watchdog=watchdog,
                        authorization_sha256=authorization, predecessor_sha256=completed, phase_sha256=phase_shas)
            save(phase + '-gate.json', gate)
            cpu = guard_control(phase, gate)
            child.stdin.write(b'G')
        peaks, samples = dict(bytes=0, rss_bytes=0), 0

        def observe(sample):
            nonlocal samples
            for key, used in sample['family_usage'].items():
                peaks[key] = max(peaks[key], used)
            samples += 1

        while child.poll() is None:
            check()
            try:
                allowed, sample = cpu.sample()
                observe(sample)
            except (OSError, RuntimeError, ValueError):
                allowed = False
            actual = runtime.identity.process(child.pid)
            if child.poll() is not None:
                break
            if not allowed or (actual and 'T' in actual['state']):
                if not family.stop_family(capture, {}):
                    continue
                reserve = cpu.last_reserve
                if cpu.request_path.exists():
                    reserve = max(reserve, runtime.read(cpu.request_path)['complete_remaining_output_reservation'])
                status('same_worker_RAM_preserved_waiting_original_readmission', phase=phase, pid=child.pid)
                observe(cpu.wait_then_resume(reserve))
            status(phase, pid=child.pid)
            time.sleep(3)
        if child.returncode or family.live_roles(capture, {}):
            raise RuntimeError(f'Owned own19 phase {phase} failed or has a surviving worker')
    path = study.proof_path(phase)
    digest = runtime.ops.sha(path)
    result = read_phase(phase, digest, check)
    save(phase + '-completion.json', dict(worker=capture, proof_sha256=digest, resource_samples=samples,
                                          observed_peaks=peaks, continuous_peak_claimed=False))
    phase_shas[phase] = digest
    completed.update(upstream.bind(path, REPORT / (phase + '-gate.json'), REPORT / (phase + '-completion.json')))
    return result


def start():
    plan = declaration()
    if any(path.exists() for path in (REPORT, study.REPORT, study.ART)):
        raise ValueError('Existing full or partial own19 namespace retained')
    if shutil.disk_usage(ROOT).free < runtime.FLOOR + runtime.META + INVENTORY:
        raise RuntimeError('Original disk floor and complete own19 output reservation required')
    runtime.durable_directory(REPORT)
    owner = runtime.identity.process(os.getpid())
    save('plan.json', plan)
    save('owner.json', owner)

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Own19 owner interrupted')

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with ExitStack() as stack:
            primary, gpu = [stack.enter_context(path.open('a')) for path in LANES]
            fds = primary.fileno(), gpu.fileno()
            log = stack.enter_context((REPORT / 'watchdog.log').open('x'))
            watch_proc = subprocess.Popen(command('--watch', fds), cwd=ROOT, pass_fds=fds,
                                          start_new_session=True, stdout=log, stderr=subprocess.STDOUT)

            def check():
                runtime.check_bindings(plan['source_sha256'])
                if watch_proc.poll() is not None:
                    raise RuntimeError('Actual live own19 watchdog required')

            ready = REPORT / 'watchdog-ready.json'
            while not ready.exists():
                check()
                time.sleep(.1)
            watcher = runtime.read(ready)
            if not runtime.identity.same_owner(watcher, runtime.identity.process(watch_proc.pid)):
                raise RuntimeError('Exact own19 watchdog identity required')
            while True:
                check()
                try:
                    run, bindings = prerequisites()
                    break
                except FileNotFoundError:
                    status('waiting_owned_own18_and_complete_remote_pair')
                    time.sleep(10)
            save('prerequisites.json', dict(start=run, source_sha256=bindings))
            if not run:
                save('owner-release.json', dict(state='preceding_primary_already_met_both_strict_targets'))
                status('complete_without_scientific_dispatch')
                return
            bindings.update(upstream.bind(REPORT / 'plan.json', REPORT / 'owner.json', ready, REPORT / 'prerequisites.json'))
            while True:
                check()
                try:
                    fcntl.flock(primary, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    try:
                        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        fcntl.flock(primary, fcntl.LOCK_UN)
                status('waiting_both_original_lanes')
                time.sleep(10)
            completed, phase_shas = {}, {}
            for phase in PHASES:
                result = execute(phase, owner, watcher, fds, bindings, completed, phase_shas, check)
            save('completion.json', dict(state=COMPLETE, primary=study.PRIMARY, verification_sha256=phase_shas['canonical'],
                                         completed_phase_sha256=completed, groups=result['groups'],
                                         qualifying_labels_used_for_fitting_or_selection=False,
                                         both_groups_below_target=result['both_groups_below_target']))
            save('owner-release.json', dict(state='all_own19_workers_terminal_after_canonical_audit'))
            status(COMPLETE)
    except BaseException as error:
        active = active_worker()
        stopped = bool(active and family.stop_family(*active))
        save('failure.json', dict(error=repr(error), actual_worker_preserved=stopped, automatic_retry=False))
        if not stopped:
            save('owner-release.json', dict(state='no_live_own19_worker_at_failure'))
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
        print(f"Own19 plan verified with {len(declaration()['source_sha256'])} bound inputs")
    elif args.start:
        start()
    elif not args.lanes:
        parser.error('Both original inherited lanes required')
    elif args.watch:
        watch(args.lanes)
    else:
        worker(args.worker, args.lanes)
