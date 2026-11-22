"""Own the full 18-family CPU calibration and fixed recovered audits."""
import argparse
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import upstream_full_context_catboost_bag_execution_v1 as pair
import upstream_full_context_catboost_supervision as supervision
import upstream_rbm400_own17_execution_reference_v4 as previous

ROOT = pair.ROOT
REPORT = ROOT / 'experiments/upstream-tree-own18-execution-v1'
RESULTS = ROOT / 'experiments/upstream-tree-own18-execution-results-v1'
SCIENCE = ROOT / 'experiments/upstream-tree-own18-calibration-v1'
ART = ROOT / 'artifacts/upstream-tree-own18-calibration-v1'
DECL = ROOT / 'OWN_TREE_OWN18_CALIBRATION_PLAN_V1.md'
WORKER = ROOT / 'scripts/upstream_tree_own18_worker_v1.py'
PROVIDER_REVIEW = ROOT / 'experiments/upstream-tree-own18-sources-protocol-v1/verification.json'
PROTOCOL = ROOT / 'experiments/upstream-tree-own18-owned-protocol-v1/verification.json'
BASELINE = ROOT / 'experiments/upstream-factored-rbm-execution-deterministic-metal/first-scientific-baseline.json'
BASELINE_SHA = pair.study.BASELINE_SHA
PHASES = ('known', 'freeze', 'preaudit', 'audit', 'canonical')
ENV = dict(previous.ENV)
LIMIT = 3 * 2**30
INVENTORY = 256 * 2**20
family = supervision.family
identity = family.identity
sha = pair.study.sha
read = previous.read
status = supervision.status
stamp = supervision.stamp
GROUP_COUNTS = {'source0': 1408789, 'source1': 1408342}
CANDIDATES = ('full-tree-own18-simplex', 'full-tree-own18-ridge10', 'selected-full-context-tree-control')
SCIENCE_PROOFS = {
    'known': ('known-completion.json', 'complete_original18_selected_full_context_tree_known_only_coefficients'),
    'freeze': ('frozen.json', 'complete_all_three_selected_full_context_tree_own18_candidates_frozen_before_recovered_audit'),
    'preaudit': ('independent-preaudit-verification.json',
                 'complete_independent_selected_full_context_tree_own18_all262143_supports_ridge19_and_six_vectors_before_audit'),
    'audit': ('independent-recovered-audit.json', 'complete_all_three_fixed_selected_full_context_tree_own18_recovered_audits'),
    'canonical': ('independent-canonical-verification.json',
                  'complete_independent_selected_full_context_tree_own18_full_source_models_coefficients_and_frozen_group_scores'),
}
COMPLETE = 'complete_owned_own18_full_known_only_calibration_and_independent_canonical_audit'
REVIEWED = 'reviewed_full_owned_own18_pending_production_tree_pair'


def metadata_guard(extra_disk_bytes=0):
    if shutil.disk_usage(ROOT).free < family.FLOOR + max(family.RESERVE, extra_disk_bytes):
        raise RuntimeError('Original metadata disk floor and reserve unavailable')


def save(path, value, guard=metadata_guard):
    payload = (json.dumps(value, indent=2) + '\n').encode()
    return previous.durable_payload(path, lambda stream: stream.write(payload), ROOT, guard)


def policy():
    return dict(phase_caps={p: LIMIT for p in PHASES}, aggregate_physical_and_rss=family.TOTAL_LIMIT,
                compressor_running=5 * 2**30, compressor_admission=4.5 * 2**30,
                swap_growth=128 * 2**20, baseline_sha256=BASELINE_SHA, floor=family.FLOOR,
                inventory=INVENTORY, reserve=family.RESERVE, stable_samples=3, sample_interval_seconds=10,
                original_lanes=True, same_process_continuation=True)


def specification():
    return dict(state='declared_full_owned_tree_own18_v1', phases=list(PHASES), environment=ENV,
                policy=policy(), families=18, simplex_supports=262143, ridge_equations=19, ridge_lambda=10.,
                known_rows=1128164, qualifying_rows=2817131, candidates=list(CANDIDATES),
                primary=CANDIDATES[0], qualifying_labels_used_for_fitting_or_selection=False,
                libraries={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'torch')},
                python=sys.version)


def verify_hashes(bindings):
    for name, digest in bindings.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Frozen own18 binding changed: ' + name)


def check_sources(plan):
    if any(plan[key] != expected for key, expected in specification().items()):
        raise ValueError('Original full own18 scientific and resource declaration required')
    bindings = dict(read(PROTOCOL)['source_sha256'])
    bindings[str(PROTOCOL.relative_to(ROOT))] = sha(PROTOCOL)
    if plan['source_sha256'] != bindings:
        raise ValueError('Exact reviewed own18 source inventory required')
    verify_hashes(bindings)


def source_files():
    required = {Path(__file__).resolve(), WORKER, DECL, PROVIDER_REVIEW, BASELINE}
    for name in ('upstream_tree_own18_sources_v1', 'upstream_tree_own18_calibration_v1',
                 'verify_upstream_tree_own18_arithmetic_v1', 'verify_upstream_tree_own18_calibration_v1',
                 'test_upstream_tree_own18_sources_v1', 'test_upstream_tree_own18_calibration_v1',
                 'test_upstream_tree_own18_execution_v1'):
        required.add(ROOT / 'scripts' / (name + '.py'))
    provider_review = read(PROVIDER_REVIEW)
    verify_hashes(provider_review['source_sha256'])
    required.update(ROOT / name for name in provider_review['source_sha256'])
    for owner in (previous, pair):
        path = owner.REPORT / 'plan.json'
        plan = owner.read(path)
        owner.check_sources(plan)
        required.add(path)
        required.update(ROOT / name for name in plan['source_sha256'])
    if sha(BASELINE) != BASELINE_SHA:
        raise ValueError('Original scientific baseline bytes required')
    return required


def frozen_plan():
    proof = read(PROTOCOL)
    if (proof['state'] != REVIEWED or proof['test_exit_code'] != 0 or proof['test_count'] < 16
            or proof['production_source_admission_run'] is not False
            or proof['production_models_fitted'] != 0 or proof['qualifying_labels_read'] is not False
            or proof['review'] != 'manual_source_and_full_regression_complete'):
        raise ValueError('Complete reviewed own18 CPU fixture protocol required')
    required = source_files()
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in sorted(required)}
    if proof['source_sha256'] != bindings:
        raise ValueError('Reviewed own18 source inventory changed')
    bindings[str(PROTOCOL.relative_to(ROOT))] = sha(PROTOCOL)
    return dict(specification(), created=stamp(), source_sha256=bindings)


def prerequisites():
    release_path = pair.REPORT / 'owner-release.json'
    release = read(release_path)
    skip = pair.REPORT / 'not-needed.json'
    skipped = skip.exists()
    if skipped:
        prior = pair.prerequisites()
        if (read(skip)['state'] != 'own17_primary_already_meets_original_target_no_tree_pair_started'
                or release['state'] != 'no_scientific_root_started' or prior['start_followup'] is not False):
            raise ValueError('Original strict own17 primary skip and tree pair release required')
        bindings = dict(prior['source_sha256'])
        paths = (skip, release_path)
    else:
        if release['state'] != 'all_original_scientific_roles_terminal_after_complete_selected_pair_replay':
            raise ValueError('Original tree pair released without completing its scientific phases')
        done_path = pair.REPORT / 'completion.json'
        admitted_path = pair.SOURCE_REPORT / 'pair-admission.json'
        done, admitted = read(done_path), read(admitted_path)
        if (done['state'] != pair.COMPLETE or done['production_pair_admitted'] is not True
                or done['verification_sha256'] != sha(admitted_path) or admitted['state'] != pair.ADMITTED
                or done['qualifying_labels_read'] is not False or admitted['qualifying_labels_read'] is not False):
            raise ValueError('Complete admitted full tree pair and terminal release required')
        expected = {str((pair.RESULTS / (p + '.json')).relative_to(ROOT)) for p in pair.PHASES}
        expected.update(str((pair.REPORT / (p + '-resource-peaks.json')).relative_to(ROOT)) for p in pair.PHASES)
        bindings = dict(done['completed_phase_and_observed_resource_proof_sha256'])
        if set(bindings) != expected:
            raise ValueError('Every owned tree pair phase and resource receipt required')
        verify_hashes(bindings)
        paths = [done_path, admitted_path, release_path]
        for phase in pair.PHASES:
            path = pair.REPORT / (phase + '-ownership.json')
            captured = read(path)
            if family.live_roles(captured, pair.roles(phase, captured)):
                return None  # Existing source work takes precedence.
            paths.append(path)
    pair.selected.merge(bindings, {str(path.relative_to(ROOT)): sha(path) for path in paths})
    return dict(start_calibration=not skipped, source_sha256=bindings,
                qualifying_outcomes_read=False, observed=stamp())


def output_remaining():
    used = 0
    counted = set()
    for directory in (RESULTS, SCIENCE, ART):
        if directory.is_symlink():
            raise ValueError('Only regular owned calibration roots required')
        for path in directory.rglob('*'):
            if path.is_symlink():
                raise ValueError('Aliased calibration output')
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError('Only regular owned calibration outputs required')
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key not in counted:
                used += stat.st_size
                counted.add(key)
    return family.RESERVE + max(0, INVENTORY - used)


def command(phase):
    if phase not in PHASES:
        raise ValueError('Declared own18 phase required')
    return [sys.executable, '-u', str(WORKER), '--phase', phase]


def verify_environment():
    if any(os.environ.get(name) != value for name, value in ENV.items()):
        raise ValueError('Exact original thread and runtime environment required')


def phase_check(phase, captured):
    check_sources(read(REPORT / 'plan.json'))
    verify_environment()
    gate = read(REPORT / (phase + '-gate.json'))
    owner = read(REPORT / 'monitor.json')
    prereq = read(REPORT / 'prerequisites.json')
    expected = dict(pid=captured['pid'], phase=phase, command=command(phase),
                    execution_plan_sha256=sha(REPORT / 'plan.json'), owner_sha256=sha(REPORT / 'monitor.json'),
                    baseline_sha256=BASELINE_SHA, prerequisites_sha256=sha(REPORT / 'prerequisites.json'))
    if (any(gate[key] != value for key, value in expected.items())
            or sha(REPORT / 'first-scientific-baseline.json') != BASELINE_SHA
            or captured['ppid'] != owner['pid'] or gate['watchdog']['ppid'] != owner['pid']
            or prereq['start_calibration'] is not True or prereq['qualifying_outcomes_read'] is not False
            or not identity.same_owner(owner, identity.process(owner['pid']))
            or not identity.same_owner(gate['watchdog'], identity.process(gate['watchdog']['pid']))):
        raise ValueError('Exact live original owner, watchdog, baseline and dispatch required')
    expected_previous = {str(path.relative_to(ROOT)) for prev in PHASES[:PHASES.index(phase)]
                         for path in phase_evidence_paths(prev)}
    if set(gate['predecessor_sha256']) != expected_previous:
        raise ValueError('All earlier phase, resource and scientific proof bindings required')
    verify_hashes(prereq['source_sha256'])
    verify_hashes(gate['predecessor_sha256'])
    return gate, owner


def authorize(phase):
    captured = read(REPORT / (phase + '-ownership.json'))
    actual = identity.process(os.getpid())
    if (not family.matches(captured, actual, captured['pid']) or actual['ppid'] != captured['ppid']
            or actual['command'] != ' '.join(command(phase))):
        raise ValueError('Actual original dedicated phase worker required')
    phase_check(phase, captured)
    return captured


class CPUControl(supervision.Control):
    """Use the existing same-frame protocol with the original CPU cap."""

    def sample(self, extra=0, *, readmission=False):
        self.check()
        reserve = self.reserve(extra)
        workers, group = family.measured(self.root, self.roles())
        current = supervision.memory.memory()
        free = shutil.disk_usage(self.repo).free
        limit = dict(disk_reserve=reserve, limit=LIMIT)
        if readmission:
            allowed = family.readmission(workers, group, self.root['pid'], current, self.baseline, free, **limit)
        else:
            allowed = family.safe(workers, group, current, self.baseline, free, **limit)
        return allowed, dict(workers=workers, family_usage=family.usage(workers, group),
                             memory=current, free_bytes=free, complete_remaining_output_reservation=reserve)


def control(phase, captured, role):
    gate, owner = phase_check(phase, captured)
    return CPUControl(
        captured, dict, repo=ROOT, baseline_path=REPORT / 'first-scientific-baseline.json',
        owner=owner, watchdog=gate['watchdog'], check_sources=lambda: phase_check(phase, captured),
        remaining_output=output_remaining, emergency_reserve=INVENTORY + family.RESERVE,
        request_path=REPORT / (phase + '-' + role + '-resource-request.json'),
    )


def bootstrap(phase):
    if sys.stdin.buffer.read(1) != b'G':
        raise RuntimeError('Original owner dispatch never authorized')
    captured = read(REPORT / (phase + '-ownership.json'))
    actual = identity.process(os.getpid())
    if not family.matches(captured, actual, os.getpid()) or actual['ppid'] != captured['ppid']:
        raise ValueError('Original captured bootstrap worker required')
    phase_check(phase, captured)
    os.execv(sys.executable, command(phase))


def active_family():
    path = REPORT / 'child-ownership.json'
    return (read(path), {}) if path.exists() else None


def watchdog(owner_pid, fds):
    owner = read(REPORT / 'monitor.json')
    if owner['pid'] != owner_pid:
        raise ValueError('Actual original parent owner required')
    if os.getppid() == owner_pid:
        status(REPORT / 'watchdog-ready.json', identity.process(os.getpid()))
    supervision.watch(owner, active_family, lambda: (REPORT / 'owner-release.json').exists(), fds,
                      record=lambda record: status(REPORT / 'watchdog-status.json', record))


def phase_evidence_paths(phase):
    return (RESULTS / (phase + '.json'), SCIENCE / SCIENCE_PROOFS[phase][0],
            REPORT / (phase + '-resource-peaks.json'))


def phase_receipt(phase):
    name, _ = SCIENCE_PROOFS[phase]
    return dict(state='complete_owned_own18_' + phase, execution_plan_sha256=sha(REPORT / 'plan.json'),
                scientific_proof_sha256=sha(SCIENCE / name), qualifying_labels_read=phase in ('audit', 'canonical'))


def validate_result(phase, receipt):
    if receipt != phase_receipt(phase):
        raise ValueError('Exact completed owned own18 phase receipt required')
    name, expected = SCIENCE_PROOFS[phase]
    result = read(SCIENCE / name)
    if result['state'] != expected:
        raise ValueError('Complete original scientific phase proof required')
    if phase in ('known', 'freeze', 'preaudit') and result['qualifying_labels_read'] is not False:
        raise ValueError('Recovery labels may only be opened after independent preaudit')
    if phase == 'preaudit' and (result['simplex_supports_examined'] != 262143 or result['ridge_equations'] != 19
                                or result['all_six_vectors_bitwise'] is not True):
        raise ValueError('Full independent coefficients and six frozen vectors required')
    if phase == 'audit' and result['qualifying_labels_read'] is not True:
        raise ValueError('Complete fixed recovered audit required')
    if phase in ('audit', 'canonical'):
        if (result['qualifying_labels_used_for_fitting_or_selection'] is not False
                or result['official_or_untouched_test'] is not False or result['primary'] != CANDIDATES[0]
                or [row['candidate'] for row in result['results']] != list(CANDIDATES)):
            raise ValueError('All three fixed adaptive audits with original primary required')
        for row in result['results']:
            groups = row['groups']
            if set(groups) != set(GROUP_COUNTS) or any(
                groups[key]['rows'] != count or not math.isfinite(groups[key]['rmse']) or groups[key]['rmse'] <= 0
                for key, count in GROUP_COUNTS.items()
            ):
                raise ValueError('Both complete original recovered groups required')
            if row['both_groups_below_target'] is not all(g['rmse'] < .85725 for g in groups.values()):
                raise ValueError('Strict both-group goal result must match canonical scores')
    if phase == 'canonical':
        primary = result['results'][0]
        if (result['all_six_vectors_independently_verified'] is not True
                or result['full_inherited_source_closure_rehashed'] is not True
                or result['simplex_supports_examined'] != 262143 or result['ridge_equations'] != 19
                or result['groups'] != primary['groups'] or result['prediction_sha256'] != primary['prediction_sha256']
                or result['both_groups_below_target'] is not primary['both_groups_below_target']):
            raise ValueError('Complete separate source and primary canonical verification required')
        verify_hashes(result['bindings'])
    return result


def await_prerequisites(check):
    while True:
        check()
        try:
            pre = prerequisites()
        except FileNotFoundError:
            pre = None
        if pre is not None:
            return pre
        status(REPORT / 'status.json', dict(state='waiting_complete_owned_tree_pair_and_release', observed=stamp()))
        time.sleep(10)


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
        status(REPORT / 'status.json', dict(state='waiting_both_original_lanes', observed=stamp()))
        time.sleep(10)


def await_headroom(phase, check):
    baseline = read(REPORT / 'first-scientific-baseline.json')
    good = 0
    while good < 3:
        check()
        try:
            allowed = previous.ready(family.resources.footprints(os.getpid()), supervision.memory.memory(),
                                     baseline, shutil.disk_usage(ROOT).free, LIMIT, output_remaining())
        except Exception:
            allowed = False
        good = good + 1 if allowed else 0
        status(REPORT / 'status.json', dict(state='waiting_original_CPU_headroom', phase=phase,
                                            stable_samples=good, observed=stamp()))
        if good < 3:
            time.sleep(10)


def report_phase_status(value):
    try:
        status(REPORT / 'status.json', value)
    except OSError:
        pass  # A missed observation must not interrupt a live worker.


def run_phase(phase, completed, watch, check):
    await_headroom(phase, check)
    with (REPORT / (phase + '.log')).open('x') as log:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--bootstrap', phase],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
                                 start_new_session=True)
        with child.stdin:
            captured = identity.process(child.pid)
            if not captured or captured['ppid'] != os.getpid() or captured['pgid'] != child.pid:
                raise RuntimeError('Actual original phase bootstrap could not be captured')
            captured['worker_command'] = ' '.join(command(phase))
            status(REPORT / 'child-ownership.json', captured)
            save(REPORT / (phase + '-ownership.json'), captured)
            save(REPORT / (phase + '-gate.json'), dict(
                pid=child.pid, phase=phase, command=command(phase), watchdog=identity.process(watch.pid),
                execution_plan_sha256=sha(REPORT / 'plan.json'), owner_sha256=sha(REPORT / 'monitor.json'),
                baseline_sha256=BASELINE_SHA, prerequisites_sha256=sha(REPORT / 'prerequisites.json'),
                predecessor_sha256=completed))
            c = control(phase, captured, 'owner')
            child.stdin.write(b'G')
        peaks = {}
        while child.poll() is None:
            check()
            try:
                allowed, sample = c.sample()
                pair.observe_peaks(peaks, sample)
            except Exception:
                allowed = False
            actual = identity.process(child.pid)
            if child.poll() is not None:
                break
            if not allowed or (actual and 'T' in actual['state']):
                if not family.stop_family(captured, {}):
                    continue
                request_path = REPORT / (phase + '-worker-resource-request.json')
                reserve = c.last_reserve
                if request_path.exists():
                    reserve = max(reserve, read(request_path)['complete_remaining_output_reservation'])
                report_phase_status(dict(state='same_worker_RAM_preserved_waiting_original_readmission',
                                         phase=phase, pid=child.pid, observed=stamp()))
                resumed = c.wait_then_resume(reserve)
                pair.observe_peaks(peaks, resumed)
            report_phase_status(dict(state=phase, pid=child.pid, observed=stamp()))
            time.sleep(3)
        if child.returncode != 0:
            raise RuntimeError('Own18 scientific phase failed without retry: ' + phase)
    if family.live_roles(captured, {}):
        raise RuntimeError('Own18 worker still live after terminal phase')
    receipt, science_path, peak_path = phase_evidence_paths(phase)
    result = validate_result(phase, read(receipt))
    save(peak_path, dict(state='complete_observed_own18_CPU_resource_samples', phase=phase,
                         observed_peaks=peaks, continuous_peak_claimed=False, original_baseline_sha256=BASELINE_SHA))
    paths = (receipt, science_path, peak_path)
    completed.update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    return result


def main():
    verify_environment()
    plan = frozen_plan()
    check_sources(plan)
    if any(path.exists() for path in (REPORT, RESULTS, SCIENCE, ART)):
        raise ValueError('Existing own18 namespace preserved without retry')
    previous.durable_directory(REPORT, ROOT, metadata_guard)
    save(REPORT / 'plan.json', plan)
    save(REPORT / 'monitor.json', identity.process(os.getpid()))
    previous.recovery.copy_baseline(REPORT / 'first-scientific-baseline.json')
    primary_path = ROOT / 'experiments/full-upstream-reproduction/runner.lock'
    gpu_path = ROOT / 'experiments/upstream-source-extension/run.lock'

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Original own18 owner interrupted')

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    with primary_path.open('a') as primary, gpu_path.open('a') as gpu, (REPORT / 'watchdog.log').open('x') as log:
        fds = (primary.fileno(), gpu.fileno())
        watch = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--watch', str(os.getpid()),
                                  '--keep-fds', *map(str, fds)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, pass_fds=fds)

        def check():
            check_sources(plan)
            if sha(REPORT / 'first-scientific-baseline.json') != BASELINE_SHA or watch.poll() is not None:
                raise RuntimeError('Original baseline and live watchdog required')

        try:
            pre = await_prerequisites(check)
            save(REPORT / 'prerequisites.json', pre)
            if not pre['start_calibration']:
                save(REPORT / 'not-needed.json', dict(state='own17_primary_passed_both_strict_targets'))
                save(REPORT / 'owner-release.json', dict(state='no_scientific_worker_started'))
                return
            ready_path = REPORT / 'watchdog-ready.json'
            while not ready_path.exists():
                check()
                time.sleep(.1)
            if not identity.same_owner(read(ready_path), identity.process(watch.pid)):
                raise RuntimeError('Actual original watchdog readiness required')
            acquire_lanes(primary, gpu, check)
            previous.durable_directory(RESULTS, ROOT, metadata_guard)
            completed = {}
            for phase in PHASES:
                result = run_phase(phase, completed, watch, check)
            save(REPORT / 'completion.json', dict(
                state=COMPLETE, verification_sha256=sha(SCIENCE / SCIENCE_PROOFS['canonical'][0]),
                primary=CANDIDATES[0], both_groups_below_target=result['both_groups_below_target'],
                completed_phase_and_resource_proof_sha256=completed,
                qualifying_labels_used_for_fitting_or_selection=False, observed=stamp()))
            save(REPORT / 'owner-release.json', dict(state='all_original_own18_workers_terminal_after_canonical_audit'))
            status(REPORT / 'status.json', dict(state=COMPLETE, observed=stamp()))
        except BaseException as error:
            active = active_family()
            preserved = bool(active and family.stop_family(*active))
            status(REPORT / 'failure.json', dict(error=repr(error), actual_worker_preserved=preserved,
                                                 automatic_retry=False, observed=stamp()))
            if not preserved:
                save(REPORT / 'owner-release.json', dict(state='no_live_own18_worker_at_failure'))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--watch', type=int)
    modes.add_argument('--bootstrap', choices=PHASES)
    parser.add_argument('--keep-fds', type=int, nargs='*', default=[])
    args = parser.parse_args()
    if args.start:
        main()
    elif args.watch is not None:
        watchdog(args.watch, args.keep_fds)
    else:
        bootstrap(args.bootstrap)
