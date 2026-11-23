"""Providers for the full own18 blend plus the independently replayed remote pair."""

from pathlib import Path

import upstream_tree_own18_calibration_v1 as previous
import upstream_tree_own18_execution_v1 as previous_owner
import upstream_two_remote_trajectories_execution_v1 as remote_owner
import upstream_two_remote_trajectories_study_v1 as remote
import verify_upstream_tree_own18_calibration_v1 as previous_replay


ROOT = previous.ROOT
COUNTS = dict(previous.COUNTS)
BASE_IDS = previous.BASE_IDS + [previous.FAMILY_ID]
FAMILY_ID = 'own-tx300-rbm800-full-trajectory-ridge-fold-bag'
CANDIDATES = ('remote-ridge-own19-simplex', 'remote-ridge-own19-ridge10', 'remote-trajectory-ridge-control')
runtime = remote_owner.runtime


def binding(bindings, path, expected=None):
    value = runtime.ops.sha(path)
    if expected is not None and expected != value:
        raise ValueError('Original owner or verification digest changed')
    runtime.ops.merge_bindings(bindings, {str(path.relative_to(ROOT)): value})
    return value


def require_terminal(capture):
    if runtime.same_child(capture, runtime.identity.process(capture['pid'])):
        raise ValueError('Every captured scientific worker must be terminal')


def seed_previous(guard):
    """Retain every admitted own18 model and all prior owner proofs."""
    queue = previous_owner.REPORT
    completion = queue / 'completion.json'
    release = queue / 'owner-release.json'
    done, stop = [runtime.read(path) for path in (completion, release)]
    if (done['state'] != previous_owner.COMPLETE
            or stop['state'] != 'all_original_own18_workers_terminal_after_canonical_audit'
            or done['primary'] != previous.CANDIDATES[0]
            or done['qualifying_labels_used_for_fitting_or_selection'] is not False):
        raise ValueError('Full completed and released original own18 study required')
    _, calibration, _, _, _ = previous_replay.require_preaudit(guard)
    rows = calibration['families']
    if [row['id'] for row in rows] != BASE_IDS or len(rows) != 18:
        raise ValueError('All admitted original eighteen families in order required')
    bindings = dict(calibration['source_sha256'])
    phases = [path for phase in previous_owner.PHASES for path in previous_owner.phase_evidence_paths(phase)]
    completed = done['completed_phase_and_resource_proof_sha256']
    if set(completed) != {str(path.relative_to(ROOT)) for path in phases}:
        raise ValueError('Every completed original own18 phase and resource proof required')
    for path in phases:
        guard()
        binding(bindings, path, completed[str(path.relative_to(ROOT))])
    for phase in previous_owner.PHASES:
        path = queue / (phase + '-ownership.json')
        require_terminal(runtime.read(path))
        binding(bindings, path)
    binding(bindings, previous.REPORT / 'independent-canonical-verification.json', done['verification_sha256'])
    for path in (completion, release, previous.REPORT / 'plan.json', previous.REPORT / 'calibration.json'):
        binding(bindings, path)
    return rows, bindings


def paired_output(proof, expected_ids):
    if (proof['state'] != remote.PROOF_STATE or proof['qualifying_labels_read'] is not False
            or proof['complete_compact_replay'] is not True or proof['all_columns'] != expected_ids
            or proof['known_rows'] != COUNTS['known'] or proof['qualifying_rows'] != COUNTS['qualifying']
            or set(proof['outputs']) != set(COUNTS)):
        raise ValueError('Complete replay of all original remote candidates and both query populations required')
    retained = proof['retained']
    aliases = proof['aliases']
    omitted = [row['id'] for row in aliases]
    if (not retained or len(retained) + len(omitted) != len(expected_ids)
            or len(set(retained + omitted)) != len(expected_ids)
            or set(retained + omitted) != set(expected_ids)
            or retained != [name for name in expected_ids if name not in omitted]
            or any(row['alias_of'] not in retained for row in aliases)
            or proof['equations']['equations'] != 5 * (len(retained) + 1)):
        raise ValueError('All original pair aliases and every independent fold ridge equation required')
    outputs = {}
    for query, path in [('known', remote.KNOWN), ('qualifying', remote.QUAL)]:
        row = proof['outputs'][query]
        if Path(row['path']) != path or row['bytes'] != 4 * COUNTS[query]:
            raise ValueError('Exact complete original remote raw predicted pair required')
        outputs[query] = dict(row, format='raw')
    return outputs


def load_remote(guard):
    queue = remote_owner.REPORT
    completion, release = queue / 'completion.json', queue / 'owner-release.json'
    done, stop = [runtime.read(path) for path in (completion, release)]
    if (done['state'] != remote_owner.COMPLETE
            or stop['state'] != 'all_remote_ridge_workers_terminal_after_independent_pair_replay'
            or done['qualifying_labels_read'] is not False):
        raise ValueError('Complete remote owner and terminal independent replay required')
    remote_ids = []
    context = remote.incoming.Context()
    for job in (remote.incoming.TX_JOB, remote.incoming.recovery.JOB):
        remote_ids.extend('weekend:' + name for name in context.transport.job_spec(job)['published_columns'])
    bindings = {}
    expected = done['completed_phase_sha256']
    paths = [path for phase, (proof_path, _) in remote_owner.PHASES.items() for path in
             (proof_path, queue / (phase + '-completion.json'), queue / (phase + '-gate.json'))]
    if set(expected) != {str(path.relative_to(ROOT)) for path in paths}:
        raise ValueError('Every gated owned remote phase receipt required')
    for path in paths:
        guard()
        binding(bindings, path, expected[str(path.relative_to(ROOT))])
    for phase, (proof_path, state) in remote_owner.PHASES.items():
        receipt = runtime.read(queue / (phase + '-completion.json'))
        gate = runtime.read(queue / (phase + '-gate.json'))
        if (receipt['proof_sha256'] != bindings[str(proof_path.relative_to(ROOT))]
                or receipt['worker'] != gate['worker'] or gate['phase'] != phase
                or runtime.read(proof_path)['state'] != state):
            raise ValueError('Owned remote scientific phase and authorization must match')
        require_terminal(receipt['worker'])
    binding(bindings, remote.PROOF, done['verification_sha256'])
    proof = runtime.read(remote.PROOF)
    if (done['known_rows'] != COUNTS['known'] or done['qualifying_rows'] != COUNTS['qualifying']
            or proof['fit_sha256'] != bindings[str(remote.FIT.relative_to(ROOT))]
            or proof['freeze_sha256'] != bindings[str(remote.FREEZE.relative_to(ROOT))]):
        raise ValueError('Exact independently verified remote scientific predecessors required')
    outputs = paired_output(proof, remote_ids)
    for path in (completion, release, queue / 'plan.json', queue / 'owner.json', queue / 'prerequisites.json'):
        binding(bindings, path)
    runtime.ops.merge_bindings(bindings, proof['source_sha256'])
    for row in outputs.values():
        runtime.ops.merge_bindings(bindings, {str(Path(row['path']).relative_to(ROOT)): row['sha256']})
    return bindings, outputs


def declaration(guard):
    if not callable(guard):
        raise ValueError('Owned resource and authorization guard required')
    guard()
    rows, bindings = seed_previous(guard)
    more, control = load_remote(guard)
    runtime.ops.merge_bindings(bindings, more)
    binding(bindings, Path(__file__))
    previous.verify_bindings(bindings, guard)
    row = dict(id=FAMILY_ID, family='own-full-remote-trajectory-ridge', format='raw',
               known_prediction=str(Path(control['known']['path']).relative_to(ROOT)),
               qualifying_prediction=str(Path(control['qualifying']['path']).relative_to(ROOT)))
    return rows + [row], bindings, control
