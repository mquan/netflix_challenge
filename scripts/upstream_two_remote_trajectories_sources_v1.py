"""Providers for a separate known-only study of both full remote trajectories."""

from pathlib import Path

import upstream_factored_rbm_inputs as inputs
import upstream_remote_weekend_override_runtime as runtime
import upstream_remote_weekend_rbm800_recovery_v1 as recovery
from upstream_remote_weekend_override_context import Context


ROOT = runtime.ROOT
TX_JOB = 's3-tx300r'
TX_REVISION = 'eb16e3ce04c169a87e8b115cf9fa85403ccb9218'
COUNTS = {TX_JOB: 25, recovery.JOB: 26}
ROW_MAP = 'artifacts/upstream-split3-pilot/probex-row-map.npy'
ROWS = dict(native_holdout=1760494, known=1128164, qualifying=2817131,
            training_scanned=98720013)
PROOF_STATE = 'complete_independent_weekend_full_source_queries_projection_disjointness_and_all_compact_bits'


def bind_path(bindings, path):
    digest = runtime.ops.sha(path)
    runtime.ops.merge_bindings(bindings, {str(path.relative_to(ROOT)): digest})
    return digest


def require_terminal(captures):
    for capture in captures:
        if runtime.same_child(capture, runtime.identity.process(capture['pid'])):
            raise ValueError('All admitted scientific workers must be terminal')


def tx_attestation(bindings, queue, report):
    proof = report / 'independent-verification.json'
    completion_path = queue / 'completion.json'
    release_path = queue / 'owner-release.json'
    pin_path = queue / 'pinned-remote.json'
    done, release, pin = (runtime.read(p) for p in (completion_path, release_path, pin_path))
    if (done['state'] != 'complete_full_weekend_return_transport_and_independent_admission'
            or done['job'] != TX_JOB or done['remote_commit'] != TX_REVISION
            or done['qualifying_labels_read'] is not False
            or done['qualifying_labels_used_for_fitting_or_selection'] is not False
            or done['coordinator_local_guards_unchanged'] is not True
            or release['state'] != 'all_owned_workers_terminal_after_full_independent_variant_proof'
            or pin['job'] != TX_JOB or pin['commit'] != TX_REVISION
            or done['verification_sha256'] != bind_path(bindings, proof)):
        raise ValueError('Complete pinned TX300 return and original terminal owner release required')
    captures = []
    for phase in runtime.PHASES:
        path = queue / (phase + '-completion.json')
        evidence = runtime.read(path)
        result = report / ('variant-transport-context.json' if phase == 'transport' else proof.name)
        if (evidence['result_sha256'] != bind_path(bindings, result)
                or evidence['baseline_sha256'] != bind_path(bindings, queue / 'first-scientific-baseline.json')):
            raise ValueError('Both verified original TX300 phase completions required')
        captures.append(evidence['worker'])
        bind_path(bindings, path)
        bind_path(bindings, queue / (phase + '-gate.json'))
    require_terminal(captures)
    for path in (completion_path, release_path, pin_path):
        bind_path(bindings, path)


def rbm_attestation(bindings, queue, report):
    proof = report / 'independent-verification.json'
    completion_path = queue / 'completion.json'
    release_path = queue / 'owner-release.json'
    done, release = (runtime.read(p) for p in (completion_path, release_path))
    if (done['state'] != 'complete_recovery_full_original_RBM800_archive_and_independent_admission'
            or done['job'] != recovery.JOB or done['remote_commit'] != recovery.REVISION
            or done['qualifying_labels_read'] is not False or done['qualifying_scores_claimed'] is not False
            or done['automatically_retried'] is not False
            or release['state'] != 'all_recovery_workers_terminal'):
        raise ValueError('Complete separate pinned RBM800 recovery and terminal owner release required')
    runtime.ops.merge_bindings(bindings, done['source_sha256'])
    expected = {
        'transport': report / 'transport-verification.json',
        'independent_admission': proof,
    }
    captures = []
    transport_path = str(expected['transport'].relative_to(ROOT))
    spec_path = queue / 'plan.json'
    plan_sha = bind_path(bindings, spec_path)
    for phase, result in expected.items():
        path = queue / (phase + '-completion.json')
        evidence = runtime.read(path)
        if (evidence['source_sha256'] != {str(result.relative_to(ROOT)): bind_path(bindings, result)}
                or done['source_sha256'][str(path.relative_to(ROOT))] != bind_path(bindings, path)):
            raise ValueError('Both verified RBM800 recovery phase completions required')
        gate_path = queue / (phase + '-gate.json')
        gate = runtime.read(gate_path)
        predecessor = {} if phase == 'transport' else {transport_path: bindings[transport_path]}
        if (gate['worker'] != evidence['worker'] or gate['phase'] != phase
                or gate['plan_sha256'] != plan_sha or gate['predecessor_sha256'] != predecessor):
            raise ValueError('Matching RBM800 recovery worker authorization required')
        captures.append(evidence['worker'])
        bind_path(bindings, gate_path)
    require_terminal(captures)
    if done['all_pairs'] != runtime.read(proof)['all_pairs']:
        raise ValueError('RBM800 completion must bind the entire ordered proof')
    bind_path(bindings, completion_path)
    bind_path(bindings, release_path)


def pairs(proof, spec, revision, artifact_root):
    columns = spec['published_columns']
    if (proof['state'] != PROOF_STATE or proof['job'] != spec['name'] or proof['remote_commit'] != revision
            or proof['all_pairs'] != columns or len(set(columns)) != len(columns)
            or len(columns) != COUNTS[spec['name']]
            or proof['rows'] != ROWS or proof['qualifying_labels_read'] is not False
            or proof['numerical_public_features_read'] is not False or proof['score_claimed'] is not False
            or proof['full_native_training_and_factor_payloads_stream_verified'] is not True
            or set(proof['clipped_pair_sha256']) != set(columns)):
        raise ValueError('Complete original native arrays, projection and all ordered pairs required')
    rows = []
    for column in columns:
        paths = {
            query: str((artifact_root / 'native/preds_3' / (column + '.' + suffix + '.npy')).relative_to(ROOT))
            for query, suffix in (('probex', 'probe_3'), ('qual', 'qual'))
        }
        compact = str((artifact_root / (column + '.npz')).relative_to(ROOT))
        digests = proof['clipped_pair_sha256'][column]
        if (set(digests) != set(paths) or any(not inputs.digest_ok(value) for value in digests.values())
                or any(path not in proof['source_sha256'] for path in (*paths.values(), compact))):
            raise ValueError('Both immutable full query files and clipped hashes required for every pair')
        rows.append(dict(id='weekend:' + column, paired_files=paths, compact_pair=compact, known_row_map=ROW_MAP,
                         clipped_pair_sha256=digests))
    return rows


def declaration(guard):
    """Validate both complete admissions before providing any candidate path."""
    if not callable(guard):
        raise ValueError('Explicit resource and ownership guard required')
    guard()
    context = Context()
    bindings = dict(context.bindings)
    plan = runtime.read(context.transport.PLAN)
    runtime.ops.merge_bindings(bindings, {ROW_MAP: plan['row_map_sha256']})
    tx_queue, tx_report, tx_art = runtime.paths(TX_JOB)
    runs = ((TX_JOB, TX_REVISION, tx_queue, tx_report, tx_art, tx_attestation),
            (recovery.JOB, recovery.REVISION, recovery.QUEUE, recovery.REPORT, recovery.ARTIFACTS, rbm_attestation))
    candidates = []
    for job, revision, queue, report, artifacts, attest in runs:
        guard()
        attest(bindings, queue, report)
        context.require_revision(revision)
        proof = runtime.read(report / 'independent-verification.json')
        spec = context.transport.job_spec(job)
        candidates.extend(pairs(proof, spec, revision, artifacts))
        runtime.ops.merge_bindings(bindings, proof['source_sha256'])
    if len({row['id'] for row in candidates}) != sum(COUNTS.values()):
        raise ValueError('All 51 distinct candidate identities required')
    bind_path(bindings, Path(__file__))
    if any('qual_ratings.csv' in path for path in bindings):
        raise ValueError('Recovered qualifying outcome files are excluded')
    return candidates, bindings, inputs.verify_files(ROOT, bindings, guard)
