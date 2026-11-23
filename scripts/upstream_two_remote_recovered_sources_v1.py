"""Consume both full HTTP/1.1 recoveries using the original 51-pair declaration."""

from pathlib import Path

import upstream_remote_weekend_tx300_recovery_v1 as tx
import upstream_remote_weekend_tx300_recovery_owner_v1 as tx_owner
import upstream_two_remote_trajectories_sources_v1 as original


runtime, ROOT, Context = original.runtime, original.ROOT, original.Context
TX_JOB, recovery = tx.JOB, original.recovery
bind_path = original.bind_path


def recovered_tx_attestation(bindings):
    queue, report = tx.QUEUE, tx.REPORT
    completion, release, plan_path = (queue / name for name in ('completion.json', 'owner-release.json', 'plan.json'))
    done, stop, plan = map(runtime.read, (completion, release, plan_path))
    if (done['state'] != tx_owner.COMPLETE or done['job'] != tx.JOB or done['remote_commit'] != tx.REVISION
            or stop['state'] != 'all_recovery_workers_terminal'
            or done['qualifying_labels_read'] is not False or done['qualifying_scores_claimed'] is not False
            or done['automatically_retried'] is not False or done['original_remote_resource_guarantees'] is not False
            or plan != tx_owner.engine_for_tx().declaration()
            or plan['baseline_sha256'] != tx.TERMINAL_RECEIPTS[tx.OLD_QUEUE / 'first-scientific-baseline.json']):
        raise ValueError('Complete separately owned TX300 recovery and original baseline required')
    runtime.ops.merge_bindings(bindings, done['source_sha256'])
    plan_sha = bind_path(bindings, plan_path)
    captures = []
    transport = report / 'transport-verification.json'
    independent = report / 'independent-verification.json'
    phase_results = {'transport': transport, 'independent_admission': independent}
    earlier = {}
    owner_path, ready = queue / 'owner.json', queue / 'watchdog-ready.json'
    owner, watchdog = map(runtime.read, (owner_path, ready))
    for phase, path in phase_results.items():
        evidence_path, gate_path = queue / (phase + '-completion.json'), queue / (phase + '-gate.json')
        evidence, gate = map(runtime.read, (evidence_path, gate_path))
        result = {str(path.relative_to(ROOT)): bind_path(bindings, path)}
        if (done['source_sha256'][str(evidence_path.relative_to(ROOT))] != bind_path(bindings, evidence_path)
                or evidence['source_sha256'] != result or gate['plan_sha256'] != plan_sha
                or gate['phase'] != phase or gate['predecessor_sha256'] != earlier
                or gate['worker'] != evidence['worker'] or gate['owner'] != owner or gate['watchdog'] != watchdog):
            raise ValueError('Exact full TX300 recovery phase and worker authorization required')
        captures.append(evidence['worker'])
        bind_path(bindings, gate_path)
        earlier = result
    original.require_terminal(captures)
    proof = runtime.read(independent)
    if done['all_pairs'] != proof['all_pairs'] or proof['transport_verification_sha256'] != bindings[str(transport.relative_to(ROOT))]:
        raise ValueError('TX300 completion and replay must bind the complete archive proof')
    for path in (completion, release, owner_path, ready):
        bind_path(bindings, path)


def attestations():
    bindings = {}
    recovered_tx_attestation(bindings)
    original.rbm_attestation(bindings, recovery.QUEUE, recovery.REPORT)
    return bindings


def declaration(guard):
    if not callable(guard):
        raise ValueError('Exact owner resource and authorization guard required')
    guard()
    bindings = attestations()
    context = Context()
    runtime.ops.merge_bindings(bindings, context.bindings)
    plan = runtime.read(context.transport.PLAN)
    runtime.ops.merge_bindings(bindings, {original.ROW_MAP: plan['row_map_sha256']})
    candidates = []
    for run in (tx, recovery):
        guard()
        context.require_revision(run.REVISION)
        proof = runtime.read(run.REPORT / 'independent-verification.json')
        candidates.extend(original.pairs(proof, context.transport.job_spec(run.JOB), run.REVISION, run.ARTIFACTS))
        runtime.ops.merge_bindings(bindings, proof['source_sha256'])
    if len({row['id'] for row in candidates}) != sum(original.COUNTS.values()):
        raise ValueError('All 51 distinct original candidate identities required')
    for path in (Path(__file__), Path(original.__file__)):
        bind_path(bindings, path)
    if any('qual_ratings.csv' in path for path in bindings):
        raise ValueError('Recovered qualifying outcome files are excluded')
    return candidates, bindings, original.inputs.verify_files(ROOT, bindings, guard)
