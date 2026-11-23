"""Owned worker stages for the complete two-trajectory ridge pair.

A separate owner must pass a live scope guard and exact successful
predecessor digests. This module contains no standalone numerical launch.
"""

from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np

import upstream_factored_rbm_terminal as terminal
from upstream_rbm400_latent_cache_reference_v2 import mapped
import upstream_two_remote_trajectories_inputs_v1 as inputs
import upstream_two_remote_trajectories_ridge_v1 as ridge
import upstream_two_remote_trajectories_sources_v1 as incoming
import verify_upstream_two_remote_trajectories_ridge_v1 as replay


ROOT = incoming.ROOT
NAME = 'upstream-two-remote-trajectories-ridge-v1'
REPORT = ROOT / 'experiments' / NAME
ARTIFACTS = ROOT / 'artifacts' / NAME
FIT = REPORT / 'known.json'
FREEZE = REPORT / 'frozen.json'
PROOF = REPORT / 'independent-verification.json'
WEIGHTS = ARTIFACTS / 'weights.npy'
KNOWN = ARTIFACTS / 'known.f32'
QUAL = ARTIFACTS / 'qualifying.f32'
FIT_STATE = 'complete_two_remote_trajectories_known_only_five_fold_fit'
FREEZE_STATE = 'complete_two_remote_trajectories_bag_frozen_without_qualifying_labels'
PROOF_STATE = 'complete_independent_full_remote_ridge_equation_scores_and_both_query_bits'


def verify_before_read(path, expected, guard):
    relative = str(path.relative_to(ROOT))
    records = inputs.verify_files(ROOT, {relative: expected}, guard)
    value = incoming.runtime.read(path)
    if incoming.runtime.ops.sha(path) != expected:
        raise ValueError('Exact predecessor digest required through metadata read')
    return value, records[relative]


def file_record(output, expected, guard):
    if Path(output['path']) != expected:
        raise ValueError('Exact original output path required')
    binding = str(expected.relative_to(ROOT))
    record = inputs.verify_files(ROOT, {binding: output['sha256']}, guard)[binding]
    if record['bytes'] != output['bytes']:
        raise ValueError('Complete bound output required')
    return record


def source_data(guard):
    if not callable(guard):
        raise ValueError('Explicit live owner and resource guard required')
    candidates, bindings, records = incoming.declaration(guard)
    retained, aliases = ridge.canonical_columns(candidates)
    known, known_bindings, known_records = inputs.known_population(guard)
    incoming.runtime.ops.merge_bindings(bindings, known_bindings)
    records.update(known_records)
    code_bindings = {}
    for name in (__file__, inputs.__file__, ridge.__file__, replay.__file__,
                 terminal.__file__, ROOT / 'scripts/upstream_rbm400_latent_cache_reference_v2.py',
                 ROOT / 'scripts/upstream_nonlinear.py'):
        incoming.bind_path(code_bindings, Path(name))
    incoming.runtime.ops.merge_bindings(bindings, code_bindings)
    return candidates, retained, aliases, known, bindings, records


def save_json(path, value, guard):
    return terminal.durable_payload(
        path, lambda stream: stream.write((json.dumps(value, indent=2) + '\n').encode()), ROOT, guard)


def render(query, weights, candidates, retained, records, guard, *, groups=None):
    length = inputs.COUNTS[query]
    result = np.empty(length, dtype='<f4')
    with inputs.query_blocks(query, candidates, retained, records, guard) as reader:
        for lo, rows in ridge.batches(reader, length, weights, guard, known_groups=groups):
            result[lo:lo + len(rows)] = rows
    return result


def save_vector(path, values, guard):
    def copy(stream):
        for lo in range(0, len(values), ridge.BLOCK):
            guard()
            stream.write(values[lo:lo + ridge.BLOCK].tobytes())

    return terminal.durable_payload(path, copy, ROOT, guard)


def fit(guard):
    if REPORT.exists() or ARTIFACTS.exists():
        raise ValueError('Existing complete or partial remote study retained')
    candidates, retained, aliases, known, bindings, records = source_data(guard)
    with inputs.known_arrays(known, records, guard) as local:
        labels, groups = local['labels'], local['groups']
        with inputs.query_blocks('probex', candidates, retained, records, guard) as reader:
            _, _, weights = ridge.fit_known(reader, labels, groups, len(retained), guard)
        result = render('probex', weights, candidates, retained, records, guard, groups=groups)
        scores = ridge.compare_known(result, local['control'], labels, groups, guard)
    coef = terminal.durable_payload(WEIGHTS, lambda stream: np.save(stream, weights, allow_pickle=False), ROOT, guard)
    prediction = save_vector(KNOWN, result, guard)
    value = dict(state=FIT_STATE, source_sha256=bindings, all_columns=[row['id'] for row in candidates],
                 retained=[row['id'] for row in retained], aliases=aliases, penalty=ridge.PENALTY,
                 groups=ridge.GROUPS, folds=ridge.FOLDS, known_scores=scores,
                 outputs=dict(weights=coef, known=prediction), qualifying_labels_read=False)
    return save_json(FIT, value, guard)


def require_fit(expected, candidates, retained, aliases, bindings, guard):
    record, _ = verify_before_read(FIT, expected, guard)
    if (record['state'] != FIT_STATE or record['source_sha256'] != bindings
            or record['all_columns'] != [row['id'] for row in candidates]
            or record['retained'] != [row['id'] for row in retained] or record['aliases'] != aliases
            or record['penalty'] != ridge.PENALTY or record['groups'] != ridge.GROUPS
            or record['folds'] != ridge.FOLDS or record['qualifying_labels_read'] is not False):
        raise ValueError('Exact preceding full known-only fit required')
    return record


def freeze(known_sha256, guard):
    if FREEZE.exists() or QUAL.exists():
        raise ValueError('Existing complete or partial remote freeze retained')
    candidates, retained, aliases, _, bindings, records = source_data(guard)
    known = require_fit(known_sha256, candidates, retained, aliases, bindings, guard)
    weights = file_record(known['outputs']['weights'], WEIGHTS, guard)
    file_record(known['outputs']['known'], KNOWN, guard)
    with mapped(WEIGHTS, weights, '<f8', (ridge.FOLDS, len(retained) + 1), guard) as coef:
        result = render('qual', coef, candidates, retained, records, guard)
    prediction = save_vector(QUAL, result, guard)
    value = dict(state=FREEZE_STATE, known_sha256=known_sha256, source_sha256=bindings,
                 output=prediction, qualifying_rows=inputs.COUNTS['qual'],
                 every_fold_uses_only_known_calibration=True, qualifying_labels_read=False)
    return save_json(FREEZE, value, guard)


def verify_scores(known_vector, control, labels, groups, claimed, guard):
    for name, vector in [('candidate', known_vector), ('control', control)]:
        errors = np.square(np.clip(vector.astype(np.float64), 1.05, 4.95) - labels)
        guard()
        rmse = math.sqrt(math.fsum(errors) / len(errors))
        reported = claimed[name]['rmse']
        if not math.isfinite(rmse) or not math.isfinite(reported) or abs(rmse - reported) > 1e-12:
            raise ValueError('Independent complete known score differs')
        if len(claimed[name]['fold_rmse']) != 5:
            raise ValueError('All five original fold scores required')
        for fold, score in enumerate(claimed[name]['fold_rmse']):
            guard()
            held = groups // 2 == fold
            expected = math.sqrt(math.fsum(errors[held]) / int(held.sum()))
            if not math.isfinite(score) or abs(expected - score) > 1e-12:
                raise ValueError('Independent known fold score differs')


def independent(fit_sha256, freeze_sha256, guard):
    if PROOF.exists():
        raise ValueError('Existing remote independent proof retained')
    candidates, retained, aliases, local, bindings, records = source_data(guard)
    known = require_fit(fit_sha256, candidates, retained, aliases, bindings, guard)
    frozen, _ = verify_before_read(FREEZE, freeze_sha256, guard)
    if (frozen['state'] != FREEZE_STATE or frozen['known_sha256'] != fit_sha256
            or frozen['source_sha256'] != bindings or frozen['qualifying_rows'] != inputs.COUNTS['qual']
            or frozen['qualifying_labels_read'] is not False
            or frozen['every_fold_uses_only_known_calibration'] is not True):
        raise ValueError('Exact preceding complete unseen-query freeze required')
    weights_record = file_record(known['outputs']['weights'], WEIGHTS, guard)
    known_record = file_record(known['outputs']['known'], KNOWN, guard)
    qual_record = file_record(frozen['output'], QUAL, guard)
    with ExitStack() as stack:
        weights = stack.enter_context(mapped(WEIGHTS, weights_record, '<f8', (ridge.FOLDS, len(retained) + 1), guard))
        with inputs.known_arrays(local, records, guard) as population:
            labels, groups = population['labels'], population['groups']
            matrix = replay.compact_matrix('probex', candidates, retained, records, guard)
            equations = replay.check_weights(matrix, labels, groups, weights, guard)
            with inputs.raw_control(KNOWN, known_record, inputs.COUNTS['probex']) as vector:
                known_rows = replay.check_predictions('probex', matrix, vector, weights, guard, groups=groups)
                verify_scores(vector, population['control'], labels, groups, known['known_scores'], guard)
            del matrix
        matrix = replay.compact_matrix('qual', candidates, retained, records, guard)
        with inputs.raw_control(QUAL, qual_record, inputs.COUNTS['qual']) as vector:
            qual_rows = replay.check_predictions('qual', matrix, vector, weights, guard)
    value = dict(state=PROOF_STATE, fit_sha256=fit_sha256, freeze_sha256=freeze_sha256,
                 source_sha256=bindings, all_columns=known['all_columns'], retained=known['retained'],
                 aliases=known['aliases'], equations=equations, known_rows=known_rows,
                 qualifying_rows=qual_rows, known_scores=known['known_scores'],
                 outputs=dict(known=known['outputs']['known'], qualifying=frozen['output']),
                 complete_compact_replay=True, qualifying_labels_read=False)
    return save_json(PROOF, value, guard)
