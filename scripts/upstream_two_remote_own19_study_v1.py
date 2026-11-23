"""Known-only calibration, prediction freeze, and full own19 qualifying audit."""

from contextlib import contextmanager, ExitStack
from pathlib import Path

import numpy as np

import upstream_two_remote_own19_math_v1 as math
import upstream_two_remote_own19_sources_v1 as sources
import upstream_two_remote_trajectories_study_v1 as io
import verify_upstream_two_remote_own19_math_v1 as replay


ROOT = sources.ROOT
REPORT = ROOT / 'experiments/upstream-two-remote-own19-calibration-v1'
ART = ROOT / 'artifacts/upstream-two-remote-own19-calibration-v1'
COUNTS = sources.COUNTS
CANDIDATES = sources.CANDIDATES
PRIMARY = CANDIDATES[0]
TARGET = .85725
KNOWN_LABELS = sources.previous.KNOWN / 'labels.npy'
KNOWN_NAMES = ('known-simplex', 'known-ridge10', 'known-control')
PHASES = {
    'known': ('known.json', 'complete_owned_own19_known_only_fit'),
    'freeze': ('frozen.json', 'complete_own19_six_vectors_frozen_before_recovered_audit'),
    'preaudit': ('independent-preaudit.json', 'complete_independent_own19_524287_supports_20_equations_and_six_vectors'),
    'audit': ('recovered-audit.json', 'complete_fixed_own19_two_group_recovered_audit'),
    'canonical': ('independent-canonical-verification.json', 'complete_independent_own19_full_source_frozen_predictions_and_group_scores'),
}


def proof_path(phase):
    return REPORT / PHASES[phase][0]


def write(phase, value, guard):
    return io.save_json(proof_path(phase), dict(state=PHASES[phase][1], **value), guard)


def require(phase, expected, guard):
    value, _ = io.verify_before_read(proof_path(phase), expected, guard)
    if value['state'] != PHASES[phase][1] or value['qualifying_labels_read'] is not (phase in ('audit', 'canonical')):
        raise ValueError('Exact preceding owned scientific phase required')
    return value


def source_data(guard):
    rows, bindings, control = sources.declaration(guard)
    if [row['id'] for row in rows] != sources.BASE_IDS + [sources.FAMILY_ID]:
        raise ValueError('Every original nineteen family in exact order required')
    for path in (__file__, math.__file__, replay.__file__, sources.__file__, io.__file__,
                 sources.previous.__file__, sources.previous_replay.__file__):
        sources.binding(bindings, Path(path))
    if str(KNOWN_LABELS.relative_to(ROOT)) not in bindings:
        raise ValueError('Original independently admitted known outcome payload required')
    return rows, bindings, control, sources.previous.verify_bindings(bindings, guard)


@contextmanager
def columns(rows, query, records, guard):
    with ExitStack() as stack:
        vectors = []
        for row in rows:
            guard()
            vectors.append(stack.enter_context(
                sources.previous.vector(row[query + '_prediction'], COUNTS[query], records, row.get('format', 'raw'))))
        yield vectors


def known_labels(records):
    return sources.previous.admission.mapped(KNOWN_LABELS, records[str(KNOWN_LABELS.relative_to(ROOT))])


def produce(names, predictions, fit, guard):
    simplex = sources.previous.combine(predictions, fit['simplex_weights'], guard)
    ridge = sources.previous.combine(predictions, fit['ridge_weights'], guard, fit['ridge_intercept'])
    values = simplex, ridge, predictions[-1]
    return {name: io.save_vector(ART / (name + '.f32'), vector, guard) for name, vector in zip(names, values)}


def fit(guard):
    if REPORT.exists() or ART.exists():
        raise ValueError('Existing complete or partial own19 outputs must be retained')
    rows, bindings, control, records = source_data(guard)
    with columns(rows, 'known', records, guard) as vectors, known_labels(records) as labels:
        coefficients = math.fit(vectors, labels, guard)
        outputs = produce(KNOWN_NAMES, vectors, coefficients, guard)
    return write('known', dict(primary=PRIMARY, families=rows, control=control, coefficients=coefficients,
                               source_sha256=bindings, outputs=outputs, qualifying_labels_read=False), guard)


def read_fit(sha, rows, bindings, control, guard):
    value = require('known', sha, guard)
    if (value['primary'] != PRIMARY or value['families'] != rows or value['source_sha256'] != bindings
            or value['control'] != control or set(value['outputs']) != set(KNOWN_NAMES)
            or value['coefficients']['qualifying_labels_read'] is not False):
        raise ValueError('Exact full own19 provider closure and known fit required')
    return value


def freeze(fit_sha, guard):
    if proof_path('freeze').exists():
        raise ValueError('Existing own19 prediction freeze retained')
    rows, bindings, control, records = source_data(guard)
    known = read_fit(fit_sha, rows, bindings, control, guard)
    for name in KNOWN_NAMES:
        io.file_record(known['outputs'][name], ART / (name + '.f32'), guard)
    with columns(rows, 'qualifying', records, guard) as vectors:
        outputs = produce(CANDIDATES, vectors, known['coefficients'], guard)
    return write('freeze', dict(primary=PRIMARY, known_sha256=fit_sha, source_sha256=bindings,
                                 outputs={**known['outputs'], **outputs}, qualifying_labels_read=False), guard)


def captured(phase_shas, guard):
    rows, bindings, control, records = source_data(guard)
    fit_sha, freeze_sha = (phase_shas[phase] for phase in ('known', 'freeze'))
    known = read_fit(fit_sha, rows, bindings, control, guard)
    frozen = require('freeze', freeze_sha, guard)
    if (frozen['primary'] != PRIMARY or frozen['source_sha256'] != bindings
            or frozen['known_sha256'] != fit_sha or set(frozen['outputs']) != set(KNOWN_NAMES + CANDIDATES)
            or any(frozen['outputs'][name] != output for name, output in known['outputs'].items())):
        raise ValueError('All six complete source-bound own19 predictions required')
    stored = {name: io.file_record(output, ART / (name + '.f32'), guard)
              for name, output in frozen['outputs'].items()}
    return rows, records, known, frozen, stored


def stored_vector(name, record, query):
    return io.inputs.raw_control(ART / (name + '.f32'), record, COUNTS[query])


def check_bits(stored, vectors, coefficients, name_index, guard):
    if name_index == 2:
        for lo in range(0, len(stored), 4096):
            guard()
            if not np.array_equal(stored[lo:lo + 4096].view('u4'), vectors[-1][lo:lo + 4096].view('u4')):
                raise ValueError('Matched remote control must retain every original float32 bit')
        return
    weights = coefficients['simplex_weights'] if name_index == 0 else coefficients['ridge_weights']
    intercept = 0. if name_index == 0 else coefficients['ridge_intercept']
    if len(weights) != len(vectors):
        raise ValueError('All nineteen replay coefficients required')
    for lo in range(0, len(stored), 4096):
        guard()
        hi = min(lo + 4096, len(stored))
        expected = np.full(hi - lo, intercept, dtype=np.float64)
        for vector, weight in zip(vectors, weights):
            expected = expected + float(weight) * vector[lo:hi].astype(np.float64)
        if not np.array_equal(stored[lo:hi].view('u4'), np.clip(expected, 1.05, 4.95).astype('<f4').view('u4')):
            raise ValueError('Every frozen own19 prediction bit must independently replay')


def preaudit(phase_shas, guard):
    if proof_path('preaudit').exists():
        raise ValueError('Existing own19 preaudit proof retained')
    rows, records, known, _, stored = captured(phase_shas, guard)
    fit = known['coefficients']
    with columns(rows, 'known', records, guard) as vectors, known_labels(records) as labels:
        evidence = replay.verify(vectors, labels, fit, guard)
        known_scores = {}
        for i, name in enumerate(KNOWN_NAMES):
            with stored_vector(name, stored[name], 'known') as values:
                check_bits(values, vectors, fit, i, guard)
                known_scores[name] = sources.previous_replay.known_rmse(values, labels)
    with columns(rows, 'qualifying', records, guard) as vectors:
        for i, name in enumerate(CANDIDATES):
            with stored_vector(name, stored[name], 'qualifying') as values:
                check_bits(values, vectors, fit, i, guard)
    return write('preaudit', dict(primary=PRIMARY, known_sha256=phase_shas['known'],
                                  freeze_sha256=phase_shas['freeze'], source_sha256=known['source_sha256'],
                                  all_six_vectors_bitwise=True, apparent_known_fit_rmse=known_scores,
                                  known_score_is_nested_cross_validation=False,
                                  qualifying_labels_read=False, **evidence), guard)


def postfreeze(phase_shas, guard):
    rows, records, known, frozen, stored = captured(phase_shas, guard)
    proof = require('preaudit', phase_shas['preaudit'], guard)
    if (proof['primary'] != PRIMARY or proof['known_sha256'] != phase_shas['known']
            or proof['freeze_sha256'] != phase_shas['freeze'] or proof['source_sha256'] != known['source_sha256']
            or proof['simplex_supports_examined'] != math.SUPPORTS or proof['ridge_equations'] != math.FAMILIES + 1
            or proof['all_six_vectors_bitwise'] is not True):
        raise ValueError('Complete independent preaudit required before opening recovered labels')
    return rows, records, known, frozen, stored


def score(name, values, y, frozen, guard, *, independent=False):
    clipped = np.clip(values.astype(np.float64), 1.05, 4.95)
    groups = sources.previous_replay.score_groups(clipped, y, guard, chunked=independent)
    return dict(candidate=name, groups=groups, prediction_sha256=frozen['outputs'][name]['sha256'],
                both_groups_below_target=all(group['rmse'] < TARGET for group in groups.values()))


def audit(phase_shas, guard):
    if proof_path('audit').exists():
        raise ValueError('Existing own19 audit proof retained')
    _, _, _, frozen, stored = postfreeze(phase_shas, guard)
    labels, blob = sources.previous_replay.labels(guard)
    results = []
    for name in CANDIDATES:
        with stored_vector(name, stored[name], 'qualifying') as values:
            results.append(score(name, values, labels, frozen, guard))
    return write('audit', dict(primary=PRIMARY, preaudit_sha256=phase_shas['preaudit'], results=results,
                               label_git_blob=blob, qualifying_labels_read=True,
                               qualifying_labels_used_for_fitting_or_selection=False,
                               official_or_untouched_test=False), guard)


def canonical(phase_shas, guard):
    if proof_path('canonical').exists():
        raise ValueError('Existing own19 canonical proof retained')
    rows, records, known, frozen, stored = postfreeze(phase_shas, guard)
    prior = require('audit', phase_shas['audit'], guard)
    if (prior['primary'] != PRIMARY or prior['preaudit_sha256'] != phase_shas['preaudit']
            or [row['candidate'] for row in prior['results']] != list(CANDIDATES)
            or prior['qualifying_labels_used_for_fitting_or_selection'] is not False
            or prior['official_or_untouched_test'] is not False):
        raise ValueError('Exact fixed candidate scores required for independent replay')
    labels, blob = sources.previous_replay.labels(guard)
    if prior['label_git_blob'] != blob:
        raise ValueError('Exact unchanged canonical recovered outcome blob required')
    results = []
    with columns(rows, 'qualifying', records, guard) as vectors:
        for i, name in enumerate(CANDIDATES):
            with stored_vector(name, stored[name], 'qualifying') as values:
                check_bits(values, vectors, known['coefficients'], i, guard)
                row = score(name, values, labels, frozen, guard, independent=True)
            earlier = prior['results'][i]
            if (row['prediction_sha256'] != earlier['prediction_sha256']
                    or set(row['groups']) != set(earlier['groups'])
                    or row['both_groups_below_target'] is not earlier['both_groups_below_target']
                    or any(r['rows'] != earlier['groups'][group]['rows'] or not np.isclose(
                        r['rmse'], earlier['groups'][group]['rmse'], rtol=0., atol=1e-12)
                           for group, r in row['groups'].items())):
                raise ValueError('Independent complete qualifying group scores must agree')
            results.append(row)
    primary = results[0]
    return write('canonical', dict(primary=PRIMARY, groups=primary['groups'], results=results,
                                    prediction_sha256=primary['prediction_sha256'],
                                    both_groups_below_target=primary['both_groups_below_target'],
                                    simplex_supports_examined=math.SUPPORTS, ridge_equations=math.FAMILIES + 1,
                                    all_six_vectors_independently_verified=True, full_inherited_source_closure_rehashed=True,
                                    source_sha256=known['source_sha256'], predecessor_sha256=phase_shas,
                                    label_git_blob=blob, qualifying_labels_read=True,
                                    qualifying_labels_used_for_fitting_or_selection=False,
                                    official_or_untouched_test=False), guard)
