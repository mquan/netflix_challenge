"""Independent replay from compact sources of the full matched remote ridge pair."""

import hashlib
import os

import numpy as np

from upstream_factored_rbm_admission import file_identity
from upstream_two_remote_trajectories_inputs_v1 import COUNTS, ROOT
from verify_upstream_remote_weekend_return import compact_headers


REPLAY_BLOCK = 4096
PREDICTION_BLOCK = 8192
FOLDS = 5
GROUPS = 10
PENALTY = 1000.


def read_compact(path, record, query, guard):
    """Authenticate the same original NPZ descriptor used for ZIP and NumPy reads."""
    guard()
    with path.open('rb') as stream:
        before = file_identity(os.fstat(stream.fileno()))
        if before != record['identity']:
            raise ValueError('Original compact file identity required')
        compact_headers(stream, COUNTS)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as bundle:
            values = bundle[query]
        if (before != file_identity(os.fstat(stream.fileno())) or before != file_identity(path.stat())):
            raise ValueError('Original compact file changed during replay')
    if values.shape != (COUNTS[query],) or values.dtype != np.dtype('<f4') or not np.isfinite(values).all():
        raise ValueError('Exact complete original compact prediction required')
    return np.clip(values, 0., 6.)


def compact_matrix(query, candidates, retained, records, guard):
    """Load only one complete query at a time, checking all original aliases."""
    known_ids = [row['id'] for row in candidates]
    indices = {row['id']: i for i, row in enumerate(retained)}
    if (query not in COUNTS or len(set(known_ids)) != len(known_ids)
            or not indices or len(indices) != len(retained) or not set(indices).issubset(known_ids)):
        raise ValueError('Complete original compact query sequence and retained identities required')
    result = np.empty((COUNTS[query], len(retained)), dtype='<f4')
    for row in candidates:
        relative = row['compact_pair']
        values = read_compact(ROOT / relative, records[relative], query, guard)
        if hashlib.sha256(memoryview(values)).hexdigest() != row['clipped_pair_sha256'][query]:
            raise ValueError('Complete independent compact prediction hash changed')
        if row['id'] in indices:
            result[:, indices[row['id']]] = values
    guard()
    return result


def check_weights(matrix, labels, groups, weights, guard):
    """Rebuild all 10 systems, solve by Cholesky and check every normal equation."""
    if matrix.ndim != 2 or matrix.shape[1] == 0 or matrix.dtype != np.dtype('<f4'):
        raise ValueError('Complete original compact known matrix required')
    width = matrix.shape[1] + 1
    if (labels.shape != (len(matrix),) or labels.dtype != np.dtype('<f8')
            or groups.dtype != np.dtype('i1') or groups.shape != labels.shape
            or set(np.unique(groups)) != set(range(GROUPS)) or weights.shape != (FOLDS, width)
            or not np.isfinite(weights).all()):
        raise ValueError('Full complement of five finite known-only coefficient vectors required')
    grams = np.zeros((GROUPS, width, width))
    rhs = np.zeros((GROUPS, width))
    for group in range(GROUPS):
        indices = np.flatnonzero(groups == group)
        for lo in range(0, len(indices), REPLAY_BLOCK):
            guard()
            rows = indices[lo:lo + REPLAY_BLOCK]
            values = np.column_stack((matrix[rows].astype(np.float64), np.ones(len(rows))))
            grams[group] += np.einsum('ri,rj->ij', values, values, optimize=True)
            rhs[group] += np.einsum('ri,r->i', values, labels[rows], optimize=True)
    penalty = np.diag([PENALTY] * (width - 1) + [0.])
    max_residual = 0.
    max_coefficient_delta = 0.
    for fold, actual in enumerate(weights):
        guard()
        retained = [i for i in range(GROUPS) if i // 2 != fold]
        system = np.add.reduce(grams[retained], axis=0) + penalty
        target = np.add.reduce(rhs[retained], axis=0)
        lower = np.linalg.cholesky(system)
        independently_solved = np.linalg.solve(lower.T, np.linalg.solve(lower, target))
        residual = float(np.max(np.abs((system @ actual - target) / (1. + np.abs(target)))))
        coefficient_delta = float(np.max(np.abs(actual - independently_solved)))
        max_residual = max(max_residual, residual)
        max_coefficient_delta = max(max_coefficient_delta, coefficient_delta)
        if residual > 1e-10 or coefficient_delta > 1e-8:
            raise ValueError('Full independent ridge equations or coefficient replay differs')
    return dict(equations=FOLDS * width, max_scaled_residual=max_residual,
                max_absolute_coefficient_delta=max_coefficient_delta)


def check_predictions(query, matrix, frozen, weights, guard, *, groups=None):
    """Replay every frozen float32 bit using the admitted stored coefficients."""
    if (query not in COUNTS or matrix.shape != (COUNTS[query], weights.shape[1] - 1)
            or frozen.shape != (len(matrix),) or frozen.dtype != np.dtype('<f4')
            or weights.shape[0] != FOLDS or (groups is None) != (query == 'qual')):
        raise ValueError('Complete original frozen candidate and query populations required')
    if groups is not None and (groups.shape != frozen.shape or set(np.unique(groups)) != set(range(GROUPS))):
        raise ValueError('Exact independent known group coverage required')
    for lo in range(0, len(matrix), PREDICTION_BLOCK):
        guard()
        hi = min(lo + PREDICTION_BLOCK, len(matrix))
        values = np.column_stack((matrix[lo:hi].astype(np.float64), np.ones(hi - lo)))
        if groups is None:
            fold_values = [np.clip(np.dot(values, coef), 1.05, 4.95).astype('<f4') for coef in weights]
            expected = np.add.reduce(fold_values, axis=0, dtype=np.float64) / FOLDS
        else:
            expected = np.empty(hi - lo, dtype='<f4')
            for fold in range(FOLDS):
                mask = groups[lo:hi] // 2 == fold
                expected[mask] = np.clip(np.dot(values[mask], weights[fold]), 1.05, 4.95)
        if not np.array_equal(np.asarray(expected, dtype='<f4').view('u4'), frozen[lo:hi].view('u4')):
            raise ValueError('Every frozen prediction bit must match independent compact replay')
    return len(matrix)
