"""Five-fold known-only ridge and matched fold bag for the remote trajectories."""

import math

import numpy as np

from upstream_complete_trajectory_ops import COUNTS
from upstream_nonlinear import ridge_weights


BLOCK = 8192
GROUPS = 10
FOLDS = 5
PENALTY = 1000
LOWER = 1.05
UPPER = 4.95


def canonical_columns(candidates):
    """Only exact aliases on both complete prediction queries can be removed."""
    retained, aliases = [], []
    original = {}
    for row in candidates:
        key = tuple(row['clipped_pair_sha256'][query] for query in COUNTS)
        if key in original:
            aliases.append(dict(id=row['id'], alias_of=original[key], clipped_pair_sha256=list(key)))
        else:
            original[key] = row['id']
            retained.append(row)
    return retained, aliases


def design(block, size, columns):
    values = np.asarray(block)
    if (values.shape != (size, columns) or values.dtype != np.dtype('<f4')
            or not np.isfinite(values).all() or np.any((values < 0) | (values > 6))):
        raise ValueError('Complete finite clipped float32 feature block required')
    result = np.empty((size, columns + 1), dtype=np.float64)
    result[:, :-1] = values
    result[:, -1] = 1.
    return result


def fit_known(read_block, labels, groups, columns, guard):
    """Fit five fixed ridge models using only known features and labels."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if (columns <= 0 or labels.dtype != np.dtype('<f8') or groups.dtype != np.dtype('i1')
            or labels.ndim != 1 or groups.shape != labels.shape
            or not np.isfinite(labels).all() or np.any((labels < 1) | (labels > 5))
            or set(np.unique(groups)) != set(range(GROUPS))):
        raise ValueError('Exact finite known labels and all ten original row groups required')
    dimension = columns + 1
    grams = np.zeros((GROUPS, dimension, dimension), dtype=np.float64)
    rhs = np.zeros((GROUPS, dimension), dtype=np.float64)
    for lo in range(0, len(labels), BLOCK):
        guard()
        hi = min(lo + BLOCK, len(labels))
        x = design(read_block(lo, hi), hi - lo, columns)
        group_rows = groups[lo:hi]
        y = labels[lo:hi]
        for group in range(GROUPS):
            keep = group_rows == group
            selected = x[keep]
            grams[group] += selected.T @ selected
            rhs[group] += selected.T @ y[keep]
    weights = []
    for fold in range(FOLDS):
        guard()
        weights.append(ridge_weights(grams, rhs, np.arange(GROUPS) // 2 != fold, PENALTY))
    return grams, rhs, np.stack(weights)


def predict_fold(design_matrix, weights):
    return np.clip(design_matrix @ weights, LOWER, UPPER).astype('<f4')


def batches(read_block, count, weights, guard, *, known_groups=None):
    """Yield every ordered known OOF row or every matched qualifying bag row."""
    weights = np.asarray(weights)
    if (count <= 0 or weights.ndim != 2 or weights.shape[0] != FOLDS or weights.shape[1] < 2
            or weights.dtype != np.dtype('<f8') or not np.isfinite(weights).all()):
        raise ValueError('Five fixed finite ridge models and complete query length required')
    if known_groups is not None:
        known_groups = np.asarray(known_groups)
        if (known_groups.dtype != np.dtype('i1') or known_groups.shape != (count,)
                or set(np.unique(known_groups)) != set(range(GROUPS))):
            raise ValueError('Complete original known groups required for OOF prediction')
    for lo in range(0, count, BLOCK):
        guard()
        hi = min(lo + BLOCK, count)
        x = design(read_block(lo, hi), hi - lo, weights.shape[1] - 1)
        if known_groups is None:
            total = np.zeros(hi - lo, dtype=np.float64)
            for coef in weights:
                total += predict_fold(x, coef).astype(np.float64)
            result = (total / FOLDS).astype('<f4')
        else:
            result = np.empty(hi - lo, dtype='<f4')
            fold_ids = known_groups[lo:hi] // 2
            for fold, coef in enumerate(weights):
                holdout = fold_ids == fold
                result[holdout] = predict_fold(x[holdout], coef)
        yield lo, result


def compare_known(candidate, control, labels, groups, guard):
    """Score only known OOF predictions against the same rows and control."""
    candidate, control, labels, groups = map(np.asarray, (candidate, control, labels, groups))
    count = len(labels)
    if (labels.shape != (count,) or labels.dtype != np.dtype('<f8')
            or groups.shape != (count,) or groups.dtype != np.dtype('i1')
            or set(np.unique(groups)) != set(range(GROUPS))
            or any(a.shape != (count,) or a.dtype != np.dtype('<f4') for a in (candidate, control))):
        raise ValueError('Matched complete known labels, groups and candidate/control pair required')
    sums = np.zeros((2, FOLDS), dtype=np.float64)
    counts = np.bincount(groups // 2, minlength=FOLDS)
    for lo in range(0, count, BLOCK):
        guard()
        hi = min(lo + BLOCK, count)
        y = labels[lo:hi]
        fold_ids = groups[lo:hi] // 2
        if not np.isfinite(y).all() or np.any((y < 1) | (y > 5)):
            raise ValueError('Finite known rating outcomes required')
        for model, values in enumerate((candidate, control)):
            p = values[lo:hi].astype(np.float64)
            if not np.isfinite(p).all():
                raise ValueError('Finite complete candidate and control predictions required')
            errors = (np.clip(p, LOWER, UPPER) - y) ** 2
            for fold in range(FOLDS):
                sums[model, fold] += math.fsum(errors[fold_ids == fold])
    return {
        name: dict(rmse=math.sqrt(math.fsum(sums[i]) / count),
                   fold_rmse=[math.sqrt(value / rows) for value, rows in zip(sums[i], counts)])
        for i, name in enumerate(('candidate', 'control'))
    }
