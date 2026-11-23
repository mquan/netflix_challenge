"""Independent compensated fit replay and exhaustive own19 simplex support check."""

from itertools import combinations, islice

import numpy as np

from verify_upstream_tree_own18_arithmetic_v1 import products


FAMILIES = 19
SUPPORTS = 524287
BATCH = 256


def solve_faces(systems, targets):
    try:
        return np.linalg.solve(systems, targets[..., None])[..., 0]
    except np.linalg.LinAlgError:
        result = np.full(targets.shape, np.nan)
        for i, (system, target) in enumerate(zip(systems, targets)):
            try:
                result[i] = np.linalg.solve(system, target)
            except np.linalg.LinAlgError:
                continue
        return result


def support_solution(gram, rhs, guard):
    if gram.shape != (FAMILIES, FAMILIES) or rhs.shape != (FAMILIES,):
        raise ValueError('All nineteen original simplex coordinates required')
    best_value = float('inf')
    best = None
    examined = 0
    for size in range(1, FAMILIES + 1):
        supports = combinations(range(FAMILIES), size)
        while batch := list(islice(supports, BATCH)):
            guard()
            ids = np.asarray(batch)
            size_batch = len(ids)
            examined += size_batch
            systems = np.ones((size_batch, size + 1, size + 1))
            systems[:, :size, :size] = gram[ids[:, :, None], ids[:, None, :]]
            systems[:, -1, -1] = 0.
            targets = np.ones((size_batch, size + 1))
            targets[:, :size] = rhs[ids]
            solutions = solve_faces(systems, targets)
            weights = np.zeros((size_batch, FAMILIES))
            weights[np.arange(size_batch)[:, None], ids] = solutions[:, :-1]
            reduced = weights @ gram - rhs + solutions[:, -1, None]
            reduced[np.arange(size_batch)[:, None], ids] = 0.
            good = (np.isfinite(solutions).all(axis=1) & (weights.min(axis=1) >= -1e-9)
                    & (reduced.min(axis=1) >= -1e-9))
            if good.any():
                valid = weights[good]
                values = ((valid @ gram - 2 * rhs) * valid).sum(axis=1)
                i = int(values.argmin())
                if values[i] < best_value:
                    best_value, best = float(values[i]), valid[i].copy()
    if examined != SUPPORTS or best is None:
        raise ValueError('Independent solution must examine every nonempty subset of the nineteen families')
    return best, examined


def verify(columns, labels, fit, guard):
    count = len(labels)
    if (len(columns) != FAMILIES or not count or any(v.shape != (count,) for v in columns)
            or not np.isin(labels, [1, 2, 3, 4, 5]).all()):
        raise ValueError('Complete original known ratings and nineteen vectors required')
    reference = columns[-1].astype(np.float64)
    centered = [v.astype(np.float64) - reference for v in columns]
    gram, rhs = products(centered, labels - reference, guard)
    del centered
    gram /= count
    rhs /= count
    independent, tested = support_solution(gram, rhs, guard)
    actual = np.asarray(fit['simplex_weights'], dtype=np.float64)
    if (actual.shape != independent.shape or not np.isfinite(actual).all()
            or actual.min() < 0. or abs(actual.sum() - 1.) > 1e-12):
        raise ValueError('Original nonnegative sum-one nineteen-family solution required')
    reduced = gram @ actual - rhs
    reduced -= actual @ reduced
    objective_gap = abs(float((actual @ gram - 2 * rhs) @ actual - (independent @ gram - 2 * rhs) @ independent))
    if (reduced.min() < -1e-9 or np.max(np.abs(actual * reduced)) > 1e-10 or objective_gap > 1e-12
            or not np.allclose(gram, fit['simplex_gram'], rtol=0., atol=1e-12)
            or not np.allclose(rhs, fit['simplex_rhs'], rtol=0., atol=1e-12)):
        raise ValueError('Independent simplex optimum, KKT and known products must match')
    raw, target = products([v.astype(np.float64) for v in columns] + [np.ones(count)], labels, guard)
    penalty = np.diag([10.] * FAMILIES + [0.])
    ridge = np.r_[fit['ridge_weights'], fit['ridge_intercept']]
    equations = raw + penalty
    expected = np.linalg.solve(equations, target)
    if (fit['ridge_lambda'] != 10. or ridge.shape != expected.shape or not np.isfinite(ridge).all()
            or not np.allclose(raw, fit['ridge_gram'], rtol=0., atol=count * 1e-12)
            or not np.allclose(target, fit['ridge_rhs'], rtol=0., atol=count * 1e-12)
            or np.max(np.abs(ridge - expected)) > 1e-7
            or np.max(np.abs(equations @ ridge - target)) / count > 1e-12):
        raise ValueError('Complete independently solved twenty ridge equations required')
    return dict(simplex_supports_examined=tested, ridge_equations=len(ridge), simplex_objective_gap=objective_gap,
                independent_simplex_weights=independent.tolist(), independent_ridge_coefficients=expected.tolist())
