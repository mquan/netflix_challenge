"""Original known-only simplex and ridge objectives with nineteen matched families."""

import numpy as np
from scipy.optimize import minimize


FAMILIES = 19
SUPPORTS = (1 << FAMILIES) - 1
RIDGE_LAMBDA = 10.
BLOCK = 32768


def statistics(columns, labels, guard):
    """Accumulate the complete centered simplex and raw ridge equations."""
    count = len(labels)
    if (not count or labels.shape != (count,) or not np.isin(labels, [1, 2, 3, 4, 5]).all()
            or len(columns) != FAMILIES or any(v.shape != labels.shape for v in columns)):
        raise ValueError('Every original known rating and nineteen matched families required')
    gram, rhs = np.zeros((FAMILIES, FAMILIES)), np.zeros(FAMILIES)
    raw, target = np.zeros((FAMILIES + 1, FAMILIES + 1)), np.zeros(FAMILIES + 1)
    for lo in range(0, count, BLOCK):
        guard()
        hi = min(lo + BLOCK, count)
        z = np.empty((hi - lo, FAMILIES + 1), dtype=np.float64)
        for i, vector in enumerate(columns):
            z[:, i] = vector[lo:hi]
        z[:, -1] = 1.
        if not np.isfinite(z).all():
            raise ValueError('Complete finite owned family vectors required')
        y = labels[lo:hi].astype(np.float64)
        raw += z.T @ z
        target += z.T @ y
        reference = z[:, FAMILIES - 1]
        d = z[:, :FAMILIES] - reference[:, None]
        gram += d.T @ d
        rhs += d.T @ (y - reference)
    return gram / count, rhs / count, raw, target


def polish(gram, rhs, starting, guard):
    """Find the feasible active face at the original KKT tolerance."""
    weights = np.maximum(starting, 0.)
    weights[weights < 1e-12] = 0.
    weights /= weights.sum()
    active = set(np.flatnonzero(weights))
    for iteration in range(1000):
        guard()
        ids = sorted(active)
        n = len(ids)
        system = np.ones((n + 1, n + 1))
        system[:n, :n] = gram[np.ix_(ids, ids)]
        system[-1, -1] = 0.
        target = np.r_[rhs[ids], 1.]
        try:
            solution = np.linalg.solve(system, target)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(system, target, rcond=None)[0]
        if not np.isfinite(solution).all() or np.max(np.abs(system @ solution - target)) > 1e-10:
            raise ValueError('Known-only active simplex equality system must solve')
        face = np.zeros(FAMILIES)
        face[ids] = solution[:-1]
        if face.min() < -1e-14:
            falling = [i for i in ids if face[i] < 0.]
            step = min(weights[i] / (weights[i] - face[i]) for i in falling)
            weights += step * (face - weights)
            weights[weights < 1e-14] = 0.
            weights /= weights.sum()
            active.intersection_update(np.flatnonzero(weights))
            continue
        weights = np.maximum(face, 0.)
        weights /= weights.sum()
        gradient = gram @ weights - rhs
        reduced = gradient - float(weights @ gradient)
        inactive = sorted(set(range(FAMILIES)) - active)
        if inactive:
            entering = min(inactive, key=lambda i: reduced[i])
            if reduced[entering] < -1e-12:
                active.add(entering)
                continue
        complementarity = float(np.max(np.abs(weights * reduced)))
        if reduced.min() < -1e-9 or complementarity > 1e-10:
            raise ValueError('Original full simplex KKT tolerance required')
        return weights, dict(active_face_solves=iteration + 1, minimum_reduced_gradient=float(reduced.min()),
                             complementarity_error=complementarity)
    raise ValueError('Original simplex solve did not converge')


def fit(columns, labels, guard):
    gram, rhs, raw, target = statistics(columns, labels, guard)
    initial = np.full(FAMILIES, 1. / FAMILIES)
    result = minimize(lambda w: float(w @ gram @ w - 2 * rhs @ w), initial,
                      jac=lambda w: 2 * (gram @ w - rhs), bounds=[(0., 1.)] * FAMILIES,
                      constraints=[dict(type='eq', fun=lambda w: float(w.sum() - 1.),
                                        jac=lambda w: np.ones(FAMILIES))],
                      method='SLSQP', options=dict(ftol=1e-17, maxiter=1000))
    if not result.success or result.x.min() < -1e-12 or abs(result.x.sum() - 1.) > 1e-10:
        raise ValueError('Complete original known-only simplex convergence required')
    simplex, solver = polish(gram, rhs, result.x, guard)
    penalty = np.diag([RIDGE_LAMBDA] * FAMILIES + [0.])
    ridge = np.linalg.solve(raw + penalty, target)
    guard()
    return dict(simplex_weights=simplex.tolist(), ridge_weights=ridge[:-1].tolist(), ridge_intercept=float(ridge[-1]),
                simplex_gram=gram.tolist(), simplex_rhs=rhs.tolist(), ridge_gram=raw.tolist(), ridge_rhs=target.tolist(),
                ridge_lambda=RIDGE_LAMBDA, simplex_solver=solver, qualifying_labels_read=False)
