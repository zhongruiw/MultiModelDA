"""
Ensemble bookkeeping of the mixture filters: sub-ensemble sizes, the analysis-step reallocation
(greedy transfer and sampling of the moved members) and the generator of the continuous-time
Markov chain that switches the forecast model of a member between two analyses.
"""
from collections import deque

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def allocate_ensemble(ensemble_size, weights):
    """
    Allocate an integer number of ensemble members to each model, summing to ensemble_size,
    approximately proportional to weights (largest remainder method).
    """
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    w = w / total
    raw = w * ensemble_size
    alloc = np.floor(raw).astype(int)
    remainder = ensemble_size - alloc.sum()
    frac = raw - np.floor(raw)
    order = np.argsort(-frac)  # descending
    alloc[order[:remainder]] += 1
    return alloc.tolist()


def reallocate_ens(initial_allocation, target_counts):
    """Move members between models until the target sizes are met, with the minimum number of
    moves (pen for ensemble member, drawer for model). Returns the new index lists."""
    M = len(initial_allocation)
    initial_counts = [len(pens) for pens in initial_allocation]
    delta = [target_counts[i] - initial_counts[i] for i in range(M)]
    drawers = [list(pens) for pens in initial_allocation] # Create copy of allocation
    surplus = deque()
    deficit = deque()
    for i in range(M):
        if delta[i] < 0:
            surplus.append((i, -delta[i]))
        elif delta[i] > 0:
            deficit.append((i, delta[i]))
    while surplus and deficit:
        s_idx, s_amt = surplus[0]
        d_idx, d_amt = deficit[0]
        move_amt = min(s_amt, d_amt)
        for _ in range(move_amt):
            pen_id = drawers[s_idx].pop()
            drawers[d_idx].append(pen_id)
        # Update queue entries
        if s_amt > d_amt:
            surplus[0] = (s_idx, s_amt - move_amt)
            deficit.popleft()
        elif d_amt > s_amt:
            deficit[0] = (d_idx, d_amt - move_amt)
            surplus.popleft()
        else:
            surplus.popleft()
            deficit.popleft()

    return drawers


def markov_generator(mu0, muT, T, clip=True):
    """
    Find a time-homogeneous generator matrix Q such that muT ~ mu0 @ expm(T * Q), by sequential
    least-squares programming from a random start (the unpenalized problem of Appendix H).
    Returns:
        Q_opt (np.ndarray): generator matrix (n x n)
        h (np.ndarray): holding parameters (n,)
        R (np.ndarray): routing matrix (n x n)
    With clip=True, tiny negative rates left by the solver are clipped and the rows of the routing
    matrix renormalized (Lorenz-63 and ENSO runs); clip=False keeps the raw solution (barotropic runs).
    """
    n = len(mu0)

    def objective(Q_flat):
        Q = Q_flat.reshape((n, n))
        P = expm(T * Q)
        mu_pred = mu0 @ P
        return np.sum((mu_pred - muT) ** 2)
    # off-diagonal entries >= 0, row sums == 0
    ineq_constr = {'type': 'ineq', 'fun': lambda Q_flat: Q_flat.reshape((n, n))[~np.eye(n, dtype=bool)]}
    eq_constr = {'type': 'eq', 'fun': lambda Q_flat: Q_flat.reshape((n, n)).sum(axis=1)}
    Q0 = np.random.rand(n, n)
    np.fill_diagonal(Q0, 0)
    Q0 = Q0 / Q0.sum(axis=1, keepdims=True)  # row-stochastic off-diagonal
    np.fill_diagonal(Q0, -Q0.sum(axis=1))    # make row sums 0
    result = minimize(objective, Q0.flatten(), constraints=[ineq_constr, eq_constr], method='SLSQP')
    if not result.success:
        raise RuntimeError("Optimization failed: could not find a valid generator matrix.")
    Q_opt = result.x.reshape((n, n))
    h = -np.diag(Q_opt)
    R = np.zeros_like(Q_opt)
    if not clip:
        for i in range(n):
            if h[i] > 0:
                R[i, :] = Q_opt[i, :] / h[i]
                R[i, i] = 0.0
        return Q_opt, h, R
    h = np.clip(h, 0.0, None)   # clip tiny negatives from numerics
    for i in range(n):
        if h[i] > 0:
            row = Q_opt[i, :] / h[i]
            row[i] = 0.0  # no self-transition
            row = np.clip(row, 0.0, None)  # clip tiny negatives from numerics
            s = row.sum()
            if s > 0:
                row /= s  # renormalize to sum to 1
            else:
                row = np.zeros(n)
                row[i] = 1.0   # degenerate case: stay in the same model
        else:
            row = np.zeros(n)  # stay in the same model
            row[i] = 1.0
        R[i, :] = row
    return Q_opt, h, R


def bootstrap_spawn(ens_m, n_new, jitter=1e-3):
    """n_new members resampled with replacement from ens_m (Ne, Nv), with a Gaussian jitter."""
    idx = np.random.randint(ens_m.shape[0], size=n_new)   # ens_m: (Ne, Nv)
    new = ens_m[idx].copy()
    if jitter > 0:
        new += jitter * np.random.randn(*new.shape)
    return new


def lowrank_gaussian_spawn(ens, Ne_new, ridge=1e-6):
    """Ne_new members with the sample mean and covariance of ens (Nv, Ne), drawn in the span
    of its anomalies."""
    Nv, Ne = ens.shape
    mu = ens.mean(axis=1, keepdims=True)               # (Nv, 1)
    X  = ens - mu                                      # (Nv, Ne)
    A = X / np.sqrt(Ne - 1)                            # (Nv, Ne)
    z = np.random.randn(Ne, Ne_new)                    # (Ne, Ne_new)
    ens_new = mu + A @ z                               # (Nv, Ne_new)
    # optional tiny ridge jitter to avoid rank-deficiency artifacts
    if ridge > 0:
        ens_new += np.sqrt(ridge) * np.random.randn(*ens_new.shape)
    return ens_new


def allocate_ensemble_round(ensemble_size, weights):
    """Sub-ensemble sizes by rounding N * weights; the rounding excess goes to the largest
    (or smallest) component. Used in the barotropic experiment."""
    allocations = np.round(weights * ensemble_size).astype(int)
    excess = allocations.sum() - ensemble_size
    if excess > 0:
        max_idx = np.argmax(allocations)
        allocations[max_idx] -= excess
    elif excess < 0:
        min_idx = np.argmin(allocations)
        allocations[min_idx] -= excess
    return allocations.tolist()


def min_jump_generator(pa, pf, T):
    """
    Minimum-jump generator for two models: only the model that must lose weight has a nonzero
    exit rate, h = log(pa / pf) / T, so that pa @ expm(T * Q) = pf with the fewest expected jumps.
    Returns the holding parameters (2,) and the routing matrix (2, 2).
    """
    h = np.zeros(2)
    src = 0 if pf[0] < pa[0] else 1
    if pa[src] > 0 and pf[src] < pa[src]:
        h[src] = -np.log(max(pf[src], 1e-300) / pa[src]) / T
    return h, np.array([[0.0, 1.0], [1.0, 0.0]])


def min_jump_generator_discrete(pa, pf, dt_model, n_steps):
    """
    Minimum-jump generator for two models when the forecast draws a switch with probability
    h * dt_model at each of the n_steps model steps of a cycle (surrogates with a coarse step).
    The rate is the one for which this discrete chain keeps exactly the fraction pf / pa of the
    model that loses weight, (1 - h * dt_model) ** n_steps = pf / pa; for n_steps -> infinity it
    tends to the closed form of min_jump_generator.
    """
    pa = np.asarray(pa, dtype=float)
    pf = np.asarray(pf, dtype=float)
    h = np.zeros(2)
    src = 0 if pf[0] < pa[0] else 1
    if pa[src] > 0 and pf[src] < pa[src]:
        keep = max(pf[src], 0.0) / pa[src]
        h[src] = (1.0 - keep ** (1.0 / n_steps)) / dt_model
    return h, np.array([[0.0, 1.0], [1.0, 0.0]])


def switching_generator(pa, pf, dt_obs, dt_model, n_steps, generator='minjump', clip=True, retries=5):
    """
    Holding parameters and routing matrix of the forecast-step switching from the posterior weight
    pa to the prior weight pf. generator='minjump': the minimum-jump generator (two models).
    generator='slsqp': the unpenalized solution; if the solver fails it is retried with new random
    starts and finally replaced by the minimum-jump generator. Returns (h, R, number of failures).
    """
    n = len(pa)
    if generator == 'minjump':
        if n != 2:
            raise ValueError('the minimum-jump generator is implemented for two models only')
        h, R = min_jump_generator_discrete(pa, pf, dt_model, n_steps)
        return h, R, 0
    n_fail = 0
    for _ in range(retries):
        try:
            _, h, R = markov_generator(pa, pf, dt_obs, clip=clip)
            if np.all(np.isfinite(h)) and np.all(np.isfinite(R)):
                return h, R, n_fail
        except RuntimeError:
            pass
        n_fail += 1
    if n == 2:
        h, R = min_jump_generator_discrete(pa, pf, dt_model, n_steps)
    else:
        h, R = np.zeros(n), np.eye(n)
    return h, R, n_fail
