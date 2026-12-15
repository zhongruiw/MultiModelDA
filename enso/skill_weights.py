"""
Model skill weights p(m | r) of the two surrogates for the ENSO experiment.

The score of surrogate m in regime r is the cycled forecast error: the mean squared error of the
one-month forecast of SM-EnKF with surrogate m over the evaluation months of regime r, with each
field divided by its climatological standard deviation (the squared rRMSE of the forecast in the
regime). The weights are p(m | r) proportional to exp(-nu * E_{m,r}) with nu = 20, restricted to
[0.05, 0.95]. Needs the single-model runs (run_da.py --method sm) of both surrogates.

Writes into data/enso/:
  skill_weights.npz        regime-dependent weights (main configuration)
  skill_weights_cv.npz     the same, cross-validated in time: the evaluation period is cut into
                           five consecutive blocks, and the weights used in a block are computed
                           from the months of the other four
  skill_weights_const.npz  one constant weight for all regimes: the minimum-variance weight of the
                           two forecast errors over the evaluation period

Usage:  python skill_weights.py
"""
import glob
import os

import numpy as np

import config as C
from fit_clustering import labels

A, B = C.MODELS
N_BLOCKS = 5


def forecast_errors(key, sig=None):
    """(seeds, T, 2, Nx) error of the one-month forecast of the single-model runs of `key`,
    divided by the standard deviation of each field if sig is given."""
    fs = sorted(glob.glob(os.path.join(C.RUNS, f'sm_{key}_seed*.npz')))
    if not fs:
        raise FileNotFoundError(f'no single-model runs sm_{key}_seed*.npz in {C.RUNS}')
    e = np.stack([np.load(f)['forecast_mean'] - truth for f in fs])
    return e if sig is None else e / sig[None, None, :, None]


def softmax_weight(ea, eb, lab, sel):
    """Weight of model A in each regime from the months in `sel` (boolean, T)."""
    E = np.array([[np.mean(e[:, sel & (lab == r)] ** 2) for r in range(C.N_REGIMES)] for e in (ea, eb)])
    return np.clip(1.0 / (1.0 + np.exp(-C.NU * (E[1] - E[0]))), *C.CLIP), E


def save(name, tables, block):
    np.savez(os.path.join(C.DATA, name), table=np.stack(tables), block=block, fcm='fcm.pkl', models=np.array([A, B]))


if __name__ == '__main__':
    truth, lon, _ = C.load_truth()
    T = truth.shape[0]
    sig = np.sqrt(np.mean(np.var(truth, axis=0), axis=1))          # (2,): SSTA, SSHA
    lab = labels(T)
    test = np.arange(T) >= C.I_TEST
    ea, eb = forecast_errors(A, sig), forecast_errors(B, sig)

    w, E = softmax_weight(ea, eb, lab, test)
    save('skill_weights.npz', [np.stack([w, 1 - w])], np.zeros(T, dtype=int))
    print(f'squared forecast rRMSE in Regimes 1-4: {A} {np.round(E[0], 3)}, {B} {np.round(E[1], 3)}')
    print(f'model skill weights p({A} | r) = {np.round(w, 3)}')

    edges = np.linspace(C.I_TEST, T, N_BLOCKS + 1).round().astype(int)
    block = np.zeros(T, dtype=int)
    for b in range(N_BLOCKS):
        block[edges[b]:edges[b + 1]] = b
    tabs = []
    for b in range(N_BLOCKS):
        w, _ = softmax_weight(ea, eb, lab, test & (block != b))
        tabs.append(np.stack([w, 1 - w]))
        print(f'cross-validated weights, block {b + 1} (months {edges[b]}-{edges[b + 1] - 1}): p({A} | r) = {np.round(w, 3)}')
    save('skill_weights_cv.npz', tabs, block)

    # constant weight: minimum variance of a * e_A + (1 - a) * e_B over the evaluation period
    ua, ub = forecast_errors(A), forecast_errors(B)
    p, q, c = (float(np.mean(x[:, test] * y[:, test])) for x, y in ((ua, ua), (ub, ub), (ua, ub)))
    den = p + q - 2 * c
    a0 = 0.5 if den <= 0 else float(np.clip((q - c) / den, 0.0, 1.0))
    a0 = float(np.clip(a0, *C.CLIP))
    save('skill_weights_const.npz', [np.stack([np.full(C.N_REGIMES, a0), np.full(C.N_REGIMES, 1 - a0)])], np.zeros(T, dtype=int))
    print(f'constant weight of {A}: {a0:.3f}')
