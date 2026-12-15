"""
Error metrics of the barotropic experiment (Table 2 and the numbers quoted in the text).

For each group of variables g = U, w, T (1, 21 and 21 entries), the RMSE over the test cycles is
divided by the climatological standard deviation of the group, and the three values are pooled:

  rRMSE = sqrt( sum_g d_g (RMSE_g / sigma_g)^2 / d ),   d_g = (1, 21, 21),  d = 43,

so that a value of 1 is the error of the climatological mean. The first 40 test cycles are
discarded. Each entry is the mean over the seeds found in data/barotropic/runs/, with the standard
deviation over the seeds.

Usage:  python tables.py
"""
import glob
import json
import os

import numpy as np

import config as C

truth_full, _ = C.load_data()
truth = truth_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE]
B = C.SPINUP
DIM = {g: len(idx) for g, idx in C.GROUPS.items()}


def groups(est):
    """RMSE of each group over its climatological standard deviation: [U, w, T]."""
    out = []
    for idx in C.GROUPS.values():
        rmse = np.sqrt(np.mean((est[B:, idx] - truth[B:, idx]) ** 2))
        out.append(float(rmse / np.sqrt(np.mean(np.var(truth_full[:, idx], axis=0)))))
    return out


def pooled(g):
    return float(np.sqrt(sum(d * v ** 2 for d, v in zip(DIM.values(), g)) / sum(DIM.values())))


if __name__ == '__main__':
    ROWS = [('SM-EnKF', 'sm'), ('StdMM-EnKF', 'stdmm'), ('GM-EnKF', 'gm'), ('RIGM-EnKF', 'rigm'),
            ('RIGM-EnKF, window ending at n-1', 'rigm_lag'), ('RIGM-EnKF, unpenalized generator', 'rigm_slsqp')]
    out = {}
    for label, tag in ROWS:
        rr = [np.load(f) for f in sorted(glob.glob(os.path.join(C.RUNS, f'{tag}_seed*.npz')))]
        rr = [r for r in rr if np.all(np.isfinite(r['analy_mean']))]
        if not rr:
            continue
        ga = np.array([groups(r['analy_mean']) for r in rr])
        gf = np.array([groups(r['forecast_mean']) for r in rr])
        an, fc = np.array([pooled(g) for g in ga]), np.array([pooled(g) for g in gf])
        line = (f'{label:34s} n={len(rr):2d}  analysis {an.mean():.3f} +- {an.std():.3f}  forecast {fc.mean():.3f} +- {fc.std():.3f}'
                f'  analysis (U, w, T) {np.round(ga.mean(axis=0), 3)}')
        out[tag] = dict(n=len(rr), analysis=float(an.mean()), analysis_sd=float(an.std()), forecast=float(fc.mean()),
                        forecast_sd=float(fc.std()), analysis_UwT=ga.mean(axis=0).tolist(), forecast_UwT=gf.mean(axis=0).tolist())
        if tag.startswith('rigm'):
            nsw = float(np.mean([r['n_switch'][B:].mean() for r in rr]))
            line += f'  switches per cycle {nsw:.1f}'
            out[tag]['switches_per_cycle'] = nsw
        print(line)
    with open(os.path.join(C.DATA, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=1)
