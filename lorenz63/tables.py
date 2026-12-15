"""
Error metrics of the Lorenz-63 experiment (Table 2 and the numbers quoted in the text).

  rRMSE = sqrt( mean over variables i and test cycles n of ((a_{n,i} - a*_{n,i}) / sigma_i)^2 ),

with sigma_i the standard deviation of variable i over the full truth record, so that a value of
1 is the error of the climatological mean. The first 40 test cycles are discarded. Each entry is
the mean over the seeds found in data/lorenz63/runs/, with the standard deviation over the seeds.

Usage:  python tables.py
"""
import glob
import json
import os

import numpy as np

import config as C

truth_full, _, S_full = C.load_data()
truth = truth_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE]
S = S_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE]
SIG = truth_full.std(axis=0)
B = C.SPINUP


def pervar(a):
    return np.sqrt(np.mean((a - truth)[B:] ** 2, axis=0)) / SIG


def stat(runs):
    """Mean and standard deviation over the runs of the rRMSE, and the mean per-variable values."""
    pv = np.array([pervar(r) for r in runs])
    v = np.sqrt(np.mean(pv ** 2, axis=1))
    return float(v.mean()), float(v.std()), pv.mean(axis=0).tolist()


def runs(tag):
    return [np.load(f) for f in sorted(glob.glob(os.path.join(C.RUNS, f'{tag}_seed*.npz')))]


if __name__ == '__main__':
    ROWS = [('SM-EnKF', 'sm_{c}'), ('StdMM-EnKF', 'stdmm_{c}'), ('GM-EnKF', 'gm_{c}'), ('RIGM-EnKF', 'rigm_{c}'),
            ('RIGM-EnKF, window ending at n-1', 'rigm_lag_{c}'), ('RIGM-EnKF, unpenalized generator', 'rigm_{c}_slsqp')]
    ROWS += [(f'RIGM-EnKF, nu = {nu}', 'rigm_{c}_nu' + nu) for nu in ('0', '0.5', '1', '4', '50')]
    out = {'sigma': SIG.tolist()}
    print('climatological standard deviation (x, y, z):', SIG.round(3))
    for case in C.CASES:
        print(f'--- {case}')
        for label, pat in ROWS:
            tag = pat.format(c=case)
            rr = runs(tag)
            if not rr:
                continue
            an, fc = stat([r['analy_mean'] for r in rr]), stat([r['forecast_mean'] for r in rr])
            line = f'{label:34s} n={len(rr):2d}  analysis {an[0]:.3f} +- {an[1]:.0e}  forecast {fc[0]:.3f} +- {fc[1]:.0e}  analysis (x, y, z) {np.round(an[2], 3)}'
            out[tag] = dict(n=len(rr), analysis=an[0], analysis_sd=an[1], analysis_xyz=an[2],
                            forecast=fc[0], forecast_sd=fc[1], forecast_xyz=fc[2])
            if 'regime_weights' in rr[0].files and tag.startswith('rigm'):
                acc = np.mean([np.mean((r['regime_weights'][B:, 1] > 0.5) == (S[B:] == 1)) for r in rr])
                nsw = np.mean([r['n_switch'][B:].mean() for r in rr])
                line += f'  regime accuracy {acc:.3f}  switches per cycle {nsw:.1f}'
                out[tag].update(regime_accuracy=float(acc), switches_per_cycle=float(nsw))
            print(line)
    with open(os.path.join(C.DATA, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=1)
