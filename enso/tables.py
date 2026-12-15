"""
Error metrics of the ENSO experiment (Table 2, the ENSO table and the numbers quoted in the text).

  rRMSE = sqrt( mean over grid points i and months n of ((a_{n,i} - a*_{n,i}) / sigma_{g(i)})^2 ),

with sigma_g the climatological standard deviation of the field g (SSTA or SSHA) that grid point i
belongs to: the square root of the variance over the full reanalysis record, averaged over
longitude. A value of 1 is the error of the climatological mean. The evaluation period starts in
January 1985. Field values and regime-wise values use the same sigma_g; the Nino-region values are
the RMSE of the regional mean of SSHA over the standard deviation of that regional mean. Each entry
is the mean over the seeds found in data/enso/runs/, with the standard deviation over the seeds.

For RIGM-EnKF, 'forecast' is the one-month forecast launched from each analysis without the next
observation, and 'prior mean' is the error of the filter's own prior mean, which uses the next
observation through the regime estimate. The side forecast always switches models with the
minimum-jump generator, so for the run with the unpenalized generator the prior mean is the
forecast that reflects its switching.

Usage:  python tables.py
"""
import glob
import json
import os

import numpy as np

import config as C
from fit_clustering import labels

ROWS = [('SM-EnKF (GFDL-CM4)', 'sm_GFDL'), ('SM-EnKF (UKESM1-0-LL)', 'sm_UKESM'), ('StdMM-EnKF', 'stdmm'),
        ('GM-EnKF', 'gm'), ('RIGM-EnKF', 'rigm'), ('RIGM-EnKF, constant weight', 'rigm_const'),
        ('RIGM-EnKF, cross-validated weights', 'rigm_cv'), ('RIGM-EnKF, unpenalized generator', 'rigm_slsqp')]


def metrics(run, truth, lon, sig, lab):
    t, lt = truth[C.I_TEST:], lab[C.I_TEST:]
    m = {}
    for key, name in (('analy_mean', 'an'), ('forecast_mean', 'fc'), ('prior_mean', 'pr')):
        e = (run[key][C.I_TEST:] - t) / sig[None, :, None]              # standardized error (T, 2, Nx)
        m[name] = np.sqrt(np.mean(e ** 2))
        m[name + '_field'] = np.sqrt(np.mean(e ** 2, axis=(0, 2)))      # SSTA, SSHA
        m[name + '_regime'] = np.array([np.sqrt(np.mean(e[lt == k] ** 2)) for k in range(C.N_REGIMES)])
    reg = []
    for lo, hi in C.BANDS.values():                                     # SSHA regional means
        msk = (lon >= lo) & (lon <= hi)
        a, tt = run['analy_mean'][C.I_TEST:, 1][:, msk].mean(1), t[:, 1][:, msk].mean(1)
        reg.append(np.sqrt(np.mean((a - tt) ** 2)) / truth[:, 1][:, msk].mean(1).std())
    m['an_nino'] = np.array(reg)
    m['switches'] = float(np.mean(run['n_switch'][C.I_TEST:]))
    return m


if __name__ == '__main__':
    truth, lon, _ = C.load_truth()
    sig = np.sqrt(np.mean(np.var(truth, axis=0), axis=1))          # (2,): SSTA, SSHA
    lab = labels(truth.shape[0])
    res, out = {}, {}
    for label, tag in ROWS:
        rr = [metrics(np.load(f), truth, lon, sig, lab) for f in sorted(glob.glob(os.path.join(C.RUNS, f'{tag}_seed*.npz')))]
        if not rr:
            continue
        v = {k: np.array([r[k] for r in rr]) for k in rr[0]}
        res[tag] = v
        out[tag] = {k: (v[k].mean(0).tolist(), v[k].std(0).tolist()) for k in v}
        print(f'{label:34s} n={len(rr):2d}  analysis {v["an"].mean():.3f} +- {v["an"].std():.3f}  forecast {v["fc"].mean():.3f} +- {v["fc"].std():.3f}'
              f'  SSTA, SSHA {np.round(v["an_field"].mean(0), 2)}  Regimes 1-4 {np.round(v["an_regime"].mean(0), 2)}'
              f'  SSHA Nino 3, 3.4, 4 {np.round(v["an_nino"].mean(0), 2)}'
              + (f'  prior mean {v["pr"].mean():.3f}  switches per cycle {v["switches"].mean():.1f}' if tag.startswith('rigm') else ''))
    if 'rigm' in res:
        print('\nRIGM-EnKF against the other filters (runs of one seed share the observations):')
        M = res['rigm']
        for label, tag in ROWS:
            if tag != 'rigm' and tag in res and len(res[tag]['an']) == len(M['an']):
                v = res[tag]
                print(f'  {label:34s} analysis {100 * (M["an"] / v["an"] - 1).mean():+5.1f}% (lower in {(M["an"] < v["an"]).sum()} of {len(M["an"])} seeds)'
                      f'  forecast {100 * (M["fc"] / v["fc"] - 1).mean():+5.1f}% (lower in {(M["fc"] < v["fc"]).sum()})')
    with open(os.path.join(C.DATA, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=1)
