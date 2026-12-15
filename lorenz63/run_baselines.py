"""
Baseline filters for the Lorenz-63 experiment.

  sm     SM-EnKF: one EAKF with the model of regime 1 (exact, or with parameter errors)
  stdmm  StdMM-EnKF: the multi-model EnKF of Bach and Ghil (2023, Method 1) with the two regime
         models; the forecast of the second model is assimilated as a pseudo-observation before
         the real observation, and both sub-ensembles restart from the same analysis

Writes data/lorenz63/runs/<method>_<case>_seed<k>.npz with the analysis mean and spread and the
one-cycle forecast mean (the prior mean of the next cycle).

Usage:  python run_baselines.py --method sm --case full --seeds 0 1 2 3 4 5 6 7 8 9
"""
import argparse
import os

import numpy as np

import config as C
from core.enkf import construct_GC, eakf
from core.ensemble import allocate_ensemble
from l63_model import L63RegimeModel

START = 3      # first analysis cycle (the first cycles are filled with observations)


def run(method, case, seed):
    cfg = C.CASES[case]
    inflation_value, localization_value = C.FILTER[method][case]
    np.random.seed(seed)

    truth_full, obs_full, _ = C.load_data()
    obs = obs_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE][:, cfg['obs_vars']]
    nobstime, nmod = C.TEST_SIZE, 3
    models = C.BIASED if cfg['model_error'] else C.EXACT
    if method == 'sm':
        models = models[:1]
    n_models = len(models)
    mlocs = np.arange(nmod)

    obs_error_var = C.SIGMA_OBS ** 2
    obs_freq_timestep = int(round(C.DT_OBS / C.DT))
    ylocs = np.array(cfg['obs_vars'])
    nobs = ylocs.shape[0]
    Hk = np.zeros((nobs, nmod))
    for iobs in range(nobs):
        Hk[iobs, ylocs[iobs]] = 1.0
    CMat = construct_GC(localization_value, mlocs, ylocs)

    ics = truth_full[:C.TRAIN_SIZE]
    n_ics = ics.shape[0]
    prior_mean = np.zeros((nobstime, nmod))
    analy_mean = np.zeros((nobstime, nmod))
    analy_spread = np.zeros((nobstime, nmod))
    if method == 'stdmm' and case == 'partial_me':
        prior_mean[:START, 0] = obs[:START, 0]
        prior_mean[:START, 1:] = ics[np.random.randint(n_ics, size=START), 1:]
    else:
        prior_mean[:START] = obs[:START]
    analy_mean[:START] = prior_mean[:START]

    weights = np.array([1 / n_models] * n_models, dtype=float)
    ensemble_sizes = allocate_ensemble(C.ENSEMBLE_SIZE, weights)
    ensemble_indices = [np.arange(start, start + size).tolist()
                        for start, size in zip(np.cumsum([0] + ensemble_sizes[:-1]), ensemble_sizes)]
    S0_ens = np.zeros(C.ENSEMBLE_SIZE, dtype=int)
    for m in range(n_models):
        S0_ens[ensemble_indices[m]] = m
    ens = ics[np.random.randint(n_ics, size=C.ENSEMBLE_SIZE)]

    # each member keeps its forecast model: no switching
    model = L63RegimeModel(models, np.eye(n_models), np.array([1e-6] * n_models), C.SIGMA_X, C.SIGMA_Y, C.SIGMA_Z)
    for iassim in range(START, nobstime):
        if method == 'sm':
            prior_mean_m = np.mean(ens, axis=0)
            ens_m = prior_mean_m + (ens - prior_mean_m) * inflation_value
            prior_mean[iassim] = prior_mean_m
            ens_m = eakf(C.ENSEMBLE_SIZE, nobs, ens_m, Hk, obs_error_var, 1, CMat, obs[iassim])
            ens[ensemble_indices[0]] = ens_m
            analy_mean[iassim] = np.mean(ens_m, axis=0)
            analy_spread[iassim] = np.std(ens_m, axis=0, ddof=1)
        else:
            for m in range(n_models):
                idx = ensemble_indices[m]
                ens_m = ens[idx]
                mean_m = np.mean(ens_m, axis=0, keepdims=True)
                ens[idx] = mean_m + (ens_m - mean_m) * inflation_value
            prior_mean[iassim] = np.mean(ens, axis=0)
            # forecasts of the other models as pseudo-observations, then the real observation
            ens_0 = ens[ensemble_indices[0]]
            for m in range(1, n_models):
                obs_m = (Hk @ ens[ensemble_indices[m]].T).T
                ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, np.var(obs_m, axis=0, ddof=1), 1, CMat,
                             np.mean(obs_m, axis=0))
            ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, obs_error_var, 1, CMat, obs[iassim])
            analy_mean[iassim] = np.mean(ens_0, axis=0)
            analy_spread[iassim] = np.std(ens_0, axis=0, ddof=1)
            for m in range(n_models):
                ens[ensemble_indices[m]] = ens_0 if ensemble_sizes[m] == ensemble_sizes[0] else ens_0[:ensemble_sizes[m]]

        if iassim < nobstime - 1:
            x1, y1, z1, S1 = model.ensemble_forecast(obs_freq_timestep, C.DT, ens[:, 0], ens[:, 1], ens[:, 2],
                                                     S0_ens, C.ENSEMBLE_SIZE)
            ens[:, 0], ens[:, 1], ens[:, 2] = x1[:, -1], y1[:, -1], z1[:, -1]
            S0_ens = S1[:, -1]
    return dict(analy_mean=analy_mean, forecast_mean=prior_mean, analy_spread=analy_spread)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['sm', 'stdmm'])
    ap.add_argument('--case', required=True, choices=list(C.CASES))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    a = ap.parse_args()
    for seed in a.seeds:
        fout = os.path.join(C.RUNS, f'{a.method}_{a.case}_seed{seed}.npz')
        if os.path.exists(fout):          # finished runs are skipped
            continue
        np.savez(fout, **run(a.method, a.case, seed))
        print(fout)
