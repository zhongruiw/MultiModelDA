"""
Gaussian-mixture multi-model filters for the Lorenz-63 experiment.

  rigm      RIGM-EnKF: the prior model weight of cycle n is p^f_n = sum_r p(m | r) p(r | window),
            with the regime membership from fuzzy C-means on a window that ends at the new
            observation v_n; sub-ensemble sizes follow the weights (forecast-step switching by a
            continuous-time Markov chain, analysis-step reallocation)
  rigm_lag  the same with the clustering window ending at cycle n-1 (no use of v_n)
  gm        GM-EnKF: classical Gaussian-mixture recursion, p^f_n = p^a_{n-1}, with fixed equal
            sub-ensembles; the log-weights are carried exactly

For rigm the one-cycle forecast used for the forecast error is launched from each analysis with
the prior weight of the window that ends at that analysis (nothing of the next observation is
used). It is a side computation: the random stream is restored, so the filter itself is unchanged.

Writes data/lorenz63/runs/<rule>_<case>[_nu<value>][_slsqp]_seed<k>.npz.

Usage
  python run_mixture.py --rule rigm --case full --seeds 0 1 2 3 4 5 6 7 8 9
  python run_mixture.py --rule rigm --case partial_me --nu 0        # skill-penalty sensitivity
  python run_mixture.py --rule rigm --case full --generator slsqp   # unpenalized generator (Appendix H)
"""
import argparse
import os
import pickle

import numpy as np

import config as C
from core.cluster import FCMEntropy
from core.enkf import construct_GC, eakf
from core.ensemble import (allocate_ensemble, bootstrap_spawn, lowrank_gaussian_spawn, markov_generator,
                           min_jump_generator, reallocate_ens)
from l63_model import L63RegimeModel


def regime_features(case, am, last, L):
    """Projected-embedding features from the point-estimate history `am`
    (rows = cycles), using the length-L window ending at row index `last`."""
    lo = last - L + 1
    z_mean = np.mean(am[lo:last + 1, 2])
    dz = np.mean(np.abs(am[lo + 1:last + 1, 2] - am[lo:last, 2]))
    if case == 'full':
        return [z_mean, dz]
    dx = np.mean(np.abs(am[lo + 1:last + 1, 0] - am[lo:last, 0]))
    x_std = np.std(am[lo:last + 1, 0], ddof=0)
    return [z_mean, dx, dz, x_std]


def run(case, rule, seed, nu=None, generator='minjump', verbose=False):
    cfg = C.CASES[case]
    obs_vars, model_error = cfg['obs_vars'], cfg['model_error']
    inflation_value, localization_value = C.FILTER['gm' if rule == 'gm' else 'rigm'][case]
    np.random.seed(seed)

    truth_full, obs_full, S_obs_full = C.load_data()
    train_size, test_size = C.TRAIN_SIZE, C.TEST_SIZE

    with open(os.path.join(C.DATA, cfg['fcm']), 'rb') as f:
        cluster_file = pickle.load(f)
    cluster_model = FCMEntropy(**cluster_file['config'])
    cluster_model.centers = cluster_file['centers']
    cluster_model.weights = cluster_file['weights']
    cluster_scaler = cluster_file['scaler']
    L = cluster_file['t_window']

    truth = truth_full[train_size:train_size + test_size]
    obs = obs_full[train_size:train_size + test_size][:, obs_vars]
    S_obs = S_obs_full[train_size:train_size + test_size]
    nobstime, nmod = truth.shape

    sigma_x, sigma_y, sigma_z, sigma_obs = C.SIGMA_X, C.SIGMA_Y, C.SIGMA_Z, C.SIGMA_OBS
    models = C.BIASED if model_error else C.EXACT
    n_models = len(models)
    dt = C.DT
    mlocs = np.arange(nmod)
    weight_matrix = None
    if model_error:
        with open(os.path.join(C.DATA, 'model_skill.pkl'), 'rb') as f:
            res = pickle.load(f)['results_eval_by_regime']
        weight_matrix = res['weights_kl']       # model skill weights p(m | r), penalty nu = 2
        if nu is not None:                      # skill-penalty sensitivity: exp(-nu * KL)
            sc = np.exp(-nu * res['kl'])
            weight_matrix = sc / sc.sum(axis=0, keepdims=True)

    obs_error_var = sigma_obs ** 2
    dt_obs = C.DT_OBS
    obs_freq_timestep = int(round(dt_obs / dt))
    ylocs = np.array(obs_vars)
    nobs = ylocs.shape[0]
    R = np.eye(nobs) * obs_error_var
    Hk = np.zeros((nobs, nmod))
    for iobs in range(nobs):
        Hk[iobs, ylocs[iobs]] = 1.0
    ensemble_size = C.ENSEMBLE_SIZE
    ics = truth_full[:train_size]
    n_ics = ics.shape[0]
    CMat = construct_GC(localization_value, mlocs, ylocs)

    prior_mean_model = np.zeros((nobstime, nmod, n_models))
    analy_mean_model = np.zeros((nobstime, nmod, n_models))
    prior_spread_model = np.zeros((nobstime, nmod, n_models))
    analy_spread_model = np.zeros((nobstime, nmod, n_models))
    prior_mean_mixture = np.zeros((nobstime, nmod))
    analy_mean_mixture = np.zeros((nobstime, nmod))
    analy_spread_mixture = np.zeros((nobstime, nmod))
    strict_forecast_mixture = np.full((nobstime, nmod), np.nan)
    prior_weights = np.zeros((nobstime, n_models))
    posterior_weights = np.zeros((nobstime, n_models))
    regime_weights = np.zeros((nobstime, cluster_file['n_cluster']))
    n_switch = np.zeros(nobstime)          # members that changed model during the forecast
    log_ratio = np.zeros(nobstime)         # exact log(p^a_2 / p^a_1) (no underflow)
    feat_hist = analy_mean_mixture          # point-estimate history used for the regime features
    if case == 'full':
        prior_mean_mixture[:L - 1] = obs[:L - 1]
        analy_mean_mixture[:L - 1] = obs[:L - 1]
    else:
        prior_mean_mixture[:L - 1, 0] = obs[:L - 1, 0]
        analy_mean_mixture[:L - 1, 0] = obs[:L - 1, 0]
        prior_mean_mixture[:L - 1, 1:] = ics[np.random.randint(n_ics, size=L - 1), 1:]
        analy_mean_mixture[:L - 1, 1:] = prior_mean_mixture[:L - 1, 1:]

    weights = np.array([1 / n_models] * n_models, dtype=float)
    ensemble_sizes = allocate_ensemble(ensemble_size, weights)
    ensemble_indices = [np.arange(start, start + size).tolist()
                        for start, size in zip(np.cumsum([0] + ensemble_sizes[:-1]), ensemble_sizes)]
    S0_ens = np.zeros(ensemble_size, dtype=int)
    for m in range(n_models):
        S0_ens[ensemble_indices[m]] = m
    ens = ics[np.random.randint(n_ics, size=ensemble_size)]
    logw_carry = np.log(weights)            # exact log-weights (gm only)

    for iassim in range(L - 1, nobstime):
        if rule == 'gm':
            log_weights = logw_carry - np.max(logw_carry)
            pw = np.exp(log_weights)
            prior_weights[iassim] = pw / pw.sum()
        else:
            prior_weight = weights.copy()
            prior_weight[np.array(ensemble_sizes) == 0] = 0.0
            prior_weights[iassim] = prior_weight / prior_weight.sum()
            log_weights = np.log(prior_weights[iassim] + 1e-30)

        for m in range(n_models):
            if ensemble_sizes[m] == 0:
                log_weights[m] = -np.inf
            elif ensemble_sizes[m] == 1:
                ens_m = ens[ensemble_indices[m]]
                prior_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                prior_spread_model[iassim, :, m] = prior_spread_model[iassim - 1, :, m]
                analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                analy_spread_model[iassim, :, m] = analy_spread_model[iassim - 1, :, m]
                log_weights[m] = -np.inf
            else:
                ens_m = ens[ensemble_indices[m]]
                prior_mean_m = np.mean(ens_m, axis=0)
                ens_m = prior_mean_m + (ens_m - prior_mean_m) * inflation_value
                obs_inc = obs[iassim] - Hk @ prior_mean_m
                cov = Hk @ np.cov(ens_m.T) @ Hk.T + R
                sign, logdet = np.linalg.slogdet(cov)
                log_likelihood = -0.5 * (obs_inc @ np.linalg.solve(cov, obs_inc)
                                         + obs_inc.shape[0] * np.log(2 * np.pi) + logdet)
                log_weights[m] = log_weights[m] + log_likelihood
                prior_mean_model[iassim, :, m] = prior_mean_m
                prior_spread_model[iassim, :, m] = np.std(ens_m, axis=0, ddof=1)
                ens_m = eakf(ensemble_sizes[m], nobs, ens_m, Hk, obs_error_var, 1, CMat, obs[iassim])
                ens[ensemble_indices[m]] = ens_m
                analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                analy_spread_model[iassim, :, m] = np.std(ens_m, axis=0, ddof=1)

        logw_carry = log_weights - np.max(log_weights)
        log_ratio[iassim] = log_weights[1] - log_weights[0]
        weights = np.exp(logw_carry)
        weights = weights / np.sum(weights)
        posterior_weights[iassim] = weights
        prior_mean_mixture[iassim] = np.sum(prior_weights[iassim] * prior_mean_model[iassim], axis=1)
        analy_mean_mixture[iassim] = np.sum(weights * analy_mean_model[iassim], axis=1)
        analy_spread_mixture[iassim] = np.sqrt(np.sum(weights * (analy_spread_model[iassim] ** 2 + (
            analy_mean_model[iassim] - analy_mean_mixture[iassim][:, None]) ** 2), axis=1))

        if rule != 'gm':
            # analysis-step reallocation: greedy transfer, then new samples for the moved members
            ensemble_sizes = allocate_ensemble(ensemble_size, weights)
            ensemble_indices_new = reallocate_ens(ensemble_indices, ensemble_sizes)
            ens_old = ens.copy()
            for m in range(n_models):
                S0_ens[ensemble_indices_new[m]] = m
                add_indices_m = [x for x in ensemble_indices_new[m] if x not in set(ensemble_indices[m])]
                ens_m = ens_old[ensemble_indices[m]]
                if len(add_indices_m) > 0:
                    if ens_m.shape[0] >= 20:
                        ens[add_indices_m] = lowrank_gaussian_spawn(ens_m.T, len(add_indices_m), ridge=1e-6).T
                    elif ens_m.shape[0] >= 2:
                        ens[add_indices_m] = bootstrap_spawn(ens_m, len(add_indices_m),
                                                             jitter=1e-3 * np.nanstd(ens_m, axis=0).mean())
                    elif ens_m.shape[0] == 1:
                        jitter = 1e-3 * max(np.nanstd(ens, axis=0).mean(), 1e-6)
                        ens[add_indices_m] = ens_m[0] + jitter * np.random.randn(len(add_indices_m), nmod)
            ensemble_indices = ensemble_indices_new

        if iassim < nobstime - 1:
            if rule == 'gm':
                holding_parameters = np.zeros(n_models)
                routing_matrix = np.eye(n_models)
            else:
                if rule == 'rigm':
                    # window ending at cycle n+1: latest observation (+ zero-order hold for unobserved)
                    if case == 'full':
                        feat_hist[iassim + 1] = obs[iassim + 1]
                    else:
                        feat_hist[iassim + 1, 0] = obs[iassim + 1, 0]
                        feat_hist[iassim + 1, 1:] = feat_hist[iassim, 1:]
                    feats = regime_features(case, feat_hist, iassim + 1, L)
                elif rule == 'rigm_lag':
                    # strictly causal: window ending at the cycle-n analysis
                    feats = regime_features(case, feat_hist, iassim, L)
                regime_weight = cluster_model.predict(cluster_scaler.transform(np.array(feats)[None, :]))[0, :]
                regime_weights[iassim + 1] = regime_weight
                if model_error:
                    weights = weight_matrix @ regime_weight
                    weights = np.clip(weights, 0.0, None)
                    weights = weights / weights.sum()
                else:
                    weights = regime_weight
                if generator == 'minjump':
                    holding_parameters, routing_matrix = min_jump_generator(posterior_weights[iassim], weights, dt_obs)
                else:
                    _, holding_parameters, routing_matrix = markov_generator(posterior_weights[iassim], weights, dt_obs)
            if rule == 'rigm':
                # one-cycle forecast for the forecast error: launched from this analysis with the prior
                # weight of the window ending at the cycle-n analysis, so nothing of v_{n+1} is used
                rng_state = np.random.get_state()
                rw_s = cluster_model.predict(cluster_scaler.transform(
                    np.array(regime_features(case, feat_hist, iassim, L))[None, :]))[0, :]
                if model_error:
                    w_s = np.clip(weight_matrix @ rw_s, 0.0, None)
                    w_s = w_s / w_s.sum()
                else:
                    w_s = rw_s
                pa = posterior_weights[iassim]
                if generator == 'minjump':
                    hold_s, rout_s = min_jump_generator(pa, w_s, dt_obs)
                else:
                    _, hold_s, rout_s = markov_generator(pa, w_s, dt_obs)
                model_s = L63RegimeModel(models, rout_s, hold_s, sigma_x, sigma_y, sigma_z)
                xs, ys, zs, Ss = model_s.ensemble_forecast(obs_freq_timestep, dt, ens[:, 0].copy(), ens[:, 1].copy(),
                                                           ens[:, 2].copy(), S0_ens.copy(), ensemble_size)
                es, Se = np.stack([xs[:, -1], ys[:, -1], zs[:, -1]], axis=1), Ss[:, -1]
                fm, wsum = np.zeros(nmod), 0.0
                for m in range(n_models):
                    if np.any(Se == m):
                        fm += w_s[m] * es[Se == m].mean(axis=0)
                        wsum += w_s[m]
                strict_forecast_mixture[iassim + 1] = fm / wsum
                np.random.set_state(rng_state)
            model = L63RegimeModel(models, routing_matrix, holding_parameters, sigma_x, sigma_y, sigma_z)
            x1, y1, z1, S1 = model.ensemble_forecast(obs_freq_timestep, dt, ens[:, 0], ens[:, 1], ens[:, 2],
                                                     S0_ens, ensemble_size)
            ens[:, 0], ens[:, 1], ens[:, 2] = x1[:, -1], y1[:, -1], z1[:, -1]
            n_switch[iassim + 1] = np.sum(np.abs(np.diff(S1, axis=1)) > 0)
            S0_ens = S1[:, -1]
            ensemble_sizes = [np.sum(S0_ens == m) for m in range(n_models)]
            ensemble_indices = [np.where(S0_ens == m)[0].tolist() for m in range(n_models)]

    forecast_mean = strict_forecast_mixture if rule == 'rigm' else prior_mean_mixture
    if verbose:
        sig = truth_full.std(axis=0)
        rrmse = np.sqrt(np.mean(((analy_mean_mixture - truth)[C.SPINUP:] / sig) ** 2))
        print(f'{rule:8s} {case:10s} seed {seed}: analysis rRMSE {rrmse:.4f}')
    return dict(analy_mean=analy_mean_mixture, prior_mean=prior_mean_mixture, forecast_mean=forecast_mean,
                analy_spread=analy_spread_mixture, prior_weights=prior_weights, posterior_weights=posterior_weights,
                regime_weights=regime_weights, n_switch=n_switch, log_ratio=log_ratio)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule', required=True, choices=['rigm', 'rigm_lag', 'gm'])
    ap.add_argument('--case', required=True, choices=list(C.CASES))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--nu', type=float, default=None, help='skill penalty of the model skill weights (partial_me only; default 2)')
    ap.add_argument('--generator', default='minjump', choices=['minjump', 'slsqp'],
                    help='generator of the forecast-step switching: minimum-jump closed form (default) or the '
                         'solution of the unpenalized problem by sequential least-squares programming')
    a = ap.parse_args()
    tag = f'{a.rule}_{a.case}' + (f'_nu{a.nu:g}' if a.nu is not None else '') + ('_slsqp' if a.generator == 'slsqp' else '')
    for seed in a.seeds:
        fout = os.path.join(C.RUNS, f'{tag}_seed{seed}.npz')
        if os.path.exists(fout):          # finished runs are skipped
            continue
        np.savez(fout, **run(a.case, a.rule, seed, nu=a.nu, generator=a.generator, verbose=True))
