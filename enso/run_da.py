"""
Data assimilation for the ENSO experiment: monthly assimilation of noisy SSTA observations into the
(SSTA, SSHA) field of the equatorial Pacific, with neural-network surrogates trained on CMIP6.

  sm     SM-EnKF with one surrogate (--model GFDL or UKESM)
  stdmm  StdMM-EnKF with the two surrogates
  gm     GM-EnKF: Gaussian-mixture recursion p^f_n = p^a_{n-1} with fixed equal sub-ensembles
  rigm   RIGM-EnKF: prior weights from the model skill weights and the regime membership of the
         SSTA window (the L-1 most recent analyses and the new observation), tempered weight update,
         analysis-step reallocation and forecast-step switching

Variants of rigm (--variant)
  main   regime-dependent model skill weights (skill_weights.npz)
  const  one constant prior weight (skill_weights_const.npz)
  cv     skill weights cross-validated in time (skill_weights_cv.npz)

For rigm the one-month forecast used for the forecast error is launched from each analysis with the
prior weight of the window of the L most recent analyses (nothing of the next observation is
used). It is a side computation: the random stream is restored, so the filter itself is unchanged.

Writes data/enso/runs/<tag>_seed<k>.npz with tag = sm_GFDL, sm_UKESM, stdmm, gm, rigm, rigm_const,
rigm_cv, rigm_slsqp.

Usage
  python run_da.py --method sm --model GFDL --seeds 0 1 2 3 4 5 6 7 8 9
  python run_da.py --method rigm --seeds 0 1 2 3 4 5 6 7 8 9
  python run_da.py --method rigm --generator slsqp --seeds 0      # unpenalized generator (Appendix H)
"""
import argparse
import os
import pickle
import time

import numpy as np
import torch

import config as C
from core.cluster import FCMEntropy
from core.enkf import construct_GC, eakf
from core.ensemble import (allocate_ensemble, bootstrap_spawn, lowrank_gaussian_spawn, reallocate_ens,
                           switching_generator)
from enso_model import ChannelZScoreScaler, CNNLSTM1D

NSUB, DT = C.NSUB, C.DT
_CACHE = {}


def load_surrogate(key, Nx, device):
    if key in _CACHE:
        return _CACHE[key]
    model = CNNLSTM1D(in_channels=2, out_channels=2, latent_channels=40, hidden_channels=10, Nx=Nx,
                      latent_dim=20, lstm_hidden_dim=64, lstm_layers=1).to(device)
    scaler = ChannelZScoreScaler()
    ck = torch.load(os.path.join(C.DATA, f'surrogate_{key}.pt'), map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    scaler.load_state_dict(ck['scaler_state'])
    model.eval()
    _CACHE[key] = (model, scaler)
    return model, scaler


def load_cluster(path):
    with open(path, 'rb') as f:
        cf = pickle.load(f)
    cm = FCMEntropy(**cf['config'])
    cm.centers = cf['centers']
    cm.weights = cf['weights']
    return cm, cf['scaler'], cf['n_cluster'], cf['t_window']


def load_weights(name):
    """Model skill weights written by skill_weights.py: table (B, M, R) and block (T,), the row of
    the table used at each month (B = 1 unless the weights are cross-validated in time)."""
    z = np.load(os.path.join(C.DATA, name), allow_pickle=True)
    return dict(table=np.asarray(z['table'], dtype=float), block=np.asarray(z['block'], dtype=int),
                fcm=os.path.join(C.DATA, str(z['fcm'])), models=[str(k) for k in z['models']])


def step_batch(model, scaler, x, device):
    """One surrogate step for a batch x of shape (b, Nv, Nx)."""
    xn = scaler.transform(x.astype(np.float32)).astype(np.float32)
    y = model(torch.from_numpy(xn[:, None]).to(device)).cpu().numpy()
    return scaler.inverse(y)


def ens_forecast(models, scalers, routing, holding, x, S0, device):
    """One-month ensemble forecast. At each of the NSUB model steps a member leaves its model with
    probability holding * DT (destination drawn from the routing row) and is then advanced by the
    model it was in at the start of the step."""
    x = x.astype(np.float32).copy()
    S = np.asarray(S0).copy()
    nM = len(models)
    with torch.no_grad():
        for _ in range(NSUB):
            cur = S.copy()
            sw = np.random.rand(x.shape[0]) < holding[cur] * DT
            for i in np.where(sw)[0]:
                S[i] = np.random.choice(nM, p=routing[cur[i]])
            x_new = x.copy()
            for m in range(nM):
                idx = np.where(cur == m)[0]
                if idx.size:
                    x_new[idx] = step_batch(models[m], scalers[m], x[idx], device)
            x = x_new
    return x.astype(np.float64), S


def minjump_generator(pa, pf):
    """Minimum-jump generator for any number of models: only the models that must lose weight
    have an exit rate, and what they lose is routed to the models that must gain, in proportion
    to their deficits. The discrete chain (switch with probability h * DT at each of the NSUB
    model steps) retains exactly the fraction pf / pa of each losing model."""
    pa, pf = np.asarray(pa, dtype=float), np.asarray(pf, dtype=float)
    M = pa.size
    h, R = np.zeros(M), np.eye(M)
    deficit = np.clip(pf - pa, 0.0, None)
    if deficit.sum() <= 0:
        return h, R
    for i in range(M):
        if pa[i] > 0 and pf[i] < pa[i]:
            h[i] = (1.0 - (max(pf[i], 0.0) / pa[i]) ** (1.0 / NSUB)) / DT
            R[i] = deficit / deficit.sum()
    return h, R


def run(method, seed, keys, inflation, loc, tab=None, generator='minjump', temper=1.0, device='cpu'):
    np.random.seed(seed)
    torch.manual_seed(seed)
    truth, lon, _ = C.load_truth()
    Nt, Nv, Nx = truth.shape
    obs = truth[:, 0] + C.SIGMA_OBS * np.random.randn(*truth[:, 0].shape)      # SSTA observations
    cp_mask = (lon >= 160.0) & (lon < 210.0)
    ep_mask = (lon >= 210.0) & (lon <= 270.0)

    sur = [load_surrogate(k, Nx, device) for k in keys]
    models, scalers = [s[0] for s in sur], [s[1] for s in sur]
    n_models = len(models)
    infl = np.broadcast_to(np.asarray(inflation, dtype=float), (n_models,)).copy()
    mlocs = np.tile(np.arange(Nx), Nv)
    nmod = mlocs.shape[0]
    n_regimes, L = 1, 1
    if method == 'rigm':
        if tab['models'] != list(keys):
            raise ValueError(f"the skill weights are for {tab['models']}, the run is for {list(keys)}")
        cluster_model, cluster_scaler, n_regimes, L = load_cluster(tab['fcm'])

    nens = C.ENSEMBLE_SIZE
    obs_error_var = C.SIGMA_OBS ** 2
    ylocs = np.arange(Nx)
    nobs, nobstime = Nx, Nt
    R = np.eye(nobs) * obs_error_var
    Hk = np.zeros((nobs, nmod))
    Hk[np.arange(nobs), ylocs] = 1.0
    CMat = construct_GC(loc, mlocs, ylocs)

    regime_weights = np.zeros((nobstime, n_regimes))
    n_switch = np.zeros(nobstime)
    weights = np.array([1 / n_models] * n_models, dtype=float)
    ensemble_sizes = allocate_ensemble(nens, weights)
    ensemble_indices = [np.arange(s0, s0 + n).tolist()
                        for s0, n in zip(np.cumsum([0] + ensemble_sizes[:-1]), ensemble_sizes)]
    S0_ens = np.zeros(nens, dtype=int)
    for m in range(n_models):
        S0_ens[ensemble_indices[m]] = m
    ics = truth.reshape(Nt, -1)
    ens = ics[np.random.randint(Nt, size=nens)]
    eye_h, eye_R = np.array([1e-6] * n_models), np.eye(n_models)

    prior_mean_model = np.zeros((nobstime, nmod, n_models))
    analy_mean_model = np.zeros((nobstime, nmod, n_models))
    prior_mean_mixture = np.zeros((nobstime, nmod))
    analy_mean_mixture = np.zeros((nobstime, nmod))
    strict_fc = np.full((nobstime, nmod), np.nan)
    prior_weights = np.zeros((nobstime, n_models))
    posterior_weights = np.zeros((nobstime, n_models))
    prior_mean_mixture[:C.I_START, :Nx] = obs[:C.I_START]
    analy_mean_mixture[:C.I_START, :Nx] = obs[:C.I_START]
    logw_carry = np.log(weights)            # exact log-weights (gm only)

    for iassim in range(C.I_START, nobstime):
        if method == 'stdmm':
            for m in range(n_models):
                idx = ensemble_indices[m]
                mean_m = np.mean(ens[idx], axis=0, keepdims=True)
                ens[idx] = mean_m + (ens[idx] - mean_m) * infl[m]
            prior_mean_mixture[iassim] = np.mean(ens, axis=0)
            ens_0 = ens[ensemble_indices[0]]
            for m in range(1, n_models):          # forecasts of the other models as pseudo-observations
                obs_m = (Hk @ ens[ensemble_indices[m]].T).T
                ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, np.var(obs_m, axis=0, ddof=1), 1, CMat,
                             np.mean(obs_m, axis=0))
            ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, obs_error_var, 1, CMat, obs[iassim])
            analy_mean_mixture[iassim] = np.mean(ens_0, axis=0)
            for m in range(n_models):
                ens[ensemble_indices[m]] = ens_0[:ensemble_sizes[m]]
            posterior_weights[iassim] = prior_weights[iassim] = 1 / n_models
        else:
            if method == 'gm':
                log_weights = logw_carry - np.max(logw_carry)
                pw = np.exp(log_weights)
                prior_weights[iassim] = pw / pw.sum()
            else:
                pw = weights.copy()
                pw[np.array(ensemble_sizes) == 0] = 0.0      # a model without members has no weight
                prior_weights[iassim] = pw / pw.sum()
                log_weights = np.log(prior_weights[iassim] + 1e-30)
            for m in range(n_models):
                if ensemble_sizes[m] == 0:
                    log_weights[m] = -np.inf
                elif ensemble_sizes[m] == 1:        # a single member is not updated
                    ens_m = ens[ensemble_indices[m]]
                    prior_mean_model[iassim, :, m] = analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                    log_weights[m] = -np.inf
                else:
                    ens_m = ens[ensemble_indices[m]]
                    prior_mean_m = np.mean(ens_m, axis=0)
                    ens_m = prior_mean_m + (ens_m - prior_mean_m) * infl[m]
                    obs_inc = obs[iassim] - Hk @ prior_mean_m
                    cov = np.cov(ens_m[:, :nobs].T) + R
                    sign, logdet = np.linalg.slogdet(cov)
                    if sign <= 0:
                        raise ValueError('innovation covariance is not positive definite')
                    log_weights[m] += -0.5 * temper * (obs_inc @ np.linalg.solve(cov, obs_inc)
                                                       + nobs * np.log(2 * np.pi) + logdet)
                    prior_mean_model[iassim, :, m] = prior_mean_m
                    ens_m = eakf(ensemble_sizes[m], nobs, ens_m, Hk, obs_error_var, 1, CMat, obs[iassim])
                    ens[ensemble_indices[m]] = ens_m
                    analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
            weights = np.exp(log_weights - np.max(log_weights))
            weights = weights / np.sum(weights)
            posterior_weights[iassim] = weights
            if method == 'gm':
                logw_carry = log_weights - np.max(log_weights)
            prior_mean_mixture[iassim] = np.sum(prior_weights[iassim] * prior_mean_model[iassim], axis=1)
            analy_mean_mixture[iassim] = np.sum(weights * analy_mean_model[iassim], axis=1)

        if method == 'rigm':
            # analysis-step reallocation: sizes from the posterior weights, greedy transfer, then new
            # samples for the moved members from the receiving sub-ensemble
            ensemble_sizes = allocate_ensemble(nens, weights)
            ensemble_indices_new = reallocate_ens(ensemble_indices, ensemble_sizes)
            ens_old = ens.copy()
            for m in range(n_models):
                S0_ens[ensemble_indices_new[m]] = m
                old = set(ensemble_indices[m])
                add = [x for x in ensemble_indices_new[m] if x not in old]
                ens_m = ens_old[ensemble_indices[m]]
                if len(add) > 0:
                    if ens_m.shape[0] >= 20:
                        ens[add] = lowrank_gaussian_spawn(ens_m.T, len(add), ridge=1e-6).T
                    elif ens_m.shape[0] >= 2:
                        ens[add] = bootstrap_spawn(ens_m, len(add), jitter=1e-3 * np.nanstd(ens_m, axis=0).mean())
                    elif ens_m.shape[0] == 1:
                        jitter = 1e-3 * max(np.nanstd(ens, axis=0).mean(), 1e-6)
                        ens[add] = ens_m[0] + jitter * np.random.randn(len(add), nmod)
            ensemble_indices = ensemble_indices_new

        if iassim < nobstime - 1:
            h, Rt = eye_h, eye_R
            if method == 'rigm':
                # prior weights of the next cycle from the regime membership of the SSTA window:
                # the L-1 most recent analyses and the new observation
                w_ssta = np.concatenate((analy_mean_mixture[iassim + 1 - L + 1:iassim + 1, :Nx],
                                         obs[iassim + 1:iassim + 2]), axis=0)
                cp = np.mean(w_ssta[:, cp_mask], keepdims=True)
                ep = np.mean(w_ssta[:, ep_mask], keepdims=True)
                feat = cluster_scaler.transform(np.concatenate([cp, ep, ep - cp], axis=1))
                regime_weight = np.asarray(cluster_model.predict(feat))[0, :]
                regime_weights[iassim + 1] = regime_weight
                weights = np.clip(tab['table'][tab['block'][iassim + 1]] @ regime_weight, 0.0, None)
                weights = weights / weights.sum()
                if generator == 'minjump':
                    h, Rt = minjump_generator(posterior_weights[iassim], weights)
                else:
                    h, Rt, _ = switching_generator(posterior_weights[iassim], weights, 1, DT, NSUB, 'slsqp')
                # one-month forecast for the forecast error: prior weight from the L most recent
                # analyses; side computation, the random stream is restored afterwards
                rng_state = np.random.get_state()
                ws = analy_mean_mixture[iassim - L + 1:iassim + 1, :Nx]
                cps = np.mean(ws[:, cp_mask], keepdims=True)
                eps_ = np.mean(ws[:, ep_mask], keepdims=True)
                rw_s = np.asarray(cluster_model.predict(cluster_scaler.transform(
                    np.concatenate([cps, eps_, eps_ - cps], axis=1))))[0, :]
                w_s = np.clip(tab['table'][tab['block'][iassim + 1]] @ rw_s, 0.0, None)
                w_s = w_s / w_s.sum()
                h_s, R_s = minjump_generator(posterior_weights[iassim], w_s)
                xs, Ss = ens_forecast(models, scalers, R_s, np.asarray(h_s, dtype=float),
                                      ens.reshape(nens, Nv, Nx), S0_ens, device)
                xs = xs.reshape(nens, -1)
                fm, wsum = np.zeros(nmod), 0.0
                for m in range(n_models):
                    if np.any(Ss == m):
                        fm += w_s[m] * xs[Ss == m].mean(axis=0)
                        wsum += w_s[m]
                strict_fc[iassim + 1] = fm / wsum
                np.random.set_state(rng_state)
            x, S1 = ens_forecast(models, scalers, Rt, np.asarray(h, dtype=float),
                                 ens.reshape(nens, Nv, Nx), S0_ens, device)
            ens = x.reshape(nens, -1)
            n_switch[iassim + 1] = np.sum(S1 != S0_ens)
            S0_ens = S1
            if method == 'rigm':
                ensemble_sizes = [int(np.sum(S0_ens == m)) for m in range(n_models)]
                ensemble_indices = [np.where(S0_ens == m)[0].tolist() for m in range(n_models)]
        if not np.all(np.isfinite(ens)):
            raise FloatingPointError(f'non-finite ensemble at cycle {iassim}')

    shape = (nobstime, Nv, Nx)
    out = dict(analy_mean=analy_mean_mixture.reshape(shape).astype(np.float32),
               prior_mean=prior_mean_mixture.reshape(shape).astype(np.float32),
               forecast_mean=(strict_fc if method == 'rigm' else prior_mean_mixture).reshape(shape).astype(np.float32),
               prior_weights=prior_weights, posterior_weights=posterior_weights, n_switch=n_switch)
    if method == 'rigm':
        out['regime_weights'] = regime_weights
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['sm', 'stdmm', 'gm', 'rigm'])
    ap.add_argument('--model', choices=list(C.CMIP6), help='surrogate of the single-model filter')
    ap.add_argument('--variant', default='main', choices=['main', 'const', 'cv'], help='prior weights of rigm')
    ap.add_argument('--generator', default='minjump', choices=['minjump', 'slsqp'],
                    help='generator of the forecast-step switching of rigm: minimum-jump (default) or the '
                         'solution of the unpenalized problem')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    if a.method == 'sm':
        if not a.model:
            ap.error('--method sm needs --model')
        tag, keys = f'sm_{a.model}', [a.model]
        inflation, loc = C.FILTER[tag]
    else:
        keys = list(C.MODELS)
        tag = a.method + ('' if a.method != 'rigm' or a.variant == 'main' else '_' + a.variant)
        inflation, loc = C.FILTER['rigm_const' if tag == 'rigm_const' else a.method]
        tag += '_slsqp' if a.method == 'rigm' and a.generator == 'slsqp' else ''
    tab = None
    if a.method == 'rigm':
        tab = load_weights({'main': 'skill_weights.npz', 'const': 'skill_weights_const.npz', 'cv': 'skill_weights_cv.npz'}[a.variant])
    temper = C.TEMPER if a.method == 'rigm' else 1.0
    for seed in a.seeds:
        f = os.path.join(C.RUNS, f'{tag}_seed{seed}.npz')
        if os.path.exists(f):          # finished runs are skipped
            continue
        t0 = time.time()
        np.savez(f, **run(a.method, seed, keys, inflation, loc, tab=tab, generator=a.generator, temper=temper, device=a.device))
        print(f'{f} ({(time.time() - t0) / 60:.1f} min)', flush=True)
