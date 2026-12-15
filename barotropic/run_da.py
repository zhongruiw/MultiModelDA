"""
Data assimilation for the topographic barotropic model. Only the mean flow U is observed.

  sm        SM-EnKF with the global LSTM surrogate
  stdmm     StdMM-EnKF with the two regime LSTM surrogates
  gm        GM-EnKF: Gaussian-mixture recursion p^f_n = p^a_{n-1} with fixed equal sub-ensembles
  rigm      RIGM-EnKF with the two regime LSTM surrogates; the clustering window uses the new
            observation of U and the most recent analyses of the unobserved w and T
  rigm_lag  the same with the clustering window ending at cycle n-1 (no use of v_n)

For rigm the one-cycle forecast used for the forecast error is launched from each analysis with
the prior weight of the window that ends at that analysis. It is a side computation: the random
streams are restored, so the filter itself is unchanged.

In the analysis-step reallocation of this experiment, a member that moves to another model is
redrawn from a Gaussian with the analysis mean and the per-variable spread of the receiving
component. The sub-ensemble of the less likely model is often very small here, and this draw is
more robust for it than resampling from its few members.

Writes data/barotropic/runs/<method>[_slsqp]_seed<k>.npz.

Usage
  python run_da.py --method rigm --seeds 0 1 2 3 4 5 6 7 8 9
  python run_da.py --method rigm --generator slsqp --seeds 0     # unpenalized generator (Appendix H)
"""
import argparse
import os
import pickle
import time

import numpy as np
import torch

import config as C
from core.cluster import FCMEntropy, zero_crossing_rate
from core.enkf import construct_GC, eakf
from core.ensemble import allocate_ensemble_round, reallocate_ens, switching_generator
from topobaro_model import AutoRegressiveLSTMModel, LSTMModel

RIGM = ('rigm', 'rigm_lag')
_CACHE = {}


def setup(device):
    """Data, clustering model and surrogates (loaded once per process)."""
    if _CACHE:
        return _CACHE
    truth_full, obs_full = C.load_data()
    with open(os.path.join(C.DATA, 'fcm_model.pkl'), 'rb') as f:
        fcm = pickle.load(f)
    cluster_model = FCMEntropy(**fcm['config'])
    cluster_model.centers = fcm['centers']
    cluster_model.weights = fcm['weights']

    def load(name):
        m = LSTMModel(C.NX, 64, C.NX).to(device)
        m.load_state_dict(torch.load(os.path.join(C.DATA, name), map_location=device))
        m.eval()
        return m

    _CACHE.update(truth_full=truth_full, obs_full=obs_full, cluster_model=cluster_model, scaler=fcm['scaler'],
                  regime_models=[load('lstm_regime0.pt'), load('lstm_regime1.pt')], global_model=[load('lstm_global.pt')])
    return _CACHE


def mode1(x, Nk=C.NK):
    """Real part of the first Fourier mode of grid values x (..., Nk)."""
    return (np.fft.fft(x, axis=-1) / Nk)[..., 1].real


def regime_features(am, rows, Nk):
    """Window mean of U and zero-crossing rates of the first Fourier mode of w and T, from the rows
    `rows` of the point-estimate history `am`."""
    return [np.mean(am[rows, 0]),
            zero_crossing_rate(mode1(am[rows, 1:Nk + 1], Nk)[None, :])[0],
            zero_crossing_rate(mode1(am[rows, Nk + 1:], Nk)[None, :])[0]]


def regime_features_obs(am, U_obs_next, iassim, L, Nk):
    """Features for the prior weight of cycle iassim+1. U: the L-1 analyses up to cycle iassim and
    the new observation of U. w, T (unobserved): the L most recent analyses, up to cycle iassim."""
    U_win = np.append(am[iassim - L + 2:iassim + 1, 0], U_obs_next)
    rows = slice(max(iassim - L + 1, 0), iassim + 1)
    return [np.mean(U_win),
            zero_crossing_rate(mode1(am[rows, 1:Nk + 1], Nk)[None, :])[0],
            zero_crossing_rate(mode1(am[rows, Nk + 1:], Nk)[None, :])[0]]


def run(method, seed, generator='minjump', device='cpu'):
    inflation_value = C.INFLATION[method]
    np.random.seed(seed)
    torch.manual_seed(seed)
    S = setup(device)
    truth_full, obs_full = S['truth_full'], S['obs_full']
    cluster_model, scaler = S['cluster_model'], S['scaler']
    L = C.L_WINDOW

    obs = obs_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE, 0][:, None]
    models = S['global_model'] if method == 'sm' else S['regime_models']
    n_models = len(models)
    dt = 1e-1                       # step of the surrogates: one step per observation interval
    Nx, Nk = C.NX, C.NK
    mlocs = np.array([ix for ix in range(Nx)])
    nmod = mlocs.shape[0]

    obs_error_var = C.SIGMA_OBS ** 2
    dt_obs = C.DT_OBS
    obs_freq_timestep = int(dt_obs / dt)
    ylocs = np.array([0])
    nobs = ylocs.shape[0]
    nobstime = obs.shape[0]
    R = np.eye(nobs) * obs_error_var
    Hk = np.zeros((nobs, nmod))
    for iobs in range(nobs):
        Hk[iobs, ylocs[iobs]] = 1.0

    ensemble_size = C.ENSEMBLE_SIZE
    localize = 0                    # no localization
    CMat = construct_GC(1, mlocs, ylocs)

    ics = truth_full[:C.TRAIN_SIZE]
    n_ics = ics.shape[0]
    weights = np.array([1 / n_models] * n_models, dtype=float)
    ensemble_sizes = allocate_ensemble_round(ensemble_size, weights)
    ensemble_indices = [np.arange(start, start + size).tolist()
                        for start, size in zip(np.cumsum([0] + ensemble_sizes[:-1]), ensemble_sizes)]
    S0_ens = np.zeros(ensemble_size, dtype=int)
    for m in range(n_models):
        S0_ens[ensemble_indices[m]] = m
    ens = ics[np.random.randint(n_ics, size=ensemble_size)]

    # ------------------------------------------------------------------ StdMM-EnKF
    if method == 'stdmm':
        prior_mean = np.zeros((nobstime, nmod))
        analy_mean = np.zeros((nobstime, nmod))
        analy_spread = np.zeros((nobstime, nmod))
        for iassim in range(L - 2, nobstime):
            prior_mean[iassim, :] = np.mean(ens, axis=0)
            # forecasts of the other models as pseudo-observations, then the real observation
            ens_0 = ens[ensemble_indices[0]]
            for m in range(1, n_models):
                prior_mean_0 = np.mean(ens_0, axis=0)
                ens_0 = prior_mean_0 + (ens_0 - prior_mean_0) * inflation_value
                obs_m = ens[ensemble_indices[m]]
                obs_mean_m = np.mean(obs_m, axis=0)
                obs_var_m = np.var(obs_m, axis=0, ddof=1)
                ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, obs_var_m, localize, CMat, obs_mean_m)
            prior_mean_0 = np.mean(ens_0, axis=0)
            ens_0 = prior_mean_0 + (ens_0 - prior_mean_0) * inflation_value
            ens_0 = eakf(ensemble_sizes[0], nobs, ens_0, Hk, obs_error_var, localize, CMat, obs[iassim])
            analy_mean[iassim, :] = np.mean(ens_0, axis=0)
            analy_spread[iassim, :] = np.std(ens_0, axis=0, ddof=1)
            # all models restart from the same analysis ensemble
            for m in range(n_models):
                ens[ensemble_indices[m]] = ens_0
            if iassim < nobstime - 1:
                model = AutoRegressiveLSTMModel(models, np.eye(n_models), np.array([1e-6] * n_models), device)
                ens_seq = torch.tensor(ens[:, None, :], dtype=torch.float32, device=device)
                X_ens, S1_ens = model.ensemble_forecast(obs_freq_timestep, dt, ens_seq, S0_ens, ensemble_size)
                ens = X_ens[:, -1]
                S0_ens = S1_ens[:, -1]
            if not np.all(np.isfinite(ens)):
                break
        return dict(analy_mean=analy_mean.astype(np.float32), forecast_mean=prior_mean.astype(np.float32),
                    analy_spread=analy_spread.astype(np.float32))

    # ------------------------------------------------- SM-EnKF and the mixture filters
    prior_mean_model = np.zeros((nobstime, nmod, n_models))
    analy_mean_model = np.zeros((nobstime, nmod, n_models))
    prior_spread_model = np.zeros((nobstime, nmod, n_models))
    analy_spread_model = np.zeros((nobstime, nmod, n_models))
    prior_mean_mixture = np.zeros((nobstime, nmod))
    analy_mean_mixture = np.zeros((nobstime, nmod))
    strict_fc = np.full((nobstime, nmod), np.nan)
    prior_weights = np.zeros((nobstime, n_models))
    posterior_weights = np.zeros((nobstime, n_models))
    log_ratio = np.zeros(nobstime)
    n_switch = np.zeros(nobstime)
    logw_carry = np.log(weights)        # exact log-weights (gm only)

    for iassim in range(L - 2, nobstime):
        # prior weights and their logarithm
        if method == 'gm':
            pw = np.exp(logw_carry - np.max(logw_carry))
            prior_weights[iassim] = pw / pw.sum()
            logw = logw_carry - np.max(logw_carry)
        elif method in RIGM:
            pwt = np.array(weights, dtype=float)
            pwt[np.array(ensemble_sizes) == 0] = 0.0     # a model without members has no weight
            prior_weights[iassim] = pwt / pwt.sum()
            logw = np.log(prior_weights[iassim] + 1e-30)
        else:
            prior_weights[iassim] = weights

        for m in range(n_models):
            if ensemble_sizes[m] <= 1 and method in RIGM:
                logw[m] = -np.inf                         # posterior weight equal to zero
            if ensemble_sizes[m] == 0:
                continue
            if ensemble_sizes[m] == 1:                    # a single member is not updated
                ens_m = ens[ensemble_indices[m]]
                prior_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                prior_spread_model[iassim, :, m] = prior_spread_model[iassim - 1, :, m]
                analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
                analy_spread_model[iassim, :, m] = analy_spread_model[iassim - 1, :, m]
                continue
            ens_m = ens[ensemble_indices[m]]
            prior_mean_m = np.mean(ens_m, axis=0)
            ens_m = prior_mean_m + (ens_m - prior_mean_m) * inflation_value

            # log-likelihood of the observation under component m
            if method != 'sm':
                obs_inc = obs[iassim] - Hk @ prior_mean_m
                cov = Hk @ np.cov(ens_m.T) @ Hk.T + R
                sign, logdet = np.linalg.slogdet(cov)
                if sign <= 0:
                    raise ValueError('innovation covariance is not positive definite')
                if method == 'gm':
                    logw[m] += -0.5 * (obs_inc @ np.linalg.solve(cov, obs_inc) + nobs * np.log(2 * np.pi) + logdet)
                else:
                    logw[m] += -0.5 * (obs_inc @ np.linalg.solve(cov, obs_inc)
                                       + obs_inc.shape[0] * np.log(2 * np.pi) + logdet)

            # EAKF update of the sub-ensemble
            prior_mean_model[iassim, :, m] = prior_mean_m
            prior_spread_model[iassim, :, m] = np.std(ens_m, axis=0, ddof=1)
            ens_m = eakf(ensemble_sizes[m], nobs, ens_m, Hk, obs_error_var, localize, CMat, obs[iassim])
            ens[ensemble_indices[m]] = ens_m
            analy_mean_model[iassim, :, m] = np.mean(ens_m, axis=0)
            analy_spread_model[iassim, :, m] = np.std(ens_m, axis=0, ddof=1)

        # posterior weights
        if method == 'gm':
            logw_carry = logw - np.max(logw)
            log_ratio[iassim] = logw[1] - logw[0]
            weights = np.exp(logw_carry)
        elif method in RIGM:
            weights = np.exp(logw - np.max(logw))
        weights = weights / np.sum(weights)
        posterior_weights[iassim] = weights

        # mean of the Gaussian mixture
        prior_mean_mixture[iassim] = np.sum(prior_weights[iassim] * prior_mean_model[iassim], axis=1)
        analy_mean_mixture[iassim] = np.sum(weights * analy_mean_model[iassim], axis=1)
        if not np.all(np.isfinite(analy_mean_mixture[iassim])):
            print(f'  seed {seed}: non-finite analysis at cycle {iassim}, sub-ensemble sizes {list(ensemble_sizes)}', flush=True)
            break

        if method in RIGM:
            # analysis-step reallocation: sizes from the posterior weights, greedy transfer, and a new
            # sample for each moved member from the Gaussian of the receiving component
            ensemble_sizes = allocate_ensemble_round(ensemble_size, weights)
            ensemble_indices_new = reallocate_ens(ensemble_indices, ensemble_sizes)
            for m in range(n_models):
                S0_ens[ensemble_indices_new[m]] = m
                add_indices_m = [x for x in ensemble_indices_new[m] if x not in set(ensemble_indices[m])]
                ens[add_indices_m] = analy_mean_model[iassim, :, m] + analy_spread_model[iassim, :, m] * np.random.randn(len(add_indices_m), nmod)
            ensemble_indices = ensemble_indices_new

        if iassim < nobstime - 1:
            # prior weights of the next cycle from the regime membership of the clustering window
            if method == 'rigm':
                features = regime_features_obs(analy_mean_mixture, obs[iassim + 1, 0], iassim, L, Nk)
                weights = cluster_model.predict(scaler.transform(np.array(features)[None, :]))[0, :]
            elif method == 'rigm_lag':
                features = regime_features(analy_mean_mixture, slice(max(iassim - L + 1, 0), iassim + 1), Nk)
                weights = cluster_model.predict(scaler.transform(np.array(features)[None, :]))[0, :]

            if method in RIGM:
                holding_parameters, routing_matrix, _ = switching_generator(
                    posterior_weights[iassim], weights, dt_obs, dt, obs_freq_timestep, generator, clip=False)
            else:
                routing_matrix = np.eye(n_models)                 # no model switching in the forecast
                holding_parameters = np.array([1e-6] * n_models)
            if method == 'rigm':
                # one-cycle forecast for the forecast error: prior weight from the window of analyses
                # ending at cycle iassim; side computation, random streams restored
                st_np, st_t = np.random.get_state(), torch.get_rng_state()
                f_s = regime_features(analy_mean_mixture, slice(max(iassim - L + 1, 0), iassim + 1), Nk)
                w_s = cluster_model.predict(scaler.transform(np.array(f_s)[None, :]))[0, :]
                h_s, R_s, _ = switching_generator(posterior_weights[iassim], w_s, dt_obs, dt, obs_freq_timestep, generator, clip=False)
                model_s = AutoRegressiveLSTMModel(models, R_s, h_s, device)
                seq_s = torch.tensor(ens[:, None, :], dtype=torch.float32, device=device)
                X_s, S_s = model_s.ensemble_forecast(obs_freq_timestep, dt, seq_s, S0_ens.copy(), ensemble_size)
                x_s, s_s = np.asarray(X_s[:, -1], dtype=float), np.asarray(S_s[:, -1])
                fm, wsum = np.zeros(nmod), 0.0
                for m in range(n_models):
                    if np.any(s_s == m):
                        fm += w_s[m] * x_s[s_s == m].mean(axis=0)
                        wsum += w_s[m]
                strict_fc[iassim + 1] = fm / wsum
                np.random.set_state(st_np)
                torch.set_rng_state(st_t)
            model = AutoRegressiveLSTMModel(models, routing_matrix, holding_parameters, device)
            ens_seq = torch.tensor(ens[:, None, :], dtype=torch.float32, device=device)
            X_ens, S1_ens = model.ensemble_forecast(obs_freq_timestep, dt, ens_seq, S0_ens, ensemble_size)
            ens = X_ens[:, -1]
            n_switch[iassim + 1] = np.sum(S1_ens[:, -1] != S0_ens)
            S0_ens = S1_ens[:, -1]
            if method in RIGM:
                ensemble_sizes = [np.sum(S0_ens == m) for m in range(n_models)]
                ensemble_indices = [np.where(S0_ens == m)[0].tolist() for m in range(n_models)]

    # spread of the Gaussian mixture: sqrt(sum_m p_m (s_m^2 + (mu_m - mu)^2))
    var = np.sum(posterior_weights[:, None, :] * (analy_spread_model ** 2
                                                  + (analy_mean_model - analy_mean_mixture[:, :, None]) ** 2), axis=2)
    out = dict(analy_mean=analy_mean_mixture.astype(np.float32), prior_mean=prior_mean_mixture.astype(np.float32),
               forecast_mean=(strict_fc if method == 'rigm' else prior_mean_mixture).astype(np.float32),
               analy_spread=np.sqrt(var).astype(np.float32), analy_mean_model=analy_mean_model.astype(np.float32),
               analy_spread_model=analy_spread_model.astype(np.float32), prior_weights=prior_weights,
               posterior_weights=posterior_weights, n_switch=n_switch)
    if method == 'gm':
        out['log_ratio'] = log_ratio
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=list(C.INFLATION))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--generator', default='minjump', choices=['minjump', 'slsqp'],
                    help='generator of the forecast-step switching of RIGM-EnKF: minimum-jump closed form '
                         '(default) or the solution of the unpenalized problem')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    tag = a.method + ('_slsqp' if a.generator == 'slsqp' else '')
    for seed in a.seeds:
        f = os.path.join(C.RUNS, f'{tag}_seed{seed}.npz')
        if os.path.exists(f):          # finished runs are skipped
            continue
        t0 = time.time()
        np.savez(f, **run(a.method, seed, a.generator, a.device))
        print(f'{f} ({(time.time() - t0) / 60:.1f} min)', flush=True)
