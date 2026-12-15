"""
Figures of the Lorenz-63 experiment. Writes into figure/.

  truth       L63_truth.png                       the regime-switching trajectory and the two regimes
  clustering  L63_clustering.png                  (a) clustering accuracy against the window length for
                                                  delay embedding and for the projected embedding;
                                                  (b) memberships with and without feature selection
  skill       L63_ModelEval_Histogram_Comparison.png   forecast distributions of the two models with
                                                  parameter errors in each regime
  da          L63_DA_Compare_Series_<case>.png    truth and analyses of SM-EnKF, StdMM-EnKF and
                                                  RIGM-EnKF; the curves are seed 0, the boxes show the
                                                  correlation and the per-variable rRMSE as means over
                                                  all seeds
  lag         L63_weight_lag.png                  posterior model weights of GM-EnKF and RIGM-EnKF

Usage:  python figures.py [--only truth clustering skill da lag]
"""
import argparse
import glob
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.preprocessing import StandardScaler

import config as C
from core.cluster import FCMEntropy, reorder_clusters_by_centers
from core.plot import (plot_all_histograms_univar_from_hist_pervar, plot_L63_clustering,
                       plot_L63_da_series_comparison, plot_L63_regimes)
from l63_model import L63RegimeModel

truth_full, _, S_full = C.load_data()
TRAIN, TEST = C.TRAIN_SIZE, C.TEST_SIZE
truth, S = truth_full[TRAIN:TRAIN + TEST], S_full[TRAIN:TRAIN + TEST]
SIG = truth_full.std(axis=0)
dt_obs = C.DT_OBS


def fig_truth():
    np.random.seed(42)
    N = int(round(2e3 / C.DT))
    x0, y0, z0 = 1.50887, -1.531271, 25.46091
    model = L63RegimeModel(C.REGIMES, C.ROUTING, C.HOLDING, C.SIGMA_X, C.SIGMA_Y, C.SIGMA_Z)
    _, _, z_truth, S_truth = model.forecast(N - 1, C.DT, x0, y0, z0, 0)
    t = np.arange(N) * C.DT
    z_indep = []          # each regime alone, without switching
    for r in C.REGIMES:
        single = L63RegimeModel([r], np.array([[0.0]]), np.array([0.0]), C.SIGMA_X, C.SIGMA_Y, C.SIGMA_Z)
        z_indep.append(single.forecast(N - 1, C.DT, x0, y0, z0, 0)[2])
    plot_L63_regimes(t, z_truth, S_truth, C.REGIMES, C.DT, z_indep_list=z_indep, t_display_max=100, figsize=(8, 4.5))
    plt.savefig(os.path.join(C.FIG, 'L63_truth.png'), bbox_inches='tight', dpi=300)
    plt.close()


# ---------------------------------------------------------------- clustering
def delay_embedding(z, L):
    """(T,) -> (T-L+1, L), row t = [z_{t-L+1}, ..., z_t]."""
    T = len(z)
    return np.stack([z[i:T - L + 1 + i] for i in range(L)], axis=1)


def projected_embedding(z, L):
    """(T,) -> (T-L+1, 2): window mean of z and mean absolute increment of z."""
    T = len(z)
    z_roll = delay_embedding(z, L).mean(axis=1, keepdims=True)
    if L == 1:
        return z_roll
    dz_abs = np.abs(np.diff(z))
    dz_roll = np.stack([dz_abs[i:T - L + 1 + i] for i in range(L - 1)], axis=1).mean(axis=1, keepdims=True)
    return np.concatenate([z_roll, dz_roll], axis=1)


def embedding_sweep(K=2):
    """Clustering of z alone for a range of window lengths: fit on the training segment, accuracy on
    the test segment, 10 seeds. Cached in data/lorenz63/time_embedding_sweep.npz."""
    out_path = os.path.join(C.DATA, 'time_embedding_sweep.npz')
    if os.path.exists(out_path):
        return np.load(out_path)
    z_train, z_test = truth_full[:TRAIN, 2], truth_full[TRAIN:TRAIN + TEST, 2]
    S_train, S_test = S_full[:TRAIN], S_full[TRAIN:TRAIN + TEST]
    Ls, seeds = np.array([1, 2, 3, 4, 6, 8, 12, 16, 20, 24]), np.arange(10)
    results = {name: np.full((len(Ls), len(seeds), 3), np.nan) for name in ('lag', 'orig')}
    lag_W = np.full((len(Ls), len(seeds), int(Ls.max())), np.nan)
    for name, builder in (('lag', delay_embedding), ('orig', projected_embedding)):
        for li, L in enumerate(Ls):
            L = int(L)
            scaler = StandardScaler()
            train_sc, test_sc = scaler.fit_transform(builder(z_train, L)), scaler.transform(builder(z_test, L))
            S_tr, S_te = S_train[L - 1:], S_test[L - 1:]
            for si, seed in enumerate(seeds):
                np.random.seed(seed)
                model = FCMEntropy(num_clusters=K, m=2.5, lambda_e=0.1, num_steps=500, seed=int(seed))
                model.fit(train_sc, optimizer='iterative')
                ref = np.stack([train_sc[S_tr == k].mean(axis=0) for k in range(K)], axis=0)
                perm = reorder_clusters_by_centers(np.asarray(model.centers), ref)
                prob1 = np.asarray(model.predict(test_sc))[:, perm][:, 1].astype(float)
                rmse = float(np.sqrt(np.mean((prob1 - S_te) ** 2)))
                corr = 0.0 if prob1.std() < 1e-12 or S_te.std() < 1e-12 else float(np.corrcoef(prob1, S_te)[0, 1])
                results[name][li, si] = (rmse, corr, float(np.mean((prob1 > 0.5).astype(int) == S_te.astype(int))))
                if name == 'lag':
                    lag_W[li, si, :L] = np.asarray(model.weights)
            print(f'{name:5s} L = {L:2d}: accuracy {np.nanmean(results[name][li], axis=0)[2]:.3f}')
    np.savez(out_path, Ls=Ls, dt_obs=dt_obs, seeds=seeds, lag=results['lag'], orig=results['orig'], lag_W=lag_W,
             metric_names=np.array(['rmse', 'corr', 'acc']))
    return np.load(out_path)


def uniform_features(data, L):
    """Row j (window ending at cycle n = j + L - 1): [mean x, mean y, mean z, mean |dx|, mean |dy|, mean |dz|],
    means over the L values of the window and over its L - 1 increments."""
    Nt = data.shape[0]
    win = np.stack([data[i:Nt - L + 1 + i] for i in range(L)], axis=1)        # (Nt-L+1, L, 3)
    return np.concatenate([win.mean(axis=1), np.abs(np.diff(win, axis=1)).mean(axis=1)], axis=1)


def fig_clustering(L=4, K=2, seed=0):
    data, S_tr = truth_full[:TRAIN], S_full[:TRAIN]
    X = StandardScaler().fit_transform(uniform_features(data, L))
    S_ref = S_tr[L - 1:]
    out = {}
    for name, lam in (('nosel', 0.0), ('sel', 0.1)):
        np.random.seed(seed)
        model = FCMEntropy(num_clusters=K, m=2.5, lambda_e=lam, num_steps=500, seed=seed)
        res = model.fit(X, optimizer='iterative')
        ref = np.stack([X[S_ref == k].mean(axis=0) for k in range(K)], axis=0)
        perm = reorder_clusters_by_centers(model.centers, ref)
        mem = np.asarray(res['membership'])[:, perm][:, 1]
        out[name] = (mem, np.asarray(res['weights']))
        print(f'panel (b) {name}: accuracy {100 * np.mean((mem > 0.5) == (S_ref > 0.5)):.2f}%, feature weights '
              f'(mean x, y, z, |dx|, |dy|, |dz|) {np.round(np.asarray(res["weights"]), 4)}')
    s = embedding_sweep()
    t_b = np.arange(len(S_ref)) * dt_obs
    plot_L63_clustering(s['Ls'], float(s['dt_obs']), s['lag'], s['orig'], s['lag_W'], t_b, S_ref + 1.0,
                        out['nosel'][0] + 1, out['sel'][0] + 1, xlim_b=(0, 200), figsize=(10.0, 4.2))
    plt.savefig(os.path.join(C.FIG, 'L63_clustering.png'), dpi=300, bbox_inches='tight')
    plt.close()


def fig_skill():
    with open(os.path.join(C.DATA, 'model_skill.pkl'), 'rb') as f:
        results = pickle.load(f)['results_eval_by_regime']
    fig = plot_all_histograms_univar_from_hist_pervar(
        hist_pervar=results['hist_pervar'], var_indices=[0, 1, 2], model_ids=[0, 1], figsize=(5, 5.),
        var_labels=[r'$x$', r'$y$', r'$z$'], model_names=[r'$\tilde{\mathcal{M}}_1$', r'$\tilde{\mathcal{M}}_2$'],
        model_colors=['#ff7f0e', '#2ca02c'])
    fig.savefig(os.path.join(C.FIG, 'L63_ModelEval_Histogram_Comparison.png'), dpi=300)
    plt.close()


# ---------------------------------------------------------------- data assimilation
def load_runs(tag):
    return [np.load(f) for f in sorted(glob.glob(os.path.join(C.RUNS, f'{tag}_seed*.npz')))]


def fig_da():
    for case, out in (('full', 'full_obs'), ('partial', 'partial_obs'), ('partial_me', 'partial_obs_model_error')):
        runs = [load_runs(f'{m}_{case}') for m in ('sm', 'stdmm', 'rigm')]
        sm, st, gm = (r[0] for r in runs)
        series = [truth, sm['analy_mean'], st['analy_mean'], gm['analy_mean']]
        box = []          # per variable: correlations and relative RMSEs of the three methods, means over the seeds
        for i in range(3):
            cor = [np.mean([np.corrcoef(truth[C.SPINUP:, i], r['analy_mean'][C.SPINUP:, i])[0, 1] for r in rr]) for rr in runs]
            rel = [np.mean([np.sqrt(np.mean((r['analy_mean'][C.SPINUP:, i] - truth[C.SPINUP:, i]) ** 2)) for r in rr]) / SIG[i] for rr in runs]
            box.append((cor, rel))
        spread = [None, sm['analy_spread'], st['analy_spread'], gm['analy_spread']]
        plot_L63_da_series_comparison(dt_obs, 0, TEST, 1, series, ['Truth', 'SM-EnKF', 'StdMM-EnKF', 'RIGM-EnKF (ours)'],
                                      spread, S + 1, gm['prior_weights'][:, 1] + 1, gm['posterior_weights'][:, 1] + 1,
                                      xlim=(350, 400), warmup=C.SPINUP, var_names=['$x$', '$y$', '$z$'], figsize=(10, 5.5),
                                      scales=SIG, box_values=box)
        plt.savefig(os.path.join(C.FIG, f'L63_DA_Compare_Series_{out}.png'), dpi=300)
        plt.close()
        print(case, 'runs per method in the boxes:', [len(r) for r in runs])


def fig_lag(t0=355.0, t1=400.0):
    v, r = load_runs('gm_full')[0], load_runs('rigm_full')[0]
    t = np.arange(len(S)) * dt_obs
    sel = (t >= t0) & (t <= t1)
    fig = plt.figure(figsize=(10.0, 4.2))
    gs = GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.65, left=0.07, right=0.985, bottom=0.16, top=0.86)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t[sel], S[sel] + 1, color='k', lw=1.4, label='True regime')
    ax.plot(t[sel], v['posterior_weights'][sel, 1] + 1, '--', color='darkorange', lw=1.4, label='Posterior weight, GM-EnKF')
    ax.plot(t[sel], r['posterior_weights'][sel, 1] + 1, '--', color='r', lw=1.4, label='Posterior weight, RIGM-EnKF (ours)')
    ax.set_ylim(0.9, 2.1)
    ax.set_xlim(t0, t1)
    ax.set_xlabel(r'$t$')
    ax.set_ylabel('regime')
    ax.grid(True, alpha=0.3)
    ax.set_title('(a)', loc='left', fontsize=11)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=True, framealpha=0.9, fontsize=9, borderaxespad=0.2)
    ax = fig.add_subplot(gs[1, 0])
    ax.fill_between(t, 0, 1, where=(S == 1), transform=ax.get_xaxis_transform(), color='0.85', lw=0, step='post', label='Regime 2')
    ax.plot(t, v['log_ratio'] / 1e3, color='darkorange', lw=1.4, label='GM-EnKF')
    ax.set_xlim(0, t[-1])
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'log-weight ratio $/\,10^{3}$')
    ax.grid(True, alpha=0.3)
    ax.set_title('(b)', loc='left', fontsize=11)
    ax.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=9)
    plt.savefig(os.path.join(C.FIG, 'L63_weight_lag.png'), dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    FIGS = {'truth': fig_truth, 'clustering': fig_clustering, 'skill': fig_skill, 'da': fig_da, 'lag': fig_lag}
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', default=list(FIGS), choices=list(FIGS))
    a = ap.parse_args()
    for name in a.only:
        FIGS[name]()
