"""
Figures of the barotropic experiment. Writes into figure/.

  truth     topobaro_a_truth.png        a realization of the model: U, Re(w_1), Re(T_1) and the fields
  pdf       topobaro_b_pdf.png          forecast distribution of the true model at lead time 2 from one
                                        initial state (10,000 members): marginal and joint PDFs of
                                        Re(w_1) and Re(T_1)
  posterior topobaro_c_posterior.png    posterior PDFs of U, w_1, T_1 of the three filters at one
                                        analysis time (seed 0); --nt selects the time
  fields    topobaro_d_fields.png       analysis fields of w and T of the three filters and the truth
  forecast  topobaro_forecast_comparison.png   forecasts of the global surrogate and of the regime
                                        surrogates (the surrogate of the regime of the target time),
                                        restarted from the truth at every time of the test segment

The figure of the paper is assembled from the first four panels.

Usage:  python figures.py [--only truth pdf posterior fields forecast] [--nt 3676] [--lead-steps 1]
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
from core.plot import (plot_gmm_pdf_3vars_multi, plot_pdf_and_joint, plot_topobaro_da_fields_comparison,
                       plot_topobaro_forecast_comparison, plot_topobaro_series)
from topobaro_model import LSTMModel, TopoBaroModel

IDX = [0, 1, 1 + C.NK]                  # U, w at the first grid point, T at the first grid point
RIGM = 'RIGM-EnKF (ours)'


def fig_truth():
    d = np.load(os.path.join(C.DATA, 'data_topobaro.npz'))
    plot_topobaro_series(dt=C.DT_OBS, sel0=0, sel1=d['U_truth'].shape[0], interv=1, xlim=(0, 800),
                         data_groups=[[d['U_truth']], [d['v_hat_truth'][:, 1].real], [d['T_hat_truth'][:, 1].real]],
                         v_field=d['v_truth'], T_field=d['T_truth'], labels=['truth'], colors=['k'],
                         var_names=[r'$U$', r'$\hat{w}_1$', r'$\hat{T}_1$'], figsize=(6, 4))
    plt.savefig(os.path.join(C.FIG, 'topobaro_a_truth.png'), dpi=300)
    plt.close()


def fig_pdf(n_begin=2280, Ns=10000, T=2):
    """Ensemble forecast of the true (stochastic) model from the state at saved time n_begin."""
    cache = os.path.join(C.DATA, 'forecast_ensemble_truth_leadtime2.npy')
    K = C.K_MODES
    if not os.path.exists(cache):
        d = np.load(os.path.join(C.DATA, 'data_topobaro.npz'))
        np.random.seed(0)
        N = int(round(T / C.DT_MODEL))
        U0 = np.tile(d['U_truth'][n_begin], Ns)
        v_hat0 = d['v_hat_truth'][n_begin] + 0.1 / np.sqrt(2) * np.tile((np.random.randn(2 * K + 1) + 1j * np.random.randn(2 * K + 1))[None, :], (Ns, 1))
        T_hat0 = d['T_hat_truth'][n_begin] + 0.1 / np.sqrt(2) * np.tile((np.random.randn(2 * K + 1) + 1j * np.random.randn(2 * K + 1))[None, :], (Ns, 1))
        v_hat0[:, K + 1:] = v_hat0[:, 1:K + 1][:, ::-1]
        T_hat0[:, K + 1:] = T_hat0[:, 1:K + 1][:, ::-1]
        v_hat0[:, 0] = 0
        T_hat0[:, 0] = 0
        U, v_hat, T_hat = TopoBaroModel(K=K).ensemble_forecast(N, C.DT_MODEL, U0, v_hat0, T_hat0, Ns, N_gap=1000)
        np.save(cache, np.concatenate([U[:, :, None], v_hat, T_hat], axis=-1))
    ens = np.load(cache)
    v_hat, T_hat = ens[:, :, 1:1 + C.NK], ens[:, :, 1 + C.NK:]
    n_ind, mode = 2, 1
    plot_pdf_and_joint(v_hat[:, n_ind, mode].real, T_hat[:, n_ind, mode].real, [r'Re($\hat{w}_1$)', r'Re($\hat{T}_1$)'],
                       [(1e-2, 10), (1e-1, 2)], figsize=(8.5, 2.5))
    plt.savefig(os.path.join(C.FIG, 'topobaro_b_pdf.png'), dpi=300)
    plt.close()


def load_runs():
    truth_full, _ = C.load_data()
    runs = {m: np.load(os.path.join(C.RUNS, f'{m}_seed0.npz')) for m in ('sm', 'stdmm', 'rigm')}
    return truth_full[C.TRAIN_SIZE:C.TRAIN_SIZE + C.TEST_SIZE], runs


def fig_posterior(nt):
    truth, runs = load_runs()
    # means, spreads, weights of shape (method, variable, component); the single-Gaussian filters fill both components
    means, spreads, weights = np.zeros((3, 3, 2)), np.zeros((3, 3, 2)), np.ones((3, 3, 2)) / 2
    for k, m in enumerate(('sm', 'stdmm')):
        means[k] = np.tile(runs[m]['analy_mean'][nt, IDX][:, None], (1, 2))
        spreads[k] = np.tile(runs[m]['analy_spread'][nt, IDX][:, None], (1, 2))
    means[2] = runs['rigm']['analy_mean_model'][nt, IDX]
    spreads[2] = runs['rigm']['analy_spread_model'][nt, IDX]
    weights[2] = np.tile(runs['rigm']['posterior_weights'][nt][None, :], (3, 1))
    plot_gmm_pdf_3vars_multi(means, spreads, weights, var_names=['$U$', '$w_1$', '$T_1$'],
                             labels=['SM-EnKF', 'StdMM-EnKF', RIGM, 'Truth'], colors=['green', 'blue', 'red', 'black'],
                             truth_array=truth[nt, IDX], figsize=(8, 2.8))
    plt.savefig(os.path.join(C.FIG, 'topobaro_c_posterior.png'), dpi=300)
    plt.close()
    print(f'posterior at analysis time t = {nt * C.DT_OBS:.1f}: weights of RIGM-EnKF {np.round(runs["rigm"]["posterior_weights"][nt], 3)}')


def fig_fields():
    truth, runs = load_runs()
    v = [runs[m]['analy_mean'][:, 1:1 + C.NK] for m in ('sm', 'stdmm', 'rigm')] + [truth[:, 1:1 + C.NK]]
    T = [runs[m]['analy_mean'][:, 1 + C.NK:] for m in ('sm', 'stdmm', 'rigm')] + [truth[:, 1 + C.NK:]]
    plot_topobaro_da_fields_comparison(C.DT_OBS, sel0=0, sel1=C.TEST_SIZE, v_fields=v, T_fields=T,
                                       method_labels=['SM-EnKF', 'StdMM-EnKF', '(ours)\nRIGM-EnKF', 'Truth'], figsize=(5, 9))
    plt.savefig(os.path.join(C.FIG, 'topobaro_d_fields.png'), bbox_inches='tight', dpi=300)
    plt.close()


def fig_forecast(lead_steps=1):
    """Forecasts of lead time lead_steps * 0.1, started from the truth at every time of the test segment."""
    truth_full, _ = C.load_data()
    reg = np.load(os.path.join(C.DATA, 'regime_data.npz'), allow_pickle=True)
    S_regime = np.concatenate([np.zeros(C.L_WINDOW - 1), reg['S_clean']]).astype(int)

    def load(name):
        m = LSTMModel(C.NX, 64, C.NX)
        m.load_state_dict(torch.load(os.path.join(C.DATA, name), map_location='cpu'))
        m.eval()
        return m

    glob, regs = load('lstm_global.pt'), [load('lstm_regime0.pt'), load('lstm_regime1.pt')]
    start = np.arange(C.TRAIN_SIZE, truth_full.shape[0] - lead_steps)          # initial times
    x1 = torch.tensor(truth_full[start][:, None, :])
    x2 = x1.clone()
    with torch.no_grad():
        for n in range(lead_steps):
            x1 = glob(x1)[:, None, :]
            target = S_regime[start + n + 1]            # regime of the time being forecast
            y = torch.zeros_like(x2[:, 0])
            for r in (0, 1):
                if np.any(target == r):
                    y[target == r] = regs[r](x2[target == r])
            x2 = y[:, None, :]
    p1, p2, tr = x1[:, 0].numpy(), x2[:, 0].numpy(), truth_full[start + lead_steps]
    w, T = slice(1, 1 + C.NK), slice(1 + C.NK, C.NX)
    for name, p in (('global surrogate', p1), ('regime surrogates', p2)):
        print(f'{name}: RMSE of the forecast at lead time {lead_steps * C.DT_OBS:.1f}: {np.sqrt(np.mean((p - tr) ** 2)):.4f}')
    plot_topobaro_forecast_comparison(
        dt=C.DT_OBS, sel0=1000, sel1=3000, interv=1, xlim=(100, 300),
        data_groups=[[tr[:, 0], p1[:, 0], p2[:, 0]], [tr[:, 2], p1[:, 2], p2[:, 2]], [tr[:, 2 + C.NK], p1[:, 2 + C.NK], p2[:, 2 + C.NK]]],
        v_fields=[tr[:, w], p1[:, w], p2[:, w]], T_fields=[tr[:, T], p1[:, T], p2[:, T]],
        labels=['truth', 'global surrogate', 'regime surrogates'], colors=['k', 'deepskyblue', 'tomato'],
        var_names=[r'$U$', r'${w}_1$', r'${T}_1$'])
    plt.savefig(os.path.join(C.FIG, 'topobaro_forecast_comparison.png'), dpi=300)
    plt.close()


if __name__ == '__main__':
    NAMES = ['truth', 'pdf', 'posterior', 'fields', 'forecast']
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', default=NAMES, choices=NAMES)
    ap.add_argument('--nt', type=int, default=3676, help='analysis cycle of the posterior panel')
    ap.add_argument('--lead-steps', type=int, default=1, help='lead time of the forecast figure in steps of 0.1')
    a = ap.parse_args()
    if 'truth' in a.only:
        fig_truth()
    if 'pdf' in a.only:
        fig_pdf()
    if 'posterior' in a.only:
        fig_posterior(a.nt)
    if 'fields' in a.only:
        fig_fields()
    if 'forecast' in a.only:
        fig_forecast(a.lead_steps)
