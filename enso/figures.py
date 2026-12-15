"""
Figures of the ENSO experiment. Writes into figure/.

  da          enso.png   (a) SSHA averaged over the Nino 3, 3.4 and 4 regions for the truth and the
                         analyses of SM-EnKF (GFDL-CM4 surrogate), StdMM-EnKF and RIGM-EnKF, with the
                         regime and model weights of RIGM-EnKF; (b) Hovmoller diagrams of SSHA;
                         (c) rRMSE of the SSHA analysis at each longitude. Curves and diagrams show
                         one seed; boxes and panel (c) are means over all seeds.
  surrogates  ENSO_Hovmoller_Phy_vs_NNs_anomalies.png   one-month forecasts of the two surrogates on
                         the test segment of their CMIP6 simulations

Usage:  python figures.py [--seed 0] [--only da surrogates]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import config as C
from core.plot import _add_corr_rmse_box_multi, hovmoller_compare

I_TEST, BANDS = C.I_TEST, C.BANDS
RIGM = 'RIGM-EnKF (ours)'
METHODS = [('SM-EnKF', 'sm_GFDL', 'g'), ('StdMM-EnKF', 'stdmm', 'b'), (RIGM, 'rigm', 'r')]
# curves of panel (c): label, run tag, colour, line style
LON_METHODS = [('SM-EnKF (GFDL-CM4)', 'sm_GFDL', 'g', '-'), ('SM-EnKF (UKESM1-0-LL)', 'sm_UKESM', 'g', '--'),
               ('StdMM-EnKF', 'stdmm', 'b', '-'), (RIGM, 'rigm', 'r', '-')]


def load_run(tag, seed):
    return np.load(os.path.join(C.RUNS, f'{tag}_seed{seed}.npz'))


def seeds_of(tag):
    return sorted(int(f.rsplit('_seed', 1)[1][:-4]) for f in glob.glob(os.path.join(C.RUNS, f'{tag}_seed*.npz')))


def fig_da(seed):
    truth, lon, time = C.load_truth()
    time = time[I_TEST:]
    SEEDS = seeds_of('rigm')
    # climatological standard deviations over the full reanalysis record (denominators of the rRMSE)
    sig_ssha = np.sqrt(np.mean(np.var(truth[:, 1], axis=0)))
    sig_band = {b: truth[:, 1, (lon >= lo) & (lon <= hi)].mean(axis=1).std() for b, (lo, hi) in BANDS.items()}
    truth = truth[I_TEST:]
    runs = {name: load_run(tag, seed) for name, tag, _ in METHODS}
    analy = {name: runs[name]['analy_mean'][I_TEST:] for name in runs}
    rigm = runs[RIGM]
    weights = [(rigm['regime_weights'][I_TEST:], 'regime', ['1', '2', '3', '4']),
               (rigm['prior_weights'][I_TEST:], r'model$_{\mathrm{prior}}$', ['UKESM', 'GFDL']),
               (rigm['posterior_weights'][I_TEST:], r'model$_{\mathrm{post}}$', ['UKESM', 'GFDL'])]

    fig = plt.figure(figsize=(17, 9.2))
    # the right column is 0.8 of its earlier width (ratio 1.28 : 1), the left column takes the rest
    sub_a, sub_b = fig.subfigures(1, 2, width_ratios=[2.28 - 0.8, 0.8], wspace=0.0)

    # (a) SSHA region means and weights
    axes = sub_a.subplots(6, 1, sharex=True)
    lines, labels = [], []
    names = {'N3': r'SSHA$_{\mathrm{N3}}$', 'N34': r'SSHA$_{\mathrm{N3.4}}$', 'N4': r'SSHA$_{\mathrm{N4}}$'}
    for ax, b in zip(axes[:3], ('N3', 'N34', 'N4')):
        mask = (lon >= BANDS[b][0]) & (lon <= BANDS[b][1])
        t = truth[:, 1, mask].mean(axis=1)
        l, = ax.plot(time, t, color='k', linewidth=1.3)
        series = []
        if b == 'N3':
            lines.append(l); labels.append('Truth')
        for name, _, c in METHODS:
            s = analy[name][:, 1, mask].mean(axis=1)
            series.append(s)
            l, = ax.plot(time, s, color=c, linewidth=1.1)
            if b == 'N3':
                lines.append(l); labels.append(name)
        ax.set_ylabel(names[b])
        ax.set_ylim(-1.15, 1.6)
    sub_a.canvas.draw()
    # the boxes show means over the seeds (the curves are the run of one seed)
    all_runs = {name: [load_run(tag, k)['analy_mean'][I_TEST:, 1] for k in SEEDS] for name, tag, _ in METHODS}
    for ax, b in zip(axes[:3], ('N3', 'N34', 'N4')):
        mask = (lon >= BANDS[b][0]) & (lon <= BANDS[b][1])
        t = truth[:, 1, mask].mean(axis=1)
        reg = {name: [a[:, mask].mean(axis=1) for a in all_runs[name]] for name in all_runs}
        cor = [np.mean([np.corrcoef(s, t)[0, 1] for s in reg[name]]) for name, _, _ in METHODS]
        rel = [np.mean([np.sqrt(np.mean((s - t) ** 2)) for s in reg[name]]) / sig_band[b] for name, _, _ in METHODS]
        _add_corr_rmse_box_multi(ax, t, [analy[name][:, 1, mask].mean(axis=1) for name, _, _ in METHODS],
                                 [c for _, _, c in METHODS], 0, scale=sig_band[b], values=(cor, rel))
    t0, t1 = mdates.date2num(time[0]), mdates.date2num(time[-1])
    for ax, (W, ylabel, ticks) in zip(axes[3:], weights):
        im = ax.imshow(W.T, cmap='inferno', aspect='auto', origin='lower', interpolation='nearest',
                       vmin=0.0, vmax=1.0, extent=[t0, t1, -0.5, W.shape[1] - 0.5])
        ax.set_yticks(np.arange(W.shape[1]))
        ax.set_yticklabels(ticks)
        ax.set_ylabel(ylabel)
        ax.xaxis_date()
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[-1].set_xlabel('year')
    sub_a.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.54, 0.995), ncol=4, frameon=False)
    sub_a.subplots_adjust(left=0.085, right=0.985, bottom=0.115, top=0.945, hspace=0.12)
    cax = sub_a.add_axes([0.38, 0.035, 0.3, 0.012])
    cb = sub_a.colorbar(im, cax=cax, orientation='horizontal')
    cb.ax.tick_params(labelsize=8)
    sub_a.text(0.005, 0.985, '(a)', fontsize=13, va='top')

    # (b) Hovmoller diagrams of SSHA (one seed)
    cols = [(name, analy[name][:, 1]) for name, _, _ in METHODS] + [('Truth', truth[:, 1])]
    axes_b = sub_b.subplots(1, 4, sharex=True, sharey=True)
    for ax, (name, field) in zip(axes_b, cols):
        pcm = ax.pcolormesh(lon, time, field, cmap='RdBu_r', shading='auto', vmin=-1, vmax=1)
        ax.set_title(name, pad=4, fontsize=10)      # the narrower panels need a smaller title
        ax.set_xticks([150, 200, 250])
        ax.set_xlabel('Lon ($^\circ$E)')
        ax.yaxis.set_major_locator(mdates.YearLocator(5))
        ax.yaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes_b[0].set_ylabel('year')
    sub_b.subplots_adjust(left=0.105, right=0.885, bottom=0.415, top=0.945, wspace=0.08)
    cax = sub_b.add_axes([0.9, 0.415, 0.018, 0.53])
    sub_b.colorbar(pcm, cax=cax).set_label('SSHA')
    sub_b.text(0.005, 0.985, '(b)', fontsize=13, va='top')

    # (c) SSHA analysis rRMSE (RMSE over the climatological standard deviation of SSHA) at each longitude,
    # mean and spread over the seeds
    ax = sub_b.add_axes([0.105, 0.115, 0.78, 0.215])
    err = {}
    for label, tag, c, ls in LON_METHODS:
        e = np.array([np.sqrt(np.mean((load_run(tag, k)['analy_mean'][I_TEST:, 1] - truth[:, 1]) ** 2, axis=0))
                      for k in SEEDS]) / sig_ssha
        err[label] = e
        ax.fill_between(lon, e.mean(0) - e.std(0), e.mean(0) + e.std(0), color=c, alpha=0.15, linewidth=0)
        ax.plot(lon, e.mean(0), color=c, linestyle=ls, linewidth=1.3, label=label)
    for (b, name), y in zip((('N4', r'Ni$\~{\mathrm{n}}$o 4'), ('N34', r'Ni$\~{\mathrm{n}}$o 3.4'),
                             ('N3', r'Ni$\~{\mathrm{n}}$o 3')), (0.47, 0.43, 0.39)):
        ax.plot(BANDS[b], [y, y], color='0.35', linewidth=2.0, solid_capstyle='butt')
        ax.text(BANDS[b][0] - 1.5, y, name, ha='right', va='center', fontsize=8, color='0.25')
    ax.set_xlim(lon[0], lon[-1])
    ax.set_ylim(0.33, 1.08)
    ax.set_xlabel('Lon ($^\circ$E)')
    ax.set_ylabel('SSHA rRMSE')
    ax.legend(loc='upper right', ncol=2, frameon=False, fontsize=9, borderaxespad=0.2, columnspacing=1.2)
    sub_b.text(0.005, 0.36, '(c)', fontsize=13, va='top')
    fig.savefig(os.path.join(C.FIG, 'enso.png'), dpi=300)
    plt.close(fig)


def fig_surrogates():
    import pandas as pd
    import torch
    from enso_model import ChannelZScoreScaler, CNNLSTM1D
    data_by_col, time_by_col = {}, {}
    for key, name in C.CMIP6.items():
        ds = xr.open_dataset(os.path.join(C.DATA, f'ENSO_CMIP6_{name}_anomalies.nc'))
        data = xr.concat([ds['sst_eq_anom'], ds['dssh_eq_anom']], dim='var').transpose('time', 'var', 'lon').values
        lon = np.asarray(ds['lon'].values)
        T, _, Nx = data.shape
        ntest = T - int(0.8 * T) - int(0.1 * T)           # test segment of the surrogate training
        model = CNNLSTM1D(in_channels=2, out_channels=2, latent_channels=40, hidden_channels=10, Nx=Nx,
                          latent_dim=20, lstm_hidden_dim=64, lstm_layers=1)
        scaler = ChannelZScoreScaler()
        ck = torch.load(os.path.join(C.DATA, f'surrogate_{key}.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        scaler.load_state_dict(ck['scaler_state'])
        model.eval()
        x = data[T - ntest - 1:T - 1].astype(np.float32)   # states one month before the test months
        with torch.no_grad():
            for _ in range(3):                             # three surrogate steps = one month
                xn = scaler.transform(x).astype(np.float32)
                x = scaler.inverse(model(torch.from_numpy(xn[:, None])).cpu().numpy())
        ref = data[T - ntest:]
        time = pd.to_datetime(ds['time'].values[T - ntest:])
        for col, arr in ((f'{key} (Phy)', ref), (f'{key} (NNs)', x)):
            data_by_col[col], time_by_col[col] = arr, time
    fig = hovmoller_compare(data_by_col=data_by_col, time_by_col=time_by_col, lon=lon,
                            var_names=['SSTA', 'SSHA'], vlims=[(-1, 1), (-1, 1)], yr_locator=2)
    fig.savefig(os.path.join(C.FIG, 'ENSO_Hovmoller_Phy_vs_NNs_anomalies.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', nargs='+', default=['da', 'surrogates'], choices=['da', 'surrogates'])
    a = ap.parse_args()
    if 'da' in a.only:
        fig_da(a.seed)
    if 'surrogates' in a.only:
        fig_surrogates()
