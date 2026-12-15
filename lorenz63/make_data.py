"""
Truth and observations of the two-regime noisy Lorenz-63 system.

Writes data/lorenz63/L63_data.npz: a trajectory of length T = 2000 with time step 0.005, and
observations of (x, y, z) every 0.25 time units with noise standard deviation 4.

The realization behind the paper was drawn without a fixed seed, so this script produces another
realization of the same system; the results then agree with the paper statistically, not digit
for digit.

Usage:  python make_data.py [--seed 0]
"""
import argparse
import os

import numpy as np

import config as C
from l63_model import L63RegimeModel

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    np.random.seed(a.seed)

    T = 2e3
    N = int(round(T / C.DT))
    N_gap = int(round(C.DT_OBS / C.DT))
    x0, y0, z0, S0 = 1.508870, -1.531271, 25.46091, 0

    model = L63RegimeModel(C.REGIMES, C.ROUTING, C.HOLDING, C.SIGMA_X, C.SIGMA_Y, C.SIGMA_Z)
    x, y, z, S = model.forecast(N - 1, C.DT, x0, y0, z0, S0)
    n_obs = x[::N_gap].shape[0]
    x_obs = x[::N_gap] + C.SIGMA_OBS * np.random.randn(n_obs)
    y_obs = y[::N_gap] + C.SIGMA_OBS * np.random.randn(n_obs)
    z_obs = z[::N_gap] + C.SIGMA_OBS * np.random.randn(n_obs)

    out = os.path.join(C.DATA, 'L63_data.npz')
    np.savez(out, x_truth=x, y_truth=y, z_truth=z, S=S, x_obs=x_obs, y_obs=y_obs, z_obs=z_obs,
             N=N, N_gap=N_gap, dt=C.DT, dt_obs=C.DT_OBS, S_obs=S[::N_gap], sigma_obs=C.SIGMA_OBS,
             sigma_x=C.SIGMA_X, sigma_y=C.SIGMA_Y, sigma_z=C.SIGMA_Z)
    print(f'{out}: {N} steps, {n_obs} observation times, fraction of time in regime 2: {S.mean():.3f}')
