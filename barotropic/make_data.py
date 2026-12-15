"""
Truth and observations of the topographic barotropic model.

Writes data/barotropic/data_topobaro.npz: a trajectory of length T = 2000 (model step 0.001),
saved every 0.1 time units, with the mean flow U, the Fourier coefficients and the grid values of
the vorticity-related field w and of the tracer T, and noisy observations (standard deviation 0.5).

Usage:  python make_data.py
"""
import os

import numpy as np

import config as C
from topobaro_model import TopoBaroModel

if __name__ == '__main__':
    np.random.seed(0)
    T = 2e3
    N = int(round(T / C.DT_MODEL))
    N_gap = int(round(C.DT_OBS / C.DT_MODEL))
    K = C.K_MODES

    # initial state
    U0 = .1 * np.random.randn()
    v_hat0 = 0.1 / np.sqrt(2) * (np.random.randn(2 * K + 1) + 1j * np.random.randn(2 * K + 1))
    T_hat0 = 0.1 / np.sqrt(2) * (np.random.randn(2 * K + 1) + 1j * np.random.randn(2 * K + 1))
    v_hat0[0] = 0
    T_hat0[0] = 0

    model = TopoBaroModel(K=K)
    U_truth, v_hat_truth, T_hat_truth = model.forecast(N, C.DT_MODEL, U0, v_hat0, T_hat0, N_gap)
    X = np.linspace(0, np.pi * 2, 2 * K + 1, endpoint=False)
    v_truth, T_truth = model.ifft2phy(X, v_hat_truth, T_hat_truth)

    U_obs = U_truth + C.SIGMA_OBS * np.random.randn(N // N_gap + 1)
    v_obs = v_truth + C.SIGMA_OBS * np.random.randn(N // N_gap + 1, 2 * K + 1)
    T_obs = T_truth + C.SIGMA_OBS * np.random.randn(N // N_gap + 1, 2 * K + 1)

    out = os.path.join(C.DATA, 'data_topobaro.npz')
    np.savez(out, U_truth=U_truth, v_hat_truth=v_hat_truth, T_hat_truth=T_hat_truth, v_truth=v_truth, T_truth=T_truth,
             U_obs=U_obs, v_obs=v_obs, T_obs=T_obs, N=N, N_gap=N_gap, dt=C.DT_MODEL, dt_obs=C.DT_OBS, sigma_obs=C.SIGMA_OBS)
    print(f'{out}: {U_truth.shape[0]} saved times')
