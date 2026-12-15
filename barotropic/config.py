"""Settings shared by the scripts of the topographic barotropic experiment."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.paths import data_dir, fig_dir  # noqa: E402

DATA = data_dir('barotropic')
RUNS = data_dir('barotropic', 'runs')
FIG = fig_dir()

K_MODES = 10                            # Fourier modes; 2K + 1 = 21 grid points
NK = 2 * K_MODES + 1
NX = 1 + 2 * NK                         # state: U, w on the grid, T on the grid
DT_MODEL, DT_OBS, SIGMA_OBS = 1e-3, 0.1, 0.5
TRAIN_SIZE, TEST_SIZE = 16000, 4000     # observation times
SPINUP = 40                             # analysis cycles discarded before the error metrics
ENSEMBLE_SIZE = 100
L_WINDOW = 20                           # clustering window (observation times)

# multiplicative inflation of each filter (no localization)
INFLATION = {'sm': 1.1, 'stdmm': 1.2, 'gm': 1.2, 'rigm': 1.025, 'rigm_lag': 1.025}
GROUPS = {'U': np.arange(0, 1), 'w': np.arange(1, 1 + NK), 'T': np.arange(1 + NK, NX)}


def load_data():
    """Truth and observations at the observation times, state ordered as (U, w, T): two (20001, 43) arrays."""
    d = np.load(os.path.join(DATA, 'data_topobaro.npz'))
    truth_full = np.concatenate([d['U_truth'][:, None], d['v_truth'], d['T_truth']], axis=1).astype(np.float32)
    obs_full = np.concatenate((d['U_obs'][:, None], d['v_obs'], d['T_obs']), axis=1)
    return truth_full, obs_full
