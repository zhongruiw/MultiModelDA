"""Settings shared by the scripts of the Lorenz-63 experiment."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.paths import data_dir, fig_dir  # noqa: E402

DATA = data_dir('lorenz63')
RUNS = data_dir('lorenz63', 'runs')
FIG = fig_dir()

# true system: two parameter regimes, switching as a continuous-time Markov chain
REGIMES = [{'sigma': 10, 'beta': 8/3, 'rho': 28}, {'sigma': 20, 'beta': 5.0, 'rho': 10}]
ROUTING = np.array([[0, 1], [1, 0]])
HOLDING = np.array([0.1, 0.2])
SIGMA_X, SIGMA_Y, SIGMA_Z, SIGMA_OBS = np.sqrt(2.0), 1.0, 1.0, 4
DT, DT_OBS = 5e-3, 0.25

# forecast models: the two regime models, exact or with parameter errors
EXACT = REGIMES
BIASED = [{'sigma': 14, 'beta': 8/3, 'rho': 24}, {'sigma': 16, 'beta': 5.0, 'rho': 14}]

TRAIN_SIZE, TEST_SIZE = 6400, 1600      # observation times
SPINUP = 40                             # analysis cycles discarded before the error metrics
ENSEMBLE_SIZE = 100

# sub-cases: observed variables, clustering file, forecast models with parameter errors
CASES = {
    'full':       dict(obs_vars=[0, 1, 2], fcm='fcm_full.pkl',    model_error=False),
    'partial':    dict(obs_vars=[0],       fcm='fcm_partial.pkl', model_error=False),
    'partial_me': dict(obs_vars=[0],       fcm='fcm_partial.pkl', model_error=True),
}
# (inflation factor, localization radius), tuned by grid search on the training segment
FILTER = {
    'rigm':  {'full': (1.025, 3), 'partial': (1.1, 12),   'partial_me': (1.2, 12)},
    'gm':    {'full': (1.025, 3), 'partial': (1.1, 12),   'partial_me': (1.2, 12)},
    'sm':    {'full': (2, 1),     'partial': (1.025, 8),  'partial_me': (1.1, 4)},
    'stdmm': {'full': (10, 1),    'partial': (1.05, 10),  'partial_me': (1.5, 8)},
}


def load_data():
    """Truth, observations and true regime at the observation times: (8000, 3), (8000, 3), (8000,)."""
    d = np.load(os.path.join(DATA, 'L63_data.npz'))
    N_gap = d['N_gap'].item()
    truth_full = np.stack([d['x_truth'], d['y_truth'], d['z_truth']], axis=1)[::N_gap]
    obs_full = np.stack([d['x_obs'], d['y_obs'], d['z_obs']], axis=1)
    return truth_full, obs_full, d['S_obs']
