"""
Model skill weights p(m | r) of the two Lorenz-63 forecast models with parameter errors.

Each model is run from every state of the truth record for one observation interval; its forecast
error is scored separately over the cycles of each true regime (mean squared error, joint and
per-variable KL divergence of the forecast distribution, energy distance), and the scores are
turned into weights by exp(-nu * error), normalized over the models. The filter uses the weights
from the joint KL divergence (key 'weights_kl').

Writes data/lorenz63/model_skill.pkl.

Usage:  python model_skill.py
"""
import os
import pickle

import numpy as np

import config as C
from core.model_skill import evaluate_model
from l63_model import L63Model

if __name__ == '__main__':
    np.random.seed(0)
    d = np.load(os.path.join(C.DATA, 'L63_data.npz'), allow_pickle=True)
    dt, N_gap = float(d['dt'].item()), int(d['N_gap'].item())
    truth = np.stack([d['x_truth'], d['y_truth'], d['z_truth']], axis=1)[::N_gap]
    S_obs = np.asarray(d['S_obs']).astype(int)
    Nt = min(len(S_obs), truth.shape[0])
    S_obs, truth = S_obs[:Nt], truth[:Nt]
    n_regimes = int(np.max(S_obs)) + 1

    models = [L63Model(**p) for p in C.BIASED]
    results = evaluate_model(models=models, S_obs=S_obs, truth=truth, N_gap=N_gap, dt=dt, lead_time=1,
                             n_regimes=n_regimes, rho_mse=2.0, rho_kl=2.0, rho_ed=2.0, verbose=True,
                             bins_kl_joint=10, max_joint_dim_kl=3, bins_kl_pervar=20, save_hist_pervar=True)
    out = os.path.join(C.DATA, 'model_skill.pkl')
    with open(out, 'wb') as f:
        pickle.dump({'model_names': ['model 0', 'model 1'], 'n_regimes': n_regimes,
                     'results_eval_by_regime': results, 'hist_pervar_same': results['hist_pervar']}, f)
    print('KL divergence (models x regimes):\n', results['kl'])
    print('model skill weights p(m | r) (models x regimes):\n', results['weights_kl'])
    print('->', out)
