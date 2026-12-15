"""
Fuzzy C-means clustering of the barotropic regimes and the regime labels of the truth record.

Per-step features: the mean flow U and the real parts of the first Fourier coefficients of w and T.
Clustering input over a window of L = 20 observation times: the window mean of U and the
zero-crossing rates of Re(w_1) and Re(T_1). The clustering is fitted on the training segment
(fuzziness 1.8, entropy weight 1). Regime 1 is the cluster with the lower mean of U (strong
westward mean flow).

The regime labels used to train the regime surrogates are the cycles whose membership of regime 2
exceeds 0.8, with runs shorter than 20 cycles merged into the preceding run.

Writes data/barotropic/fcm_model.pkl and data/barotropic/regime_data.npz.

Usage:  python fit_clustering.py
"""
import os
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler

import config as C
from core.cluster import FCMEntropy, denoise_and_extract_slices, zero_crossing_rate

L = C.L_WINDOW
THRESHOLD, MIN_DURATION = 0.8, 20


def windows(x):
    """(T,) -> (T-L+1, L): row j is the window x[j : j+L], which ends at time j+L-1."""
    return np.stack([x[i:len(x) + i - L + 1] for i in range(L)], axis=1)


def embed(c):
    """Clustering input from the per-step features c = (U, Re(w_1), Re(T_1))."""
    return np.stack([windows(c[:, 0]).mean(axis=1), zero_crossing_rate(windows(c[:, 1])),
                     zero_crossing_rate(windows(c[:, 2]))], axis=1)


if __name__ == '__main__':
    d = np.load(os.path.join(C.DATA, 'data_topobaro.npz'))
    full = np.concatenate([d['U_truth'][:, None], d['v_truth'], d['T_truth']], axis=1)
    c = np.stack([d['U_truth'], d['v_hat_truth'][:, 1].real, d['T_hat_truth'][:, 1].real], axis=1)
    emb = embed(c)
    ntr = C.TRAIN_SIZE - L + 1                    # windows that end inside the training segment

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(emb[:ntr])
    np.random.seed(0)
    cm = FCMEntropy(num_clusters=2, m=1.8, lambda_e=1, num_steps=1000, seed=0)
    cm.fit(Xtr, optimizer='iterative')
    memb = np.asarray(cm.predict(scaler.transform(emb)))
    if np.asarray(cm.centers)[0, 0] > np.asarray(cm.centers)[1, 0]:      # regime 1: lower mean of U
        cm.centers = cm.centers[::-1].copy()
        memb = memb[:, ::-1]
    with open(os.path.join(C.DATA, 'fcm_model.pkl'), 'wb') as f:
        pickle.dump({'centers': np.asarray(cm.centers), 'weights': np.asarray(cm.weights), 'scaler': scaler,
                     'config': {'num_clusters': 2, 'm': cm.m, 'lambda_e': cm.lambda_e}}, f)
    cen = scaler.inverse_transform(np.asarray(cm.centers))
    for j, name in enumerate(('mean U', 'zero-crossing rate of Re(w_1)', 'zero-crossing rate of Re(T_1)')):
        print(f'{name:30s} weight {np.asarray(cm.weights)[j]:.3f}   center of regime 1: {cen[0, j]:8.4f}   regime 2: {cen[1, j]:8.4f}')

    # regime labels of the whole record (row j: observation time j + L - 1)
    S_obs = (memb[:, 1] > THRESHOLD).astype(int)
    S_clean, slices, segments = denoise_and_extract_slices(S_obs, full[L - 1:], min_duration=MIN_DURATION)
    np.savez(os.path.join(C.DATA, 'regime_data.npz'), S_clean=np.asarray(S_clean).astype(int), S_obs=S_obs,
             slices_by_regime=dict(slices), segments_by_regime=dict(segments), allow_pickle=True)
    print(f'occupancy of regime 2: {np.mean(S_clean):.3f}; segments per regime: {[len(segments[r]) for r in (0, 1)]}')
