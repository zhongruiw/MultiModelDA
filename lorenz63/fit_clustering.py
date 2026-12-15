"""
Fuzzy C-means clustering of the Lorenz-63 regimes, fitted on the training segment of the truth.

  full     window length L = 4, features: window mean of z and mean |increment| of z
  partial  window length L = 8, features: window mean of z, mean |increment| of x and of z,
           and the window standard deviation of x

Writes data/lorenz63/fcm_full.pkl and fcm_partial.pkl (centers, feature weights, scaler).

Usage:  python fit_clustering.py
"""
import os
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler

import config as C
from core.cluster import FCMEntropy, reorder_clusters_by_centers

SETTINGS = {'full': dict(L=4, lambda_e=0.1), 'partial': dict(L=8, lambda_e=0.2)}


def window_mean(a, L):
    """Mean of a over the windows of L consecutive values: (Nt,) -> (Nt-L+1, 1)."""
    Nt = a.shape[0]
    return np.mean(np.stack([a[i:Nt + i - L + 1][:, None] for i in range(L)], axis=2), axis=2)


def window_mean_abs_increment(a, L):
    """Mean of |a_k - a_{k-1}| over the L-1 increments of each window: (Nt,) -> (Nt-L+1, 1)."""
    Nt = a.shape[0]
    return np.mean(np.stack([np.abs(a[i:Nt - L + i + 1] - a[i - 1:Nt - L + i])[:, None] for i in range(1, L)], axis=2), axis=2)


def window_std(a, L):
    """Standard deviation of a over each window: (Nt,) -> (Nt-L+1, 1)."""
    Nt = a.shape[0]
    return np.std(np.stack([a[i:Nt + i - L + 1] for i in range(L)], axis=1), axis=1, ddof=0)[:, None]


def features(data, case, L):
    """Projected-embedding features of the trajectory data (Nt, 3); row j is the window ending at j + L - 1."""
    x, z = data[:, 0], data[:, 2]
    if case == 'full':
        return np.concatenate([window_mean(z, L), window_mean_abs_increment(z, L)], axis=1)
    return np.concatenate([window_mean(z, L), window_mean_abs_increment(x, L), window_mean_abs_increment(z, L),
                           window_std(x, L)], axis=1)


def fit(case, K=2):
    np.random.seed(0)
    L, lambda_e = SETTINGS[case]['L'], SETTINGS[case]['lambda_e']
    truth_full, _, S_obs_full = C.load_data()
    data, S_obs = truth_full[:C.TRAIN_SIZE], S_obs_full[:C.TRAIN_SIZE]
    Nt = data.shape[0]
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(features(data, case, L))

    cluster_model = FCMEntropy(num_clusters=K, m=2.5, lambda_e=lambda_e, num_steps=500, seed=0)
    results = cluster_model.fit(data_scaled, optimizer='iterative')

    # order the clusters as the true regimes
    reference_centers = np.stack([np.mean(data_scaled[S_obs[L - 1:] == k], axis=0) for k in range(K)], axis=0)
    perm = reorder_clusters_by_centers(cluster_model.centers, reference_centers)
    cluster_model.centers = cluster_model.centers[perm]
    membership = results['membership'][:, perm]
    labels = np.argmax(membership, axis=1)
    accuracy = np.mean(labels == S_obs[L - 1:])
    if case == 'partial':   # padded with zeros for the first L-1 time indices
        membership_full = np.zeros((Nt, K), dtype=membership.dtype)
        labels_full = np.zeros((Nt,), dtype=labels.dtype)
        membership_full[L - 1:] = membership
        labels_full[L - 1:] = labels
        membership, labels = membership_full, labels_full

    out = os.path.join(C.DATA, C.CASES[case]['fcm'])
    with open(out, 'wb') as f:
        pickle.dump({'centers': cluster_model.centers, 'weights': cluster_model.weights, 'scaler': scaler,
                     'config': {'num_clusters': cluster_model.num_clusters, 'm': cluster_model.m,
                                'lambda_e': cluster_model.lambda_e},
                     'membership': membership, 'labels': labels, 't_window': L, 'n_cluster': K}, f)
    print(f'{case}: L = {L}, feature weights {np.round(np.asarray(cluster_model.weights), 3)}, '
          f'accuracy on the training segment {100 * accuracy:.1f}%  ->  {out}')


if __name__ == '__main__':
    for case in SETTINGS:
        fit(case)
