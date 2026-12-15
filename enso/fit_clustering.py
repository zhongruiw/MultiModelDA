"""
Fuzzy C-means clustering of the ENSO regimes, fitted on the SSTA of the reanalysis record.

Per-step features: the SSTA averages over the Central-Pacific (160E-210E) and Eastern-Pacific
(210E-270E) regions and their difference. Clustering input: their means over a window of L = 3
months. Four regimes, fuzziness 1.8, entropy weight 0.2; the best of five random starts is kept,
and the regimes are ordered by the mean Nino 3.4 SSTA of their months (Regime 1: La Nina
conditions, Regime 4: strong El Nino events).

Writes data/enso/fcm.pkl.

Usage:  python fit_clustering.py
"""
import os
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler

import config as C
from core.cluster import FCMEntropy

FCM_KW = dict(m=1.8, lambda_e=.2, num_steps=1000, seed=0)


def window_mean(series, L):
    Nt = series.shape[0]
    return np.stack([series[i:Nt + i - L + 1] for i in range(L)], axis=1).mean(axis=1)


def features(sst, lon, L):
    """(Nt-L+1, 3): L-month means of the CP mean, the EP mean and EP minus CP; row j is the window
    ending at month j + L - 1."""
    cp_mask = (lon >= 160.0) & (lon < 210.0)
    ep_mask = (lon >= 210.0) & (lon <= 270.0)
    cp = sst[:, cp_mask].mean(axis=1)
    ep = sst[:, ep_mask].mean(axis=1)
    return np.stack([window_mean(cp, L), window_mean(ep, L), window_mean(ep - cp, L)], axis=1)


def nino34_window(sst, lon, L):
    """L-month mean of the Nino 3.4 SSTA, in K."""
    lo, hi = C.BANDS['N34']
    return window_mean(sst[:, (lon >= lo) & (lon <= hi)].mean(axis=1), L) * C.SST_SCALE


def fit_fcm(X, K, restarts=5):
    """Best (lowest final loss) of `restarts` random starts."""
    best = None
    for s in range(restarts):
        np.random.seed(s)
        cm = FCMEntropy(num_clusters=K, **FCM_KW)
        res = cm.fit(X, optimizer='iterative')
        loss = float(res['loss_history'][-1])
        if best is None or loss < best[0]:
            best = (loss, cm, res, s)
    return best


def reorder(nino, membership, centers):
    """Order the clusters by ascending mean Nino 3.4 SSTA of their members."""
    K = membership.shape[1]
    lab = np.argmax(membership, axis=1)
    mean_n = np.array([np.nanmean(nino[lab == k]) if np.any(lab == k) else np.inf for k in range(K)])
    perm = np.argsort(mean_n)       # new -> old
    return perm, membership[:, perm], centers[perm]


def labels(T):
    """Regime label of every month from the true SSTA window ending at that month (-1 before L-1)."""
    with open(os.path.join(C.DATA, 'fcm.pkl'), 'rb') as f:
        cf = pickle.load(f)
    L = cf['t_window']
    lab = np.full(T, -1, dtype=int)
    lab[L - 1:] = np.asarray(cf['labels'])[:T - L + 1]
    return lab


if __name__ == '__main__':
    truth, lon, _ = C.load_truth()
    sst, L, R = truth[:, 0], C.L_WINDOW, C.N_REGIMES
    feats, n34w = features(sst, lon, L), nino34_window(sst, lon, L)
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)
    loss, cm, res, start = fit_fcm(X, R)
    perm, memb, centers = reorder(n34w, np.asarray(res['membership']), np.asarray(res['centers']))
    lab = np.argmax(memb, axis=1)
    with open(os.path.join(C.DATA, 'fcm.pkl'), 'wb') as f:
        pickle.dump({'centers': centers, 'weights': np.asarray(res['weights']), 'scaler': scaler,
                     'config': {'num_clusters': R, 'm': FCM_KW['m'], 'lambda_e': FCM_KW['lambda_e']},
                     'membership': memb, 'labels': lab, 't_window': L, 'n_cluster': R}, f)
    phys = scaler.inverse_transform(centers) * C.SST_SCALE
    print('feature weights (CP, EP, EP-CP):', np.round(np.asarray(res['weights']), 3))
    print('regime   center CP  center EP   EP-CP   mean Nino 3.4 (K)  months')
    for r in range(R):
        print(f'  {r + 1}      {phys[r, 0]:8.2f}  {phys[r, 1]:8.2f}  {phys[r, 2]:6.2f}   {n34w[lab == r].mean():8.2f}          {int(np.sum(lab == r)):4d}')
