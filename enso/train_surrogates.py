"""
Neural-network surrogates of the equatorial-Pacific (SSTA, SSHA) field, one for each CMIP6
historical simulation (GFDL-CM4 and UKESM1-0-LL).

A surrogate is a CNN encoder, an LSTM acting on the latent state and a CNN decoder; one step is a
third of a month, and the training loss is evaluated after three steps (one month). The record is
split in time into 80% training, 10% validation and 10% test; the checkpoint with the lowest
validation loss is kept.

Writes data/enso/surrogate_GFDL.pt and data/enso/surrogate_UKESM.pt.

Usage:  python train_surrogates.py [--device cuda]
"""
import argparse
import os

import xarray as xr

import config as C
from enso_model import CNNLSTMTrainer

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default=None, help='torch device (default: cuda if available)')
    a = ap.parse_args()
    for key, name in C.CMIP6.items():
        print(f'\n=== surrogate of {name} ===')
        ds = xr.open_dataset(os.path.join(C.DATA, f'ENSO_CMIP6_{name}_anomalies.nc'))
        data = xr.concat([ds['sst_eq_anom'], ds['dssh_eq_anom']], dim='var').transpose('time', 'var', 'lon').values
        trainer = CNNLSTMTrainer(data, seq_len=1, k_substeps=C.NSUB, in_channels=2, out_channels=2, latent_channels=40,
                                 hidden_channels=10, latent_dim=20, lstm_hidden_dim=64, lstm_layers=1, batch_size=20,
                                 num_epochs=50, lr=1e-3, lambda_tv=1e-3, lambda_curv=1e-3, val_every=2, device=a.device)
        trainer.train(plot=False, save_dir_loss=os.path.join(C.DATA, f'surrogate_{key}_train_losses.npz'),
                      save_dir_model=os.path.join(C.DATA, f'surrogate_{key}.pt'))
        trainer.test(return_physical=True)
