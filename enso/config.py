"""Settings shared by the scripts of the ENSO experiment."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.paths import data_dir, fig_dir  # noqa: E402

DATA = data_dir('enso')
RAW = data_dir('enso', 'raw')           # downloaded reanalysis and CMIP6 files (see README)
RUNS = data_dir('enso', 'runs')
FIG = fig_dir()

# CMIP6 historical simulations behind the two surrogates
CMIP6 = {'GFDL': 'GFDL-CM4_historical_r1i1p1f1', 'UKESM': 'UKESM1-0-LL_historical_r1i1p1f2'}
MODELS = ('UKESM', 'GFDL')              # order of the models in the multi-model filters

SST_SCALE, SSH_SCALE = 4.0, 0.2         # the anomaly files are nondimensional: SST / 4 K, SSH / 0.2 m
SIGMA_OBS = 0.1                         # observation noise of the SSTA (nondimensional)
NSUB, DT = 3, 1 / 3                     # surrogate steps per month and their length
I_START = 5                             # first assimilation cycle
I_TEST = (1985 - 1981) * 12             # first month of the evaluation period (Jan 1985)
ENSEMBLE_SIZE = 100
L_WINDOW, N_REGIMES = 3, 4              # clustering window (months) and number of regimes
TEMPER = 0.1                            # exponent of the likelihood in the weight update of RIGM-EnKF
NU, CLIP = 20.0, (0.05, 0.95)           # skill penalty and bounds of the model skill weights
BANDS = {'N3': (210.0, 270.0), 'N34': (190.0, 240.0), 'N4': (160.0, 210.0)}      # Nino regions (deg E)

# Inflation factor of each model and localization radius (grid points), selected by grid search on
# the analysis error. Single-model filters and StdMM-EnKF: inflation in {1.25, 1.5, 2, 2.5}, radius
# in {4, 8, 16, 24}. Mixture filters: {0.85, 1, 1.15} times the single-model inflation of each
# surrogate, radius in {8, 16, 24, 36}.
FILTER = {
    'sm_GFDL':    ([2.5], 24),
    'sm_UKESM':   ([1.5], 16),
    'stdmm':      ([2.0, 2.0], 24),
    'gm':         ([1.275, 2.125], 36),
    'rigm':       ([1.275, 2.125], 24),
    'rigm_const': ([1.275, 2.125], 16),
}


def load_truth():
    """Reanalysis record Jan 1981 - Jan 2025: (T, 2, Nx) array of (SSTA, SSHA), longitudes, month labels."""
    import pandas as pd
    import xarray as xr
    ds = xr.open_dataset(os.path.join(DATA, 'ENSO_Obs_anomalies.nc')).sel(time=slice('1981-01', '2025-01'))
    truth = xr.concat([ds['sst_eq_anom'], ds['ssh_eq_anom']], dim='var').transpose('time', 'var', 'lon').values
    return truth, ds['lon'].to_numpy(), pd.to_datetime(ds['time'].values)
