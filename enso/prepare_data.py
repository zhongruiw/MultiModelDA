"""
Equatorial-Pacific anomaly datasets of the ENSO experiment.

Input files, expected in data/enso/raw/ (see the README for the sources):
  sst.mnmean.nc                          NOAA ERSSTv5 monthly SST (variable sst)
  ssh_obs_1981_2025.nc                   NCEP GODAS monthly sea surface height on a 2-degree grid (variable ssh)
  cmip6_<model>_ts_1850_2014.nc          CMIP6 historical SST of the tropical Pacific (variable sst)
  cmip6_<model>_ssh_1850_2014.nc         CMIP6 historical dynamic sea level (variable dssh)
with <model> = GFDL-CM4_historical_r1i1p1f1 and UKESM1-0-LL_historical_r1i1p1f2.

Each field is divided by its physical scale (4 K for SST, 0.2 m for SSH), averaged over 5S-5N with
area weights on the 2-degree grid from 130E to 280E, and detrended with a cubic polynomial fitted
separately for each calendar month and longitude. The seasonal cycle is not removed.

Writes data/enso/ENSO_Obs_anomalies.nc and data/enso/ENSO_CMIP6_<model>_anomalies.nc.

Usage:  python prepare_data.py
"""
import os

import cftime
import numpy as np
import xarray as xr

import config as C
from preprocessing import Polynomial_Detrend, weighted_mean

SCALES = np.array([C.SST_SCALE, C.SSH_SCALE])
DEGREE = 3
CLIM_REF = ('1981-01', '2010-12')          # reference period of the Nino 3.4 index


def _poly_detrend_1d(x, degree=3):
    """Detrend a 1D time series with a polynomial of given degree."""
    if np.all(np.isnan(x)):
        return x
    model = Polynomial_Detrend(degree=degree)
    model.fit(x[:, np.newaxis])
    t_points = np.arange(len(x))
    trend = model.predict(t_points).ravel()
    return x - trend


def detrend(da_eq):
    """Detrended anomalies along time, per longitude: (time, lon)."""
    out = xr.apply_ufunc(_poly_detrend_1d, da_eq, kwargs={'degree': DEGREE}, input_core_dims=[['time']],
                         output_core_dims=[['time']], vectorize=True, dask='parallelized', output_dtypes=[da_eq.dtype])
    return out.transpose('time', 'lon')


def nino34(da_eq_anom):
    """Nino 3.4 index in K: deseasonalized SSTA over 190E-240E, 3-month running mean."""
    clim = da_eq_anom.sel(time=slice(*CLIM_REF)).groupby('time.month').mean('time', skipna=True)
    idx = (da_eq_anom.groupby('time.month') - clim).sel(lon=slice(190, 240)).mean(dim='lon').rolling(time=3, center=True).mean()
    return (idx * SCALES[0]).rename('nino34')


def coarsen_2deg(ds, name):
    """CMIP6 field on the 1-degree grid -> 2-degree grid by averaging 2 x 2 cells."""
    rename_map = {}
    for old, new in [('latitude', 'lat'), ('longitude', 'lon')]:
        if old in ds.dims or old in ds.coords:
            rename_map[old] = new
    ds = ds.rename(rename_map)
    if isinstance(ds.indexes['time'][0], cftime.datetime):      # 365-day calendar -> Gregorian time
        ds = ds.assign_coords(time=ds.indexes['time'].to_datetimeindex())
    if ds.lon.max() <= 180:                                      # longitudes in 0-360
        ds = ds.assign_coords(lon=(ds.lon % 360))
    ds = ds.sortby('lon', ascending=True)
    ds = ds.sortby('lat', ascending=False)
    ds_block = ds[name].sel(lat=slice(20.5, -20.5), lon=slice(119.5, 290.5))
    ds_2deg = ds_block.coarsen(lat=2, lon=2, boundary='trim').mean()
    lat_new = ds_block['lat'].coarsen(lat=2, boundary='trim').mean()
    lon_new = ds_block['lon'].coarsen(lon=2, boundary='trim').mean()
    return ds_2deg.assign_coords(lat=lat_new, lon=lon_new)


def fill_nan_along_lon(da):
    """Fill isolated missing values with the mean of the neighbours in longitude."""
    def _fill_1d(x):
        x = np.asarray(x, dtype=float).copy()
        n = x.shape[0]
        for i in range(n):
            if np.isnan(x[i]):
                left = x[i - 1] if i > 0 else np.nan
                right = x[i + 1] if i < n - 1 else np.nan
                if np.isfinite(left) and np.isfinite(right):
                    x[i] = 0.5 * (left + right)
                elif np.isfinite(left):
                    x[i] = left
                elif np.isfinite(right):
                    x[i] = right
        return x
    return xr.apply_ufunc(_fill_1d, da, input_core_dims=[['lon']], output_core_dims=[['lon']], vectorize=True,
                          dask='parallelized', output_dtypes=[da.dtype])


def reanalysis():
    data = {}
    for iv, (fname, name) in enumerate((('sst.mnmean.nc', 'sst'), ('ssh_obs_1981_2025.nc', 'ssh'))):
        with xr.open_dataset(os.path.join(C.RAW, fname)) as ds_raw:
            da = ds_raw[name].where(np.abs(ds_raw[name]) < 1e30) / SCALES[iv]
            da_eq = weighted_mean(da.sel(time=slice('1981-01', '2025-07'), lon=slice(130, 280), lat=slice(5, -5)))
            data[f'{name}_eq'] = da_eq
            data[f'{name}_eq_anom'] = detrend(da_eq)
            if name == 'sst':
                data['nino34'] = nino34(data['sst_eq_anom'])
    out = os.path.join(C.DATA, 'ENSO_Obs_anomalies.nc')
    xr.Dataset(data).to_netcdf(out, format='NETCDF4', mode='w')
    print('saved', out)


def cmip6(model_name):
    data = {}
    for iv, (kind, name) in enumerate((('ts', 'sst'), ('ssh', 'dssh'))):
        with xr.open_dataset(os.path.join(C.RAW, f'cmip6_{model_name}_{kind}_1850_2014.nc')) as ds_raw:
            da_2deg = coarsen_2deg(ds_raw, name)
            da_eq = weighted_mean(da_2deg.sel(time=slice('1850-01', '2014-12'), lon=slice(130, 280), lat=slice(5, -5)))
            da_eq = fill_nan_along_lon(da_eq) / SCALES[iv]
            data[f'{name}_eq'] = da_eq
            data[f'{name}_eq_anom'] = detrend(da_eq)
            if name == 'sst':
                data['nino34'] = nino34(data['sst_eq_anom'])
    out = os.path.join(C.DATA, f'ENSO_CMIP6_{model_name}_anomalies.nc')
    xr.Dataset(data).to_netcdf(out, format='NETCDF4', mode='w')
    print('saved', out)


if __name__ == '__main__':
    reanalysis()
    for model_name in C.CMIP6.values():
        cmip6(model_name)
