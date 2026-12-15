"""Equatorial-Pacific preprocessing: meridional mean, cubic detrending per calendar month, anomalies."""
import numpy as np
import xarray as xr

################################# Utils ###################################
class Polynomial_Detrend:
    def __init__(self, degree=1):
        """
        Fit polynomial trends along time for each spatial point and each calendar month seperately.
        """
        self.degree = degree # degree of the polynomial. 1 = linear, 2 = quadratic, etc.
        self.coefs = None   # shape (Nx, degree+1)
        self.start_month = 1
        self._first_idx_per_month = None         # shape: (12,), first absolute time index for each month in training
        self._fitted = False
        
    def fit(self, data, start_month=1):
        """
        data : np.ndarray, shape (Nt, Nx) Training data.
        """
        self.start_month = start_month
        Nt, Nx = data.shape
        months = ((np.arange(Nt) + (start_month - 1)) % 12) + 1
        self.coefs = np.full((12, Nx, self.degree + 1), np.nan, dtype=float)
        self._first_idx_per_month = np.full(12, -1, dtype=int)
        for m in range(1, 13):
            im = np.where(months == m)[0]
            if im.size == 0:
                continue
            self._first_idx_per_month[m-1] = im[0]  # store first absolute index of this month in training
            nm = im.size
            t_ord = np.arange(nm) # ordinal index within the month's subsequence: 0,1,2,... for training
            for ix in range(Nx):
                y = data[im, ix]
                mask = np.isfinite(y)
                if np.sum(mask) <= self.degree:
                    self.coefs[m-1, ix] = np.zeros(self.degree+1)
                else:
                    self.coefs[m-1, ix] = np.polyfit(t_ord[mask], y[mask], deg=self.degree)
        self._fitted = True
        return self
    
    def predict(self, t_points):
        """
        Predict trend on given time points (relative to training data; must be sorted, continuous).
        """
        if not self._fitted or self.coefs is None:
            raise RuntimeError("Call `fit` before `predict`.")
        t_points = np.asarray(t_points, dtype=int) # 1D array of time indices.
        months = ((t_points + (self.start_month - 1)) % 12) + 1
        Nx = self.coefs.shape[1]
        trend_pred = np.full((t_points.size, Nx), np.nan, dtype=float)
        for m in range(1, 13):
            im = np.where(months == m)[0]
            if im.size == 0:
                continue
            first_idx = self._first_idx_per_month[m-1]
            if first_idx < 0:
                continue # This month did not appear in training; leave as NaN
            t_ord = ((t_points[im] - first_idx) // 12).astype(float)
            for ix in range(Nx):
                trend_pred[im, ix] = np.polyval(self.coefs[m-1, ix], t_ord)
        return trend_pred

    def detrend(self, t_points, data):
        trend = self.predict(t_points)
        return data - trend

    def save(self, path: str):
        np.savez_compressed(path, degree=np.int64(self.degree), coefs=self.coefs, 
                            start_month=np.int64(self.start_month), 
                            first_idx_per_month=self._first_idx_per_month.astype(np.int64),)

    @classmethod
    def load(cls, path: str):
        data = np.load(path, allow_pickle=False)
        degree = int(data["degree"])
        coefs = np.asarray(data["coefs"])
        obj = cls(degree=degree)
        obj.coefs = coefs
        obj.start_month = int(data["start_month"])
        obj._first_idx_per_month = np.asarray(data["first_idx_per_month"], dtype=int)
        obj._fitted = True
        return obj

def weighted_mean(data):
    '''
    area weighted mean
    '''
    w_lat = np.cos(np.deg2rad(data["lat"])) # Area weights (cos(lat))
    w2d = w_lat.broadcast_like(data.isel(time=0))  # (lat, lon)
    num = (data * w2d).sum(dim="lat", skipna=True)
    den = w2d.where(data.notnull()).sum(dim="lat", skipna=True)
    mean = num / den  # (time x lon)
    return mean
    
def preprocess(ds: xr.Dataset, name) -> xr.Dataset:
    # Standardize coordinates names
    rename_map = {}
    for old, new in [('latitude', 'lat'), ('longitude', 'lon')]:
        if old in ds.dims or old in ds.coords: rename_map[old] = new
    ds = ds.rename(rename_map)

    # Ensure longitudes are 0-360
    if ds.lon.max() <= 180:
        ds = ds.assign_coords(lon=(ds.lon % 360))
    # Ensure longitudes and latitudes are ordered
    ds = ds.sortby('lon', ascending=True)
    ds = ds.sortby('lat', ascending=False)

    # Coarsening data to 2 degx2 deg by averaging 2x2 cells (lat bins: [-20.5, -19.5] -> -20, lon bins: [139.5, 140.5] -> 140)
    ds_block = ds[name].sel(lat=slice(20.5, -20.5), lon=slice(119.5, 290.5))
    ds_2deg = ds_block.coarsen(lat=2, lon=2, boundary='trim').mean()
    lat_new = ds_block['lat'].coarsen(lat=2, boundary='trim').mean()
    lon_new = ds_block['lon'].coarsen(lon=2, boundary='trim').mean()
    ds_2deg = ds_2deg.assign_coords(lat=lat_new, lon=lon_new)
    
    return ds_2deg

def process_and_merge(file_paths, out_path, var_names):
    """
    Apply the pipeline to each file and merge into one NetCDF.
    """
    data_dic = {}
    for path, name in zip(file_paths, var_names):
        with xr.open_dataset(path) as ds_raw:
            ds_proc = preprocess(ds_raw, name)
            ds_proc = weighted_mean(ds_proc.sel(time=slice("1920-01", "2020-12"), lon=slice(120, 280), lat=slice(5, -5)))
        data_dic[name] = ds_proc
    ds_out = xr.Dataset(data_dic)
    ds_out.to_netcdf(out_path, format="NETCDF4", mode="w")
    ds_out.attrs.update({
    "title": "Equatorial mean of model data",
    "model": "cmip6_ACCESS-CM2_historical_r1i1p1f1_ts_1850_2014",
    })
    print(f"Saved to {out_path}")
    return 


