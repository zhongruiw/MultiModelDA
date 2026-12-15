# A Regime-Dependent Multi-Model Framework for Data Assimilation and Prediction

<img src="./overview.png" width="800" />

Code for the paper "A Regime-Dependent Multi-Model Framework for Data Assimilation and Prediction"
by Zhongrui Wang, Rebecca Willett, Nan Chen and Yinling Zhang.

Complex dynamical systems often alternate between qualitatively distinct regimes, and a forecast
model that is skillful in one regime can be strongly biased in another. The paper develops a
multi-model data assimilation framework that weights the forecast models according to the current
regime and to the skill of each model in that regime. The prior model weights are factorized
through a latent regime variable: regime probabilities are estimated online by fuzzy clustering,
and regime-conditional model weights are calibrated offline from regime-wise forecast errors. The
method is implemented as a regime-informed Gaussian-mixture ensemble Kalman filter (RIGM-EnKF) with
two ensemble-reallocation procedures that keep the ensemble size of each model in line with its
mixture weight.

The repository contains the code of the three experiments of the paper:

1. a noisy Lorenz-63 system with two parameter regimes (`lorenz63/`),
2. a topographic barotropic model with intermittent regime changes (`barotropic/`),
3. monthly assimilation and prediction of the equatorial-Pacific sea surface temperature and
   height anomalies with neural-network surrogates trained on CMIP6 simulations (`enso/`).

Four filters are compared in each experiment: a single-model EnKF (SM-EnKF), the standard
multi-model EnKF of Bach and Ghil (2023) (StdMM-EnKF), the classical Gaussian-mixture EnKF
(GM-EnKF), and RIGM-EnKF.

## Layout

```
core/         shared modules
  enkf.py         ensemble adjustment Kalman filter, Gaspari-Cohn localization
  cluster.py      fuzzy C-means with entropy-regularized feature weights
  ensemble.py     sub-ensemble sizes, analysis-step reallocation, generators of the model switching
  model_skill.py  regime-wise forecast scores and model skill weights
  plot.py         plotting functions
lorenz63/     Lorenz-63 experiment
barotropic/   topographic barotropic experiment
enso/         ENSO experiment
```

Each experiment folder has a `config.py` with its settings (including the inflation factors and
localization radii of every filter) and scripts that are run from that folder, in the order given
below. Scripts write to `data/<experiment>/` and `figure/` at the top of the repository; both
folders are created on first use.

## Requirements

Python 3.11 with the packages of `requirements.txt` (the versions used for the paper):

```bash
pip install -r requirements.txt
```

All assimilation runs are single-threaded and run on a CPU. One run takes a few minutes for
Lorenz-63 and ENSO and about a minute for the barotropic model; the ten seeds of a configuration
can be launched in parallel as separate processes. Training the surrogates of the barotropic and
ENSO experiments is faster on a GPU.

## Lorenz-63

```bash
cd lorenz63
python make_data.py                     # truth and observations
python fit_clustering.py                # fuzzy C-means for full and partial observations
python model_skill.py                   # model skill weights of the models with parameter errors

SEEDS="0 1 2 3 4 5 6 7 8 9"
for CASE in full partial partial_me; do     # full obs., partial obs., partial obs. with model error
  python run_baselines.py --method sm    --case $CASE --seeds $SEEDS
  python run_baselines.py --method stdmm --case $CASE --seeds $SEEDS
  python run_mixture.py   --rule gm      --case $CASE --seeds $SEEDS
  python run_mixture.py   --rule rigm    --case $CASE --seeds $SEEDS
done

python tables.py                        # Table 2 (Lorenz-63 columns)
python figures.py                       # Lorenz-63 figures
```

Additional runs quoted in the text:

```bash
python run_mixture.py --rule rigm_lag --case full --seeds $SEEDS                   # clustering window ending at cycle n-1
python run_mixture.py --rule rigm --case full --generator slsqp --seeds $SEEDS     # unpenalized generator (Appendix H)
python run_mixture.py --rule rigm --case partial_me --nu 0 --seeds $SEEDS          # skill penalty nu = 0 (also 0.5, 1, 4, 50)
```

## Topographic barotropic model

```bash
cd barotropic
python make_data.py                     # truth and observations (2 million model steps)
python fit_clustering.py                # fuzzy C-means and regime labels
python train_surrogates.py              # global LSTM and the two regime LSTMs

SEEDS="0 1 2 3 4 5 6 7 8 9"
for METHOD in sm stdmm gm rigm; do
  python run_da.py --method $METHOD --seeds $SEEDS
done

python tables.py                        # Table 2 (barotropic column)
python figures.py                       # panels of the barotropic figure, surrogate forecasts
```

Additional runs: `python run_da.py --method rigm_lag --seeds $SEEDS` and
`python run_da.py --method rigm --generator slsqp --seeds $SEEDS`.

## ENSO

The experiment needs four kinds of input files in `data/enso/raw/`:

| File | Content |
|---|---|
| `sst.mnmean.nc` | NOAA Extended Reconstructed SST v5 (ERSSTv5), monthly means on its 2-degree grid; variable `sst` in degrees C. This is the file distributed by NOAA under that name. |
| `ssh_obs_1981_2025.nc` | NCEP GODAS monthly sea surface height (`sshg`), January 1981 to July 2025, merged into one file and interpolated to the 2-degree ERSSTv5 grid; variable `ssh` in m. |
| `cmip6_<model>_ts_1850_2014.nc` | CMIP6 historical surface temperature (`ts`, table Amon), 1850-2014, processed with the CLIVAR [ENSO_metrics](https://github.com/CLIVAR-PRP/ENSO_metrics) package: masked over land, regridded to 1 x 1 degree, restricted to 25S-25N, 100E-60W; variable `sst` in degrees C. |
| `cmip6_<model>_ssh_1850_2014.nc` | CMIP6 historical sea surface height (`zos`, table Omon), 1850-2014, processed with the same package on the same grid and region, with the global mean sea level removed; variable `dssh` in m. |

`<model>` is `GFDL-CM4_historical_r1i1p1f1` or `UKESM1-0-LL_historical_r1i1p1f2`. The CMIP6 output
is available from the Earth System Grid Federation (see the references of the paper for the two
dataset records) and is subject to the CMIP6 terms of use.

```bash
cd enso
python prepare_data.py                  # equatorial-Pacific anomalies of the reanalysis and of CMIP6
python train_surrogates.py              # one surrogate for each CMIP6 simulation
python fit_clustering.py                # fuzzy C-means with four regimes

SEEDS="0 1 2 3 4 5 6 7 8 9"
python run_da.py --method sm --model GFDL  --seeds $SEEDS
python run_da.py --method sm --model UKESM --seeds $SEEDS
python skill_weights.py                 # model skill weights from the single-model forecasts
python run_da.py --method stdmm --seeds $SEEDS
python run_da.py --method gm    --seeds $SEEDS
python run_da.py --method rigm  --seeds $SEEDS

python tables.py                        # Table 2 (ENSO column) and the ENSO table
python figures.py                       # ENSO figures
```

Additional runs: `--method rigm --variant const` (one constant prior weight), `--variant cv`
(skill weights cross-validated in time) and `--generator slsqp` (unpenalized generator).

## Reproducibility

The repository contains code only. Every script fixes its random seeds, so a run of seed `k` is
repeatable for given inputs, hardware, library versions and thread settings. The numbers of the
paper are reproduced statistically, not digit for digit, for three reasons:

- the Lorenz-63 truth behind the paper was drawn without a fixed seed, so `make_data.py` produces
  another realization of the same system;
- trajectories of chaotic systems and the training of neural networks depend on the hardware and
  on library versions at the level of rounding, which grows to order one over a long run;
- the regime labels of the barotropic experiment, and with them the regime surrogates, are rebuilt
  from the refitted clustering.

With the inputs of the paper, the means over the ten seeds agree with the reported values within
their standard deviations.

## Citation

If you use this code, please cite the paper:

```
@article{wang_regime_dependent,
  title  = {A Regime-Dependent Multi-Model Framework for Data Assimilation and Prediction},
  author = {Wang, Zhongrui and Willett, Rebecca and Chen, Nan and Zhang, Yinling},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`.
