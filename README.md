# Indian Monsoon Rainfall Nowcasting with IMERG and ERA5

Code for the manuscript **"How Much Do Atmospheric Predictors Add to Deep-Learning Nowcasts of Indian Monsoon Rainfall?"** (IEEE TGRS).

The project measures how much ERA5 atmospheric predictors improve deep-learning rainfall nowcasts made from GPM IMERG satellite precipitation. It covers two regions of India during the June–September (JJAS) monsoon season.

## Overview

| Item | Details |
|---|---|
| Rainfall data | GPM IMERG half-hourly Final Run (V07 / V06) |
| Atmospheric predictors | ERA5 reanalysis (hourly), bilinearly interpolated to the IMERG grid |
| Regions | Central India / Core Monsoon Zone (18.0–30.8°N, 74.0–86.8°E) and Peninsular India / Western Ghats (8.0–20.8°N, 72.0–84.8°E) |
| Season | June–September (JJAS) |
| Data split | Train 2000–2015, Validation 2016–2018, Test 2019–2022 |
| Input → Output | 12 past IMERG frames (6 h) → 12 future frames (6 h, every 30 min) |
| Model | Dual-branch ConvLSTM U-Net (IMERG branch + ERA5 branch) |
| Predictor sets | IMERG only, all ERA5 variables, Top-5 ERA5 variables (by permutation importance) |
| ERA5 setups | With future ERA5 fields and without future ERA5 fields |
| Verification | RMSE, FSS, POD, FAR, CSI, HSS, frequency bias (thresholds 1, 5, 10 mm/h) |

## Repository structure

```
impact-of-atmospheric-variables-in-nowcasting-/
├── src/
│   ├── data_preparation.py               # Step 1: build training/validation/test datasets
│   └── model_training_and_evaluation.py  # Step 2: train models, evaluate, permutation importance
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/Omkar11011/impact-of-atmospheric-variables-in-nowcasting-.git
cd impact-of-atmospheric-variables-in-nowcasting-
pip install -r requirements.txt
```

A GPU with CUDA is strongly recommended for training. The code also runs on CPU, but very slowly.

> **Tip:** `h5py` and `netCDF4` should use the same HDF5 library. If the kernel crashes during data preparation, install them together from conda-forge:
> `conda install -c conda-forge h5py netcdf4 hdf5`

## Data

The datasets are not included in this repository because they are very large. Download them from:

- **GPM IMERG** half-hourly Final Run: [NASA GES DISC](https://disc.gsfc.nasa.gov/)
- **ERA5** reanalysis: [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)

## Usage

### Step 0: Set your folder paths

The folder paths are written at the top of each script. Change them to the folders on your computer before running:

- `src/data_preparation.py`: `IMERG_DIR`, `ERA5_DIR` (in `CONFIG`) and `OUTPUT_DIR` (in `REGIONS`)
- `src/model_training_and_evaluation.py`: `LOCATION_ROOTS` (same folders as `OUTPUT_DIR` above) and `SAVE_DIR`

### Step 1: Prepare the datasets

```bash
python src/data_preparation.py                      # both regions
python src/data_preparation.py --region CMZ         # one region only (CMZ or WesternGhat)
```

### Step 2: Train and evaluate the models

```bash
python src/model_training_and_evaluation.py
python src/model_training_and_evaluation.py --skip-plots   # without plots
```

Results, checkpoints, logs and plots are saved in `SAVE_DIR` (default `./RESULTS_v13`).

## Citation

If you use this code, please cite the manuscript:

> "How Much Do Atmospheric Predictors Add to Deep-Learning Nowcasts of Indian Monsoon Rainfall?", *IEEE Transactions on Geoscience and Remote Sensing*.

## Acknowledgements

- GPM IMERG precipitation data: NASA Goddard Earth Sciences Data and Information Services Center (GES DISC)
- ERA5 reanalysis: ECMWF / Copernicus Climate Change Service (C3S)
