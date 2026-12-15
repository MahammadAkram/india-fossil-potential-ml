# Mapping Fossil Discovery Potential across India with Machine Learning

This repository contains the code and results of our B.Tech project on predicting where undiscovered
fossil-bearing rocks are most likely to occur in India. Fossil localities from the Paleobiology Database (PBDB)
are combined with terrain, hydrology, satellite (MODIS) indices, climate, land cover, lithology and rock-age
layers on a 1 km grid. We compare a MaxEnt baseline with Random Forest and LightGBM, and combine the models
into a Fossil Potential Index (FPI) map with a ranked list of 20 target zones for field survey.

The starting point was the MaxEnt study of Kaur, Sisk & Chauhan (2024) on the Pinjor Formation, which we
extend from one formation to the whole country.

![Fossil Potential Index and model uncertainty](outputs/figures/nb11_fpi_and_uncertainty.png)

## Method in short

The 24,874 PBDB occurrences for India were cleaned to 1,458 unique 1 km presence cells, and thinned to 914
cells at a 5 km minimum spacing. Out of 32 candidate predictors, 23 were kept after a Spearman (|ρ| > 0.7)
and VIF filter. Because fossil records are concentrated where palaeontologists have worked, the background
and pseudo-absence points were drawn from a survey-effort (KDE) surface rather than uniformly.

The models were validated with spatial block cross-validation, Leave-One-Basin-Out (LOBO), a temporal
hold-out (trained on sites published up to 2000), geological plausibility checks and sensitivity runs.
SHAP values and permutation importance were used to check which predictors drive the results.

## Results

Spatial block cross-validation, Leave-One-Basin-Out and temporal hold-out results
(`outputs/tables/model_benchmark.csv`):

| Model | Spatial-CV AUC | AUC (area) | Recall, top 20 % of area | LOBO recall, top 20 % | Temporal recall, top 20 % |
|---|---|---|---|---|---|
| MaxEnt M0 (Kaur et al. variables) | 0.649 | 0.663 | 0.461 | 0.639 | 0.437 |
| MaxEnt M1 (all predictors) | 0.720 | 0.776 | 0.601 | 0.642 | 0.543 |
| Random Forest | 0.744 | 0.802 | 0.672 | 0.731 | 0.563 |
| LightGBM | 0.744 | 0.798 | 0.672 | 0.740 | 0.510 |
| **Ensemble (FPI)** | 0.741 | 0.797 | 0.657 | **0.761** | 0.536 |

A random model would score 0.5 for AUC and 0.20 for the recall columns. All models with the full predictor set
do better than the baseline with only the Kaur et al. variables, and the ensemble does best at finding whole
basins that were left out of training (LOBO).

## Repository structure

```
├── notebooks/            # the analysis pipeline, run in order (outputs are saved in each notebook)
├── src/
│   ├── utils.py          # study grid, spatial helpers, evaluation metrics, MESS
│   └── models.py         # MaxEnt / Random Forest / LightGBM model factories
├── gee/
│   ├── export_predictors.js  # Google Earth Engine Code Editor version of NB03
│   └── india_boundary.zip    # India outline for upload as a GEE table asset
├── data/
│   ├── raw/pbdb/         # PBDB India occurrence download
│   ├── raw/boundaries/   # India state boundaries (Survey of India via DataMeet)
│   └── processed/        # cleaned presences, CV/LOBO definitions, predictor list
├── outputs/
│   ├── figures/          # every figure produced by the notebooks
│   ├── tables/           # metrics, benchmark and Top-20 target zones
│   └── maps/             # FPI GeoTIFF and interactive map (fpi_map.html)
└── requirements.txt
```

## Pipeline

| Notebook | Step |
|---|---|
| `01_pbdb_extraction_cleaning` | PBDB extraction, data audit, coordinate-quality filtering, 1 km presence cells |
| `02_spatial_thinning_bias` | India mask, spatial thinning, sampling-bias KDE, CV blocks, LOBO basins |
| `03_gee_predictor_export` | Terrain, hydrology, MODIS spectral, climate, land cover and accessibility layers from Google Earth Engine |
| `04_geology_lithology` | Lithology fractions and distance to sedimentary contacts from GLiM |
| `04b_geologic_age_usgs` | Rock-age fractions from the USGS geologic map of South Asia |
| `05_raster_stack_and_selection` | Raster stack, gap filling, derived terrain layers, collinearity filtering |
| `06_presence_background_sampling` | Bias-weighted background / pseudo-absence training tables |
| `07_maxent_baseline_kaur` | MaxEnt baseline (Kaur et al. variables) and full MaxEnt model |
| `08_ml_models` | Random Forest and LightGBM tuned with spatial CV |
| `09_spatial_validation` | Spatial vs random CV, LOBO, temporal hold-out, plausibility, sensitivity |
| `10_explainability_shap` | SHAP, permutation importance and geological sense checks |
| `11_prediction_map_targets` | Ensemble FPI, uncertainty, MESS novelty, Top-20 target zones, web map |

## Getting started

```bash
git clone https://github.com/MahammadAkram/india-fossil-potential-ml.git
cd india-fossil-potential-ml
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab notebooks/
```

Notebooks 01 and 02 run directly with the data in this repository. The later notebooks need the large raster
inputs below, which are not stored in the repository because of their size (about 2 GB).

| Input | Source | Location |
|---|---|---|
| GEE predictor rasters | Run NB03 (or `gee/export_predictors.js`) with your own Earth Engine project | `data/raw/gee/` |
| GLiM lithology (`LiMW_GIS 2015.gdb`) | [CCGM - Lithological Map of the World](https://www.ccgm.org/en/product/lithological-map-of-the-world/) | `data/raw/glim/` |
| USGS geologic map of South Asia (`geo8apg`) | [USGS data release, doi:10.5066/P9YC1C8G](https://doi.org/10.5066/P9YC1C8G) | `data/raw/usgs_geo8/` |

Intermediate rasters, training tables and fitted models are regenerated in `data/processed/` when the notebooks
run in order.

## Data sources

- Fossil occurrences: [Paleobiology Database](https://paleobiodb.org) (PBDB), India extract
- Terrain: SRTM 30 m (`USGS/SRTMGL1_003`); hydrology: MERIT Hydro v1.0.1
- Spectral indices: MODIS MOD09A1 v6.1, pre-monsoon (Mar-May) median for 2021-2024
- Climate: WorldClim v1; land cover: Copernicus Global Land Cover 100 m (2019)
- Accessibility: travel time to cities (Weiss et al. 2018), used only as an alternative bias surface
- Lithology: GLiM (Hartmann & Moosdorf 2012); rock age: Wandrey & Law (1998), USGS OFR 97-470-C
- State boundaries: [DataMeet](https://github.com/datameet/maps) (CC BY 4.0), following the Survey of India map

## Key references

- Kaur, A. P., Sisk, M. L. & Chauhan, P. R. (2024). A MaxEnt predictive model for palaeontological sites in the
  Siwalik Hills: a case study from the Pinjor Formation of the Upper Siwalik Hills near Chandigarh, northern India.
  *Quaternary Environments and Humans*, 2, 100017.
- Phillips, S. J. et al. (2009). Sample selection bias and presence-only distribution models: implications for
  background and pseudo-absence data. *Ecological Applications*, 19, 181–197.
- Elith, J., Kearney, M. & Phillips, S. (2010). The art of modelling range-shifting species.
  *Methods in Ecology and Evolution*, 1, 330–342.
- Hirzel, A. H. et al. (2006). Evaluating the ability of habitat suitability models to predict species presences.
  *Ecological Modelling*, 199, 142–152.
- Hartmann, J. & Moosdorf, N. (2012). The new global lithological map database GLiM. *Geochemistry, Geophysics,
  Geosystems*, 13, Q12004.

## Authors

S. Mahammad Akram and Valli G (B.Tech project)
