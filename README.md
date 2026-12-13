# VRE: From climate data to wind energy forecasting

Final project for *Machine Learning for Climate and Energy* (December 2026).
Authors: Gabriel Legros, Noémie Lafine.

Estimation and forecasting of the **monthly onshore wind capacity factor (CF)** of French regions from MERRA-2 reanalysis data.

## Objectives

- **Assess**: estimate the monthly regional CF from the weather of the target month.
- **Predict**: test whether past observations alone can forecast the CF 1 to 3 months ahead.

## Data

| Source | Content | Period |
|---|---|---|
| MERRA-2 (hourly, ~50 km grid) | surface and 50 m winds (u, v), surface air density, grid point-region mask | 2010-2019 |
| Observed CF (RTE, regional, monthly) | onshore wind capacity factor | 2014-2021 |

Common period: 2014-2019, 12 regions x 72 months = **864 observations** (Corsica is not in the data).

The data files are not included in the repository. Place them in a `data/` folder with the names used in the notebook:

```
data/
├── mask_datagouv_french_regions_merra2_Nx_France.nc
├── merra2_area_selection_output_<variable>_merra2_2010-2019.nc   (5 variables)
└── reseaux_energies_capacityfactor_wind-onshore.csv
```

## Method

1. **Physical features from hourly winds**: wind power density, direction, and a physical CF (`cf_phys`) obtained by applying a generic power curve (3 / 12 / 25 m/s, 100 m hub) *before* averaging by region and month.
2. **Evaluation on anomalies**: the seasonal cycle explains 59 % of the CF variance, so the climatology (train years only) is removed from the target and from the seasonal features. Models predict the anomaly, and the climatology is added back.
3. **Baselines**: climatology, raw physics, physics with a linear calibration per region.
4. **Models**: Ridge, Random Forest, HistGB, SVR, MLP (tuned by grouped CV by year). Chronological split: train 2014-2017, test 2018-2019.
5. **Robustness**: bootstrap over months, ablation of `cf_phys`, power-curve calibration, nested leave-one-year-out CV, leave-one-region-out CV, residual analysis, permutation importance.
6. **Forecasting**: CF predicted from the features and CF anomaly lagged by 1 to 3 months.

## Main results (test 2018-2019)

| Model | RMSE | R² on anomalies |
|---|---|---|
| Climatology | 0.065 | -0.016 |
| Physics (raw) | 0.034 | 0.731 |
| Physics + calibration per region | 0.032 | 0.755 |
| Random Forest | 0.029 | 0.795 |
| HistGB | 0.029 | 0.799 |
| Ridge | 0.027 | 0.822 |
| MLP | 0.027 | 0.826 |
| **SVR** | **0.026** | **0.842** |

- The physics carries most of the signal; ML models improve on it moderately, and Ridge is already close to the non-linear models.
- With only ~24 independent test months, most differences between ML models are not statistically established.
- Nested leave-one-year-out CV: mean RMSE 0.027-0.029 for Ridge, RF and MLP vs 0.061 for the climatology.
- **Forecasting**: with inputs lagged by 1 to 3 months, there is no skill over the climatology (R² on anomalies between -0.27 and +0.06). A real weather forecast would be needed.

## Limitations

- Only 2 test years and 6 years in total.
- Regional mean wind is not the wind at the turbines (farm locations and installed capacity unknown).
- MERRA-2 is coarse and biased; the power curve is generic and the hub height is assumed.
- The CF includes curtailment and an evolving fleet, which a weather-only model cannot know.
- Some selected hyperparameters lie on the edge of the search grid.
├── data/                    # input data (not included)
└── README.md
```
