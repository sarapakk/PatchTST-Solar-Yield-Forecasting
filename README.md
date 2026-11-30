# Day-ahead PV power forecasting with PatchTST

*Short technical report — one of 17 models (7 machine-learning, 10 deep-learning) evaluated in the same benchmark.*

## Abstract

This report evaluates **PatchTST** for day-ahead forecasting of the hourly AC power of the `power_cittadella` PV plant from numerical weather prediction (NWP) inputs. Four input-feature scenarios (F0–F3) and up to three experiment variants were tested with the same data split, grid search and metrics as the other 16 models of the benchmark. In the main 24-hour setting, the scenario selected on the validation set (**F0**) reaches a test nRMSE of **8.14 %** (R² = 0.850) and **5.75 %** on the external 2026 test. This places PatchTST **9 of 17** on the test set and **6 of 17** on the 2026 test.

## 1. Introduction

Accurate day-ahead forecasts of PV power are needed for scheduling, energy trading and grid operation. The forecast has to be made from weather forecasts only, since measured irradiance of the next day is not available. This benchmark compares classical regression, tree ensembles and modern sequence models under identical conditions, so that differences in error can be attributed to the model rather than to the data or the tuning procedure. This report covers **PatchTST**.

## 2. Model

PatchTST (channel-independent patch Transformer). Each input channel (feature) is split into non-overlapping patches of 4 hours, embedded, and encoded by a shared Transformer encoder (feed-forward size 4·d_model); a flatten + linear head outputs the whole daily profile. All channels are processed in one encoder call by reshaping `(B, L, F) → (B·F, L)`.

One sample is one complete day, given as a sequence of hourly feature vectors; the network outputs one power value per hour (sequence-to-sequence).

## 3. Experimental setup

**Data.** Hourly measurements of the plant and NWP forecasts, October 2022 – December 2025 for development, plus 1 Jan – 5 Feb 2026 (35 days) as an external temporal test that is never used for training or model selection. Quality control removes days with more than 2 missing daylight hours, interpolates short gaps, clips negative physical values and sets night-time power to zero.

**Split.** Inside every month the days are randomly divided (seed 42) into 80 % training (861 days), 10 % validation (97 days) and 10 % test (135 days). Inputs and target are standardised with statistics of the training set only.

**Input scenarios.**

| Scenario | Inputs |
|---|---|
| F0 | forecast plane-of-array irradiance (`G_tilted_HDKR_forecast`), forecast temperature (`temp_fore`) |
| F1 | F0 + sun elevation and azimuth |
| F2 | F0 + total, low, medium and high cloud cover |
| F3 | F0 + sun position + cloud cover |

**Variants.** *24-hour*: the full day is the input and output sequence, night predictions are set to zero. *16-hour*: only 05:00–20:00 UTC is modelled. *Historical irradiance*: training and validation use the measured plane-of-array irradiance instead of the forecast one, while the test uses the forecast (real day-ahead conditions).

**Training.** Huber loss, NAdam optimiser, gradient clipping (max-norm 1), `ReduceLROnPlateau` (factor 0.5, patience 4), early stopping (patience 15, max 2000 epochs). Exhaustive grid search on the validation set, selection by lowest validation RMSE, then retraining on the training set with seed 42. Grid (360 configurations per scenario): `Patch_Len` [4]; `D_Model` [32, 64]; `N_Heads` [4, 8]; `Num_Layers` [1, 2]; `Dropout` [0.0, 0.1, 0.2]; `Batch_Size` [16, 32, 64]; `LR` [0.05, 0.01, 0.005, 0.001, 0.0005].

**Metrics.** RMSE, MAE and MBE are normalised by the nominal power (605) and reported as nRMSE, nMAE and nMBE in %. R² and MASE (MAE relative to one-step persistence) are also given. All metrics are computed on daylight hours 05:00–20:00 UTC.

## 4. Results

### 4.1 Main results (24-hour variant)

| Scenario | Val nRMSE | Test nRMSE | Test nMAE | Test nMBE | Test R² | Test MASE | 2026 nRMSE | 2026 nMAE | 2026 R² |
|---|---|---|---|---|---|---|---|---|---|
| **F0** | 7.34 | 8.14 | 4.58 | 0.94 | 0.850 | 0.698 | 5.75 | 2.66 | 0.799 |
| F1 | 7.36 | 8.15 | 4.53 | 0.91 | 0.850 | 0.690 | 5.52 | 2.51 | 0.814 |
| F2 | 7.48 | 8.00 | 4.65 | 0.81 | 0.856 | 0.708 | 6.16 | 3.10 | 0.769 |
| F3 | 7.47 | 8.26 | 4.63 | 1.26 | 0.846 | 0.707 | 6.18 | 2.98 | 0.767 |

*Errors in % of nominal power. Bold: scenario selected on the validation set.*

Selected hyperparameters: **F0** Batch_Size=16, D_Model=64, Dropout=0.0, LR=0.005, N_Heads=4, Num_Layers=1, Patch_Len=4; **F1** Batch_Size=16, D_Model=32, Dropout=0.0, LR=0.01, N_Heads=4, Num_Layers=1, Patch_Len=4; **F2** Batch_Size=16, D_Model=32, Dropout=0.0, LR=0.01, N_Heads=4, Num_Layers=2, Patch_Len=4; **F3** Batch_Size=16, D_Model=64, Dropout=0.0, LR=0.05, N_Heads=4, Num_Layers=1, Patch_Len=4.

### 4.2 Effect of the input features

Compared with F0, adding the sun position (F1) gives practically no change on the test set, adding cloud cover (F2) gives an improvement of 0.14 percentage points (pp), and adding both (F3) gives a deterioration of 0.11 percentage points (pp). The four scenarios lie within 0.26 pp of each other, so the forecast irradiance and temperature already carry most of the information. The best test scenario is **F2** and the best 2026 scenario is **F1**, which shows that the ranking of the scenarios is not stable across test periods.

The test error is on average 0.72 pp higher than the validation error, a sign of some over-fitting to the validation set during the grid search.

### 4.3 Comparison of the variants

| Variant | Scenario (selected on validation) | Val nRMSE | Test nRMSE | Test R² | 2026 nRMSE |
|---|---|---|---|---|---|
| 24-hour | F0 | 7.34 | 8.14 | 0.850 | 5.75 |
| 16-hour (daylight only) | F0 | 7.26 | 8.21 | 0.848 | 5.61 |
| Historical irradiance | F1 | 3.76 | 9.66 | 0.789 | 6.44 |

Restricting the model to daylight hours (16-hour variant) changes the test nRMSE by +0.07 pp, i.e. modelling the night hours is neither a help nor a burden. Training on measured irradiance gives a much lower validation error (3.76 %) but a higher test error (9.66 %, +1.52 pp versus the 24-hour variant). The model learns the relation between *measured* irradiance and power, and does not learn to correct the errors of the irradiance forecast that it receives at test time. Training on forecast inputs is therefore the better choice for day-ahead use.

### 4.4 Comparison with the other models

For every model, the scenario with the lowest validation nRMSE is taken (24-hour variant), so the comparison does not use test information. Models are sorted by test nRMSE.

| Rank | Model | Type | Scenario | Test nRMSE | Test R² | 2026 nRMSE | 2026 rank | Grid-search time |
|---|---|---|---|---|---|---|---|---|
| 1 | Ridge Regression | ML | F0 | 7.93 | 0.858 | 6.28 | 12 | 109 s |
| 2 | Lasso | ML | F0 | 7.93 | 0.858 | 6.48 | 14 | 29 min |
| 3 | LightGBM | ML | F3 | 7.94 | 0.858 | 5.66 | 3 | 3 min |
| 4 | Random Forest | ML | F3 | 7.96 | 0.857 | 5.91 | 7 | 26 s |
| 5 | GRU | DL | F3 | 8.00 | 0.855 | 5.62 | 2 | 24 min |
| 6 | XGBoost | ML | F3 | 8.01 | 0.855 | 5.75 | 5 | 15 min |
| 7 | Mamba | DL | F3 | 8.02 | 0.855 | 5.60 | 1 | 2.2 h |
| 8 | Linear Regression | ML | F0 | 8.03 | 0.855 | 6.62 | 16 | 4 s |
| **9** | **PatchTST** | DL | F0 | **8.14** | 0.850 | **5.75** | 6 | 87 min |
| 10 | minLSTM | DL | F2 | 8.15 | 0.850 | 5.68 | 4 | 58 min |
| 11 | LSTM | DL | F3 | 8.18 | 0.849 | 6.09 | 10 | 32 min |
| 12 | Support Vector Regression (SVR) | ML | F0 | 8.20 | 0.848 | 6.61 | 15 | 10 s |
| 13 | Transformer | DL | F3 | 8.23 | 0.847 | 6.39 | 13 | 64 min |
| 14 | minGRU | DL | F3 | 8.32 | 0.844 | 6.00 | 9 | 37 min |
| 15 | Temporal CNN | DL | F3 | 8.34 | 0.843 | 6.19 | 11 | 55 min |
| 16 | Autoformer | DL | F3 | 8.35 | 0.843 | 6.00 | 8 | 96 min |
| 17 | TimesNet | DL | F3 | 8.51 | 0.837 | 6.76 | 17 | 2.7 h |

All 17 models lie within 0.58 pp of each other on the test set. The mean test nRMSE is 8.00 % for the machine-learning models and 8.22 % for the deep-learning models. PatchTST is 0.21 pp behind the best model (Ridge Regression, 7.93 %). Note that the 2026 test covers only 35 winter days with low production, which most likely explains why its nRMSE is lower than that of the test set; it is a check of generalisation to a new period rather than a full-year evaluation.

## 5. Conclusions

- With the scenario selected on validation (F0), PatchTST reaches a test nRMSE of 8.14 % (R² = 0.850) and 5.75 % on the 2026 test, rank 9/17 and 6/17 respectively.
- The choice of input scenario has a small effect (0.26 pp between the best and the worst scenario): forecast irradiance and temperature are the dominant inputs.
- Training on measured instead of forecast irradiance increases the day-ahead error, so the model should be trained on forecast inputs.
- Modelling only daylight hours gives practically the same error as the full day.
- The full grid search for one scenario took about 87 min (GPU).

> **Note:** the Monte Carlo script is available but its results are not included.
