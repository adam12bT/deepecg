---
title: SleepOps EEG
emoji: 🌙
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CS495 Sleep–Wake Segmentation and Awakening Forecasting from EEG

The project also runs as **SleepOps**, with a React EEG dashboard, tracked training, a validation-gated registry, a FastAPI service, and Prometheus monitoring. See the [MLOps guide](MLOPS.md) for commands to train, serve, promote, and roll back a release.

The [Hugging Face guide](HUGGING_FACE.md) covers the hosted app, private training-data bucket, and DVC commands for restoring the archive.

## Train the two-stage model

The DVC-managed archive is schema v2: 153 Sleep-EDF nights from 78 people with expert Wake/N1/N2/N3/REM labels. It is the default for local, cloud, and Admin training.

1. Train locally with `python -m sleepops train`, or run **SleepOps cloud training** from GitHub Actions. `Sleep_Stage_Awakening_Training_Colab.ipynb` is the Colab route.
2. In the Admin app, use **Train a model** and select the original dataset or any stage-labelled version of it.
3. A completed run is a candidate until it passes the validation gates and is promoted.

`Sleep_EDF_Wake_Up_Prediction_Colab.ipynb` prepares archives. It can add stage labels to an older schema-v1 archive or rebuild features from raw recordings.

To prepare additional people, set `UPGRADE_EXISTING_ARCHIVE = False` and rebuild from raw data. Sleep Telemetry is included by default (44 recordings from 22 people). HMC is optional: set `INCLUDE_HMC = True` to download approximately 12.9 GB. Its `EEG C4-M1` signal is sampled at 256 Hz and is resampled to 100 Hz; the archive retains each recording's actual source, channel, and native sampling rate. Do not treat HMC as `EEG Fpz-Cz`.

When adding the rebuilt archive in Admin, new recordings are appended to training only. Existing validation and test cohorts remain fixed, preventing the added people from leaking into held-out evaluation. More data may help, but only a model that improves on the unchanged evaluation and passes promotion gates should replace the current release.

## Run the React dashboard

Start the bundled dashboard and API with `docker compose up --build --wait`, then open `http://127.0.0.1:8501`. For local development, use Node 24 and Python 3.11 or newer. Start the API from the project root.

```sh
python -m pip install -e '.[api]'
python -m uvicorn sleepops.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, run `npm ci --prefix frontend` and `npm run dev --prefix frontend`. In PowerShell, use `npm.cmd` if script execution policy blocks `npm`.

Select a held-out recording and window end, or upload one raw, unscaled feature window as a numeric `.npy` or a headerless `.csv`. It must have 60 rows (30 minutes) and 11 columns. Put the oldest 30-second epoch first and end the last row at the prediction time. Use the same EEG channel and per-epoch features as the preprocessing notebook, in this column order.

```text
delta_log_power, theta_log_power, alpha_log_power, sigma_log_power, beta_log_power,
delta_relative_power, theta_relative_power, alpha_relative_power, sigma_relative_power, beta_relative_power,
log_rms
```

The demo loads the training means and scales from the checkpoint. It also shows the five-class stage timeline. When the final epoch crosses the 0.5 sleep threshold, it shows the probability of a sustained awakening within 15, 30, and 60 minutes. Every inference window contains only 60 completed epochs ending at prediction time.

## Evaluation files

- `artifacts/test_metrics.json` records the held-out metrics, confusion matrices, sample counts, and plot probabilities.
- `artifacts/heldout_forecast.png` compares the forecast and training-class prior for one window from an unseen recording.
- `artifacts/training_log.json` records the training and validation losses and the selected checkpoint epoch.

Detection is evaluated once per scored epoch around the sleep period. Forecasting is evaluated on eligible windows whose final epoch is expert-scored Sleep and whose outcome can be determined from the available annotations.

## Results

The active release is `2903c9f2ad6741e081d41791938f83df`, trained on an NVIDIA GeForce RTX 3060 Laptop GPU with PyTorch 2.6.0+cu124. A causal CNN–Transformer classifies the sleep stage of each epoch from that epoch and up to 59 earlier ones (30 minutes). A second causal CNN–Transformer uses the EEG features and the five stage probabilities to forecast one of four outcomes: awakening in 0–15, 15–30, or 30–60 minutes, or no awakening within 60 minutes. Adding these gives the chance of awakening within 15, 30, or 60 minutes. Validation selected classifier epoch 5 and forecaster epoch 5. The test split contains 16 people and 32 recordings.

| Task and method (test) | Balanced accuracy | Macro F1 | Four-outcome log loss | Within-hour Brier |
|---|---:|---:|---:|---:|
| Five stages · 30-minute model | 0.7630 | 0.7529 | | |
| Five stages · previous 5-minute model | 0.7279 | 0.7272 | | |
| Sleep/wake · 30-minute model | 0.9197 | 0.9272 | | |
| Sleep/wake · previous 5-minute model | 0.9061 | 0.9133 | | |
| Sleep/wake · logistic regression | 0.8565 | 0.8579 | | |
| Forecast · 30-minute model | | | 1.1578 | 0.2289 |
| Forecast · previous 5-minute model | | | 1.1732 | 0.2353 |
| Forecast · training class distribution | | | 1.2134 | 0.2523 |

The previous model predicted 13 five-minute bins; its probabilities were summed into the four outcomes for this comparison. Log losses for 13 bins and for four outcomes are not comparable with each other.

The test AUROC for awakening within 15, 30, and 60 minutes is 0.656, 0.670, and 0.673, where 0.5 is chance. The forecast carries real but modest information. N1 is the hardest stage, with a test recall of 44%; REM recall is 86%.

Detection counted 40,460 test epochs. Rows are true labels and columns are predictions, in Wake, Sleep order.

- 30-minute model `[[11595, 1742], [814, 26309]]`
- Logistic regression `[[10700, 2637], [2423, 24700]]`

### Choosing the history length

Three history lengths were trained with three random seeds each and scored on validation. The table shows averages.

| History | Four-outcome log loss | Sleep/wake balanced accuracy | Stage macro F1 |
|---|---:|---:|---:|
| 5 minutes | 1.1819 | 0.8901 | 0.7248 |
| 15 minutes | 1.1815 | 0.9069 | 0.7387 |
| 30 minutes | 1.1794 | 0.9183 | 0.7417 |

Thirty minutes was best on average. The gain is clear for sleep/wake and small for the forecast, where differences between seeds are about as large as differences between lengths. The released model is the best of the three 30-minute seeds on validation (seed 2). The test people were also used to report earlier models, so they are not a completely fresh sample.

Windows near the start of a recording have less than 30 minutes of history. Evaluation scores them with what is available; the API and dashboard need a full 30-minute window.

## Data attribution

The Sleep-EDF features and held-out demo windows are derived from Bob Kemp’s Sleep-EDF Database Expanded, version 1.0.0, made available under the Open Data Commons Attribution License v1.0. [PhysioNet dataset and citations](https://physionet.org/content/sleep-edfx/1.0.0/) · [Dataset DOI](https://doi.org/10.13026/C2X676) · [License terms](https://opendatacommons.org/licenses/by/1-0/). Optional HMC features are derived from the [Haaglanden Medisch Centrum sleep staging database](https://physionet.org/content/hmc-sleep-staging/1.1/), licensed under CC BY 4.0.
