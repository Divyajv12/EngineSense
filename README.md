# EngineSense - Predictive Maintenance & Failure Analysis System

I built EngineSense as a final-year B.Tech Computer Engineering portfolio project to practice sensor data analysis, time-series feature engineering, failure prediction, automated health reporting, and building an interactive monitoring UI. My goal was to put together an end-to-end workflow where engine telemetry goes from raw cycle logs to trained Remaining Useful Life (RUL) models, automated alert scripts, and a live monitoring dashboard.

## Dataset and Sensor Mapping

I used the **FD001** subset of the NASA C-MAPSS Turbofan Engine Degradation dataset (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`), which contains 100 training engines run to failure and 100 test engines stopped prior to failure under one operating condition.

Important note on scope: C-MAPSS is a **turbofan** simulation dataset, not a diesel or reciprocating engine dataset. The monitoring ideas (baseline drift tracking, rolling statistics, engine-grouped validation, and threshold plus ML alerts) transfer directly to industrial engine diagnostics, though the exact physical channels differ. C-MAPSS also has no vibration column and no direct fuel-rate (L/hr) column, so I mapped the real sensors available and kept anything simulated strictly separate:

- **Engine temperature:** `s2` (`T24` LPC outlet temp) and `s3` (`T30` HPC outlet temp)
- **Exhaust temperature:** `s4` (`T50` LPT outlet temp)
- **Pressure:** `s7` (`P30` HPC outlet total pressure) and `s11` (`Ps30` HPC static pressure)
- **RPM / operating speed:** `s8` (`Nf` fan speed) and `s9` (`Nc` core speed)
- **Fuel indicator:** `s12` (`phi`, ratio of fuel flow to `Ps30`, used as a fuel-flow ratio signal rather than raw consumption)
- **Vibration:** Not present in C-MAPSS. Excluded from all ML training and evaluation. In the Streamlit dashboard (`app/app.py`), a small **simulated** vibration stream is generated and explicitly labeled `[Simulated]` so it is never confused with real sensor data.

After checking variance across FD001, I dropped the 6 constant sensors (`s1`, `s5`, `s10`, `s16`, `s18`, `s19`) and kept the remaining 15 active sensors.

## Project Structure

```text
EngineSense/
  data/         raw C-MAPSS FD001 files (not committed; see data/README.md)
  notebooks/    01_eda.ipynb, 02_time_series.ipynb, 03_models.ipynb
  src/          data_loader.py, features.py, train.py, evaluate.py, alerts.py, report.py
  matlab/       signal_analysis.m and engine_1_sample.csv
  app/          app.py (Streamlit monitoring dashboard)
  reports/      generated plots, model comparison CSVs, alerts log, and HTML/CSV reports
```

## Model Results

To prevent data leakage across cycles of the same engine, I split `train_FD001` by `engine_id` (80 engines for training, 20 unseen engines for validation) rather than splitting rows randomly. The classification target is whether an engine will fail within the next 30 cycles (`RUL <= 30`), evaluated on validation cycles `>= 30` (`3,490` rows) so all four models are compared on the exact same samples.

| Model | Precision | Recall | F1-score | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | 0.8947 | 0.9323 | 0.9131 | 68 | 42 |
| Random Forest | 0.8752 | 0.9500 | 0.9111 | 84 | 31 |
| Logistic Regression | 0.8252 | 0.9516 | 0.8839 | 125 | 30 |
| LSTM (Keras) | 0.8047 | 0.9306 | 0.8631 | 140 | 43 |

On the validation set, XGBoost gave the best F1-score (`0.9131`) with the fewest false alarms (`68`), just ahead of Random Forest (`0.9111`, higher recall at `0.9500`). The small LSTM (`32` units, up to `15` epochs) scored slightly lower (`0.8631`) because the 60 engineered rolling-mean, rolling-std, and early-baseline-shift features already gave the tree models strong temporal context on this dataset size. For Remaining Useful Life estimation, a Random Forest Regressor (with training RUL capped at 125 cycles) achieved an MAE of `8.19` cycles and RMSE of `11.59` cycles on validation.

When tested on the final cycle of all 100 official `test_FD001` engines (`25` within 30 cycles of failure), the automated alert script (`src/alerts.py`) flagged `22` engines as `CRITICAL`, `4` as `WARNING`, and `74` as `NORMAL`.

## Mapping to the Software Testing & Diagnostics Role

- Python programming -> data loading, feature pipelines, and predictive models in `src/`
- Condition and failure analysis -> per-engine baseline shift tracking and health status classification
- Automation -> automated anomaly checks (`src/alerts.py`) and daily/weekly HTML and CSV reports (`src/report.py`)
- Time-series ML -> rolling window features, RUL estimation, and Keras LSTM sequence modelling
- Algorithm optimization -> engine-level cross-validation, feature selection, and model comparison
- Analytical thinking -> distinguishing gradual degradation drift from sensor noise during EDA
- Develop and deploy tools -> interactive cycle-playback monitoring dashboard in Streamlit (`app/app.py`)

## How to Run

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` inside `data/` (see `data/README.md`).

3. Train all models and save metrics/artifacts to `reports/`:

```bash
python -m src.train
```

4. Run automated alerts and generate a daily or weekly fleet health report:

```bash
python -m src.alerts
python -m src.report --period daily
```

5. Launch the Streamlit dashboard:

```bash
streamlit run app/app.py
```

6. Open the notebooks in `notebooks/` (`01_eda.ipynb`, `02_time_series.ipynb`, `03_models.ipynb`) with Jupyter, or run `matlab/signal_analysis.m` inside MATLAB from the `matlab/` directory.

## What I Would Improve Next

- Extend the pipeline to `FD002`, `FD003`, and `FD004`, where engines operate across multiple flight regimes and fault modes, requiring operating-condition clustering before computing sensor baselines.
- Add unit tests with `pytest` for `data_loader.py`, `features.py`, and `alerts.py` to verify edge cases like missing cycles or short sequences.
- Tune the LSTM window size and architecture further, or try a 1D-CNN, once multi-condition datasets provide more varied sequences.
