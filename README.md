# AISE 4010 Group 06: Deep Learning for Mean-Reversion Forecasting and Statistical Arbitrage on Equity Pairs

## Problem

Can market dispersion (the cross-sectional spread of daily stock returns) help identify which equity-pair dislocations mean-revert?

The project has two parts:

1. **Dispersion forecasting:** Predict next-day Nasdaq-100 return dispersion from the previous 20 trading days. A MLP, CNN, RNN, LSTM, GRU, TCN and Transformer are compared against seven statistical baselines, including HAR-X.
2. **Peer mean reversion:** Build dynamic peer pairs, hedge-ratio spreads and z-scores. Flag dislocations (|z| >= 2) and predict whether they revert before breaking down (triple-barrier label). Dispersion is tested as an extra input (observed, forecast, and an oracle diagnostic), and a cost-aware trading simulation is run.

All splits are chronological; the last 3 years are used for test, the 3 before that for validation, and the rest up to 2010 for training: train: 2010-01-04 to 2019-07-03, validation: 2019-07-05 to 2022-08-31, test: 2022-09-01 to 2025-11-05.

## Dataset / source

Daily OHLCV data for 102 Nasdaq-100 tickers, 1985-01-31 to 2025-11-05 (681,049 rows). Three CSV files are used:

| File | Contents |
|---|---|
| `nasdaq100_latest_raw_data.csv` | Date, Company (ticker), Open, High, Low, Close, Adj_Close, Volume, Dividends, Stock_Splits |
| `nasdaq100_latest_symbols.csv` | Ticker, Company_Name |
| `nasdaq100_latest_ticker_info.csv` | Ticker, Company_Name, Sector, Industry, First_Available_Date, ... |

Source: <https://www.kaggle.com/datasets/kpatel528/nasdaq-100-daily-stock-data-19852025>

## Setup

Requires Python 3.9-3.12 (tested on 3.12.15). TensorFlow 2.18.1 does not support newer versions.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested package versions: numpy 2.0.2, pandas 2.2.3, scikit-learn 1.5.2, tensorflow 2.18.1. The notebook checks these in its second code cell and flags mismatches.

## Data placement

Put the three CSV files in the **repository root**, next to the notebook (the notebook reads them with relative paths):

```
AISE4010_Project_Group06.ipynb
requirements.txt
nasdaq100_latest_raw_data.csv
nasdaq100_latest_symbols.csv
nasdaq100_latest_ticker_info.csv
```

If the data is not included in the repo, download it from the source above first.

## Exact run order

1. Complete Setup and Data placement above.
2. Open `AISE4010_Project_Group06.ipynb` in Jupyter or VS Code and select the Python 3.12 environment as the kernel.
3. Run **Cell 0** (environment check and `pip install -r requirements.txt`), then **restart the kernel**.
4. Choose **Run All**, which executes every cell from the top, in order. Do not run cells out of order or skip any. An earlier out-of-order run left stale variables and silently shrank the peer test set to 482 events. Cell 98 now guards against this.
5. The notebook runs in this order:

| Cells | Stage |
|---|---|
| 0-25 | Data audit, return panel, dispersion measures, chronological split, EDA |
| 26-32 | Statistical baselines (Persistence, Mean, Rolling, EWMA, AR(20), HAR, HAR-X) |
| 33-52 | MLP and CNN, with grid searches |
| 53-69 | RNN, LSTM, GRU, TCN, GRU grid search, checkpoint (`artifacts/demo2`) |
| 70-75 | Standalone Transformer for dispersion (`artifacts/demo3`) |
| 76-101 | Peer selection, hedge ratios, spreads, dislocations, original mean-reversion experiment and held-out test |
| 102-110 | Repaired experiment (triple-barrier), lookback grid, dispersion ablation, walk-forward, locked test, trading simulation |
| Final markdown | Conclusions and limitations |

The cell numbers are the labels in the code comments.

## Expected runtime

About 45-60 minutes end to end on a CPU-only Windows laptop, based on the cell timers (the longest cell is the repaired-experiment architecture comparison, about 15 minutes). No GPU is required. Results vary by about +/-0.005 AUC across runs and hardware, even with seed 42.

## Outputs / artifacts

Running the notebook writes to `artifacts/`:

- `artifacts/demo2/`: saved candidate models (`.keras`) with training histories, scalers, `hpo_trials.csv`, `validation_comparison.csv`, `validation_predictions.csv`, `validation_regimes.csv`, `selected_config.json`, `environment.json` and `demo2_conclusion.md`.
- `artifacts/demo3/standalone_transformer/`: the locked dispersion Transformer and its scalers.
- `artifacts/peer_research/`: peer, spread, event and prediction files, plus `repaired_experiment/`.

## Key results

- **Dispersion:** the 9-parameter HAR-X benchmark matches or beats every neural model (validation MAE 0.004365, test 0.004714).
- **Mean reversion:** reframing the target as a triple-barrier outcome lifted test ROC-AUC from about 0.51 to about 0.68. A logistic regression on engineered features performs as well as the best deep models.
- **Dispersion as a feature** did not significantly improve the identification of mean-reverting dislocations, even with an oracle.
- **Trading:** the edge is positive before costs but does not survive 10 bps per leg.

See the Conclusions section at the end of the notebook for details and limitations.

## Final commit

`FINAL_COMMIT_HASH: 6cdceef`
