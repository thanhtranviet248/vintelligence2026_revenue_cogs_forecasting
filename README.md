# Daily Revenue and COGS forecasting

Company-level forecast of **Revenue** and **COGS** for each of 548 days, from 2023-01-01 to 2024-07-01, based on history from 2012-07-04 to 2022-12-31 (3,833 days).

The pipeline has 4 steps that run in sequence. The final results are the submission file [submission/submission.csv](submission/submission.csv) and an interactive HTML report, [reports/pipeline_report.html](reports/pipeline_report.html), which covers every step from the problem statement to the limits of the model. A Vietnamese copy is at [reports/pipeline_report_VN.html](reports/pipeline_report_VN.html).

## Key results

| Item | Value |
|---|---|
| Final Revenue model | `ens_top3`: average of 3 hybrid models (XGBoost, LightGBM, bottom-up LightGBM by category) |
| Final COGS model | Revenue forecast × forecast of the COGS/Revenue ratio |
| nRMSE in cross-validation (F1, F2, F4) | 0.252 |
| nRMSE on the holdout (2021-07-02 → 2022-12-31) | 0.248 |
| MAPE on the holdout | 19.1% |
| Error of monthly totals on the holdout (monthly WAPE) | 7.4% |
| "Repeat last year" benchmark on the holdout | nRMSE 0.356 |

nRMSE = RMSE ÷ mean of the actual values.

## Method

- **Only information known in advance.** The horizon is 548 days, so no lag features are used. All 34 features can be computed from the calendar: day/week/month, position in the month, Tet (Lunar New Year) and public holidays, and the promotion calendar projected into the future.
- **Hybrid model: yearly base level × within-year shape.** The yearly base level is extrapolated separately; tree models learn the shape index (revenue ÷ base level).
- **17 candidate models** in 5 groups: benchmarks, time series (ETS, SARIMAX, Prophet), direct ML, hybrid (ridge, LightGBM, XGBoost, CatBoost, MLP, bottom-up by category) and ensembles.
- **Rolling-origin validation**, where each fold forecasts exactly 548 days, as in the real task:

| Fold | Forecast origin | Role |
|---|---|---|
| F1 | 2015-12-31 | Model selection |
| F2 | 2017-06-30 | Model selection |
| F3 | 2018-12-31 | Reported only (contains the 2019 structural break) |
| F4 | 2019-12-31 | Model selection |
| HOLDOUT | 2021-07-01 | Final evaluation, not used for selection or tuning |

## Folder structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/          Input data (do not edit)
├── script/        Pipeline source code
├── outputs/       Intermediate results written by the scripts
├── reports/       HTML report
└── submission/    Submission file
```

### `data/`: input data

| File | Contents | Rows |
|---|---|---|
| [sales.csv](data/sales.csv) | **Target variables**: Date, Revenue, COGS by day | 3,833 |
| [orders.csv](data/orders.csv) | Orders | 646,945 |
| [order_items.csv](data/order_items.csv) | Product lines within orders | 714,669 |
| [payments.csv](data/payments.csv) | Payments | 646,945 |
| [shipments.csv](data/shipments.csv) | Shipments | 566,067 |
| [returns.csv](data/returns.csv) | Returns | 39,939 |
| [reviews.csv](data/reviews.csv) | Reviews | 113,551 |
| [customers.csv](data/customers.csv) | Customers | 121,930 |
| [products.csv](data/products.csv) | Products and categories | 2,412 |
| [geography.csv](data/geography.csv) | Geography | 39,948 |
| [inventory.csv](data/inventory.csv) | Inventory by snapshot period | 60,247 |
| [promotions.csv](data/promotions.csv) | Promotion calendar | 50 |
| [web_traffic.csv](data/web_traffic.csv) | Daily web traffic | 3,652 |

The models directly use only `sales.csv`, `promotions.csv` and revenue by category (aggregated from `orders`, `order_items` and `products`). The other tables are used for EDA.

### `script/`: source code

| File | Role |
|---|---|
| [01b_quality.py](script/01b_quality.py) | Step 1b: data quality checks on all 13 files (missing values, duplicates, valid ranges, foreign keys, date order, Revenue outliers) |
| [01_eda.py](script/01_eda.py) | Step 1: load and reconcile the data; analyse trend, seasonality, Tet, promotions and categories |
| [02_backtest.py](script/02_backtest.py) | Step 2: train 17 models on 5 folds, score them and select the model |
| [03_final_forecast.py](script/03_final_forecast.py) | Step 3: retrain on all data, forecast, and write the submission file and the model explanation data |
| [04_report.py](script/04_report.py) | Step 4: build the 11-page HTML report from the results of the steps above |
| [05_report_vi.py](script/05_report_vi.py) | Translate the finished report into Vietnamese using the dictionary [i18n/report_vi.json](script/i18n/report_vi.json); `--missing` lists text that has no translation yet |
| [common.py](script/common.py) | Shared code: paths, data loading, feature creation, metrics, colour palette |
| [models.py](script/models.py) | Model definitions and `run_all`, which runs all of them on one fold |
| [report.py](script/report.py) | HTML builder: CSS, paging, tables, metric tiles, Plotly chart layout |

### `outputs/`: intermediate results

| File | Written by | Contents |
|---|---|---|
| [quality_facts.json](outputs/quality_facts.json) | 01b | Quality check counts (passed, warnings, failures, outlier days) |
| [quality_sections.json](outputs/quality_sections.json) | 01b | HTML content of the Data & Quality sections, used by the report |
| [eda_facts.json](outputs/eda_facts.json) | 01 | EDA figures |
| [eda_sections.json](outputs/eda_sections.json) | 01 | HTML content of the EDA sections, used by the report |
| [category_daily.csv](outputs/category_daily.csv) | 01 | Revenue and COGS by day × category |
| [backtest_metrics.csv](outputs/backtest_metrics.csv) | 02 | Metrics for each target × model × base-level method × fold |
| [lgb_tuning.csv](outputs/lgb_tuning.csv) | 02 | LightGBM parameter grid results |
| [model_selection.json](outputs/model_selection.json) | 02 | Selected model, ranking, ensemble, COGS strategy |
| [preds/](outputs/preds/) | 02 | `{Revenue,COGS,Ratio}_{fold}.csv`: actuals and the forecasts of every model; `_raw.pkl`: cache for `--reuse` |
| [final_forecast.csv](outputs/final_forecast.csv) | 03 | Final forecast, member models, base level, 80% band |
| [explain_importance.csv](outputs/explain_importance.csv) | 03 | Feature importance (gain, TreeSHAP, permutation) |
| [explain_dependence.csv](outputs/explain_dependence.csv) | 03 | TreeSHAP contribution by feature value |
| [explain_shap_forecast.csv](outputs/explain_shap_forecast.csv) | 03 | TreeSHAP contributions over the forecast period |
| [explain_components.csv](outputs/explain_components.csv) | 03 | Forecast decomposed by group of seasonal factors |
| [explain_levels.csv](outputs/explain_levels.csv) | 03 | Yearly base level of each target |
| [explain_coefs.csv](outputs/explain_coefs.csv) | 03 | Log-linear model coefficients (promotions, start/end of month) |

### `reports/` and `submission/`

| File | Contents |
|---|---|
| [reports/pipeline_report.html](reports/pipeline_report.html) | Self-contained 11-page interactive report (open it directly in a browser, no network needed) |
| [reports/pipeline_report_VN.html](reports/pipeline_report_VN.html) | Vietnamese copy of the same report |
| [submission/sample_submission.csv](submission/sample_submission.csv) | Sample file supplied with the task |
| [submission/submission.csv](submission/submission.csv) | **Submission file**: 548 rows with columns Date, Revenue, COGS |

## How to run

Requires Python 3.12.

```bash
pip install -r requirements.txt

cd script
python 01_eda.py              # tens of seconds
python 01b_quality.py         # data quality checks, tens of seconds
python 02_backtest.py         # slowest step: trains every model on 5 folds
python 03_final_forecast.py
python 04_report.py           # writes reports/pipeline_report.html
python 05_report_vi.py        # writes reports/pipeline_report_VN.html
```

- Run the steps in this order: each one reads the previous steps' results from `outputs/`.
- `python 02_backtest.py --reuse` repeats model selection from `outputs/preds/_raw.pkl` without retraining.
- If you change only the text or look of the report, rerun just `04_report.py` and then `05_report_vi.py`. New or changed English text stays in English in the Vietnamese copy until it is added to `script/i18n/report_vi.json` (`python 05_report_vi.py --missing` lists it).
- On Windows, if the console reports an encoding error when printing special characters, set `PYTHONIOENCODING=utf-8` before running.

## Report

[pipeline_report.html](reports/pipeline_report.html) has 11 pages. Move between them with the sidebar or the ← → keys:

1. Executive Summary
2. Problem Statement
3. Data & Quality
4. Exploratory Data Analysis
5. Modelling Strategy
6. Data Split
7. Feature Engineering
8. Models & Results
9. Model Explainability
10. Final Model & Forecast
11. Limitations & Notes

## Limits to know about

- Daily error is still large (holdout MAPE 19.1%); the forecast is more reliable for monthly totals (off by about 7.4%). On the holdout the model forecast 6.2% below the actual values.
- The 2023–2024 base level is an extrapolation; a structural break like the one in 2019 would not be predicted.
- The future promotion calendar is an assumption, projected from programmes that recurred in the past.
- The 80% band is an empirical band from backtest errors, not a statistical confidence interval.

See page 11 of the report for details.
