# Execution Order and Setup

## Prerequisites

- A Databricks workspace with Unity Catalog; catalog `intellimaintain` with schemas `bronze`, `silver`, `gold`, `ai_search`
- Write access to the catalog schemas and to the volume `/Volumes/intellimaintain/ml`
- A Serverless SQL warehouse (for the application) and an accessible AI Search endpoint
- Notebooks run top-to-bottom; PyTorch-based notebooks install it via `%pip install torch` followed by `dbutils.library.restartPython()`

## Run order

| # | Notebook (repository path) | Prerequisite | Expected output / validation checkpoint |
| --- | --- | --- | --- |
| 0 | `00_environment_validation/00_environment_validation.py` | Catalog + volume exist | All checks pass; gold tables, index, endpoint reachable |
| 1 | `01_data_ingestion_cleaning/01_dataset_ingestion.py` | Raw MetroPT-3 files available | `bronze.sensor_raw` = **1,516,948 rows**, 21 columns |
| 2 | `01_data_ingestion_cleaning/02_data_profiling.py` | Step 1 | Profiling report; no writes |
| 3 | `01_data_ingestion_cleaning/03_data_cleaning_bronze_to_silver.py` | Step 1 | `silver.sensor_cleaned` = **1,516,948 rows**, 22 columns; **row parity bronze = silver** |
| 4 | `02_eda_failure_analysis/01_univariate_analysis.py` | Step 3 | Distributions report |
| 5 | `02_eda_failure_analysis/02_sensor_variable_analysis.py` | Step 3 | Per-sensor statistics |
| 6 | `02_eda_failure_analysis/03_correlation_analysis.py` | Step 3 | Correlation matrices |
| 7 | `02_eda_failure_analysis/04_correlation_validation.py` | Step 6 | Validation statistics |
| 8 | `02_eda_failure_analysis/05_timeseries_analysis.py` | Step 3 | Time-series report |
| 9 | `02_eda_failure_analysis/06_failure_event_analysis.py` | Step 3 | `gold.sensor_labeled` = **1,516,948 rows**; **29,954 labelled / 1,486,994 unlabelled**; F1 8,657 / F2 2,360 / F3 17,315 / F4 1,622 |
| 10 | `03_feature_engineering_model_prep/01_feature_engineering.py` | Step 9 | `gold.sensor_features` = 1,516,948 rows, **60 columns**; `gold.sensor_segmented` = 332 segments |
| 11 | `03_feature_engineering_model_prep/02_model_dataset_preparation.py` | Step 10 | Isolation Forest trained (Feb) + threshold 0.7094 @ 99.5th pct calibrated (Mar); MLflow run logged; config JSON written |
| 12 | `04_predictive_models/01_lstm_autoencoder_training_validation.py` | Step 10 | LSTM trained; validation loss history; artifacts saved to volume |
| 13 | `04_predictive_models/02_lstm_threshold_calibration.py` | Step 12 | Percentile analysis (90/95/99/99.5/99.9); calibration JSON persisted |
| 14 | `04_predictive_models/03_lstm_cnn_test_evaluation_model_comparison.py` | Steps 12–13 | `gold.lstm_test_predictions` + `gold.cnn_test_predictions` = **211,625 rows each**; metrics in RESULTS doc; model comparison table |
| 15 | `05_rag_agent/01_build_maintenance_knowledge_base.py` | Catalog + AI Search endpoint | `ai_search.maintenance_chunks` + index `maintenance_chunks_index` created and queryable |
| 16 | `06_streamlit_app/` | Steps 9, 14, 15 | Deploy as Databricks App with resources bound (see below) |

## Application deployment (Stage 06)

`06_streamlit_app/` contains the exact deployed application files. Deploy with the Databricks Apps service:

1. Create the app from the folder; `app.yaml` defines the Streamlit command and resource bindings
2. Bind the three resources: vector-search index (`intellimaintain.ai_search.maintenance_chunks_index`), llm-endpoint (`system.ai.gpt-oss-20b`), sql-warehouse
3. Grant the app service principal `USE CATALOG`/`USE SCHEMA` + `SELECT` on the gold tables it reads
4. Health-check the app URL after deploy

Dependencies for the app are pinned in `06_streamlit_app/requirements.txt` (authoritative for deployment).

## Notes

- Isolation Forest training and calibration are part of notebook 11 — there is no separate notebook for them in the source workspace.
- CNN training/calibration, CNN test inference/evaluation, and the model comparison are all part of notebook 14.
- The notebooks export without saved outputs; the validation checkpoints above were verified against the live workspace on 2026-11-29.