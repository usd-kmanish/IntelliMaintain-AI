# Results and Evaluation

All numbers below were verified against the live Databricks workspace (SQL queries over Unity Catalog tables, model-artifact inspection, and index queries) on **2026-11-29**. Notebook exports in this repository contain no saved cell outputs; nothing in this document is fabricated or extrapolated.

## 1. Data pipeline validation

| Check | Expected | Verified |
| --- | --- | --- |
| Bronze rows (`bronze.sensor_raw`) | 1,516,948 | 1,516,948 ✓ |
| Silver rows (`silver.sensor_cleaned`) | 1,516,948 | 1,516,948 ✓ |
| Bronze → Silver row parity | equal | equal ✓ |
| Silver schema | 22 columns | 22 ✓ (15 sensor + 7 ingestion/provenance/quality) |
| Feature table columns (`gold.sensor_features`) | 60 | 60 ✓ (22 silver + 3 label/segment + 35 rolling) |
| Model feature matrix (Isolation Forest) | 50 features | 50 ✓ (per `isolation_forest_config.json`) |

## 2. Documented failure-event labelling (`gold.sensor_labeled`)

- Total rows: 1,516,948 (Feb 1 – Sep 1 2020, MetroPT-3 Air Production Unit)
- Labelled as documented failure: **29,954** (1.97%) — unlabelled: 1,486,994
- Per-event record counts:

| Event | Window | Rows |
| --- | --- | --- |
| F1 | Apr 18 2020 | 8,657 |
| F2 | May 29–30 2020 | 2,360 |
| F3 | Jun 5–7 2020 | 17,315 |
| F4 | Jul 15 2020 | 1,622 |

> Interpretation: unlabelled records are **not confirmed healthy** — they are simply outside the four documented maintenance event windows.

## 3. Isolation Forest

- Training population: **February 2020**; validation/calibration population: **March 2020** (230,448 feature rows)
- Threshold: **0.7094** (99.5th percentile of March anomaly scores); n_estimators 200; 50 features
- Config: `/Volumes/intellimaintain/ml/model_artifacts/isolation_forest_config.json` (model_name `IntelliMaintain_IsolationForest`-family config, verified fields: model_name, training_month, validation_month, threshold, threshold_percentile, anomaly_score_definition, features)
- MLflow: parameters, metrics and artifacts logged in `03_feature_engineering_model_prep/02_model_dataset_preparation.ipynb`
- **No persisted Isolation Forest prediction table exists** in the workspace — March 2020 anomaly counts were reported interactively and are not independently reproducible from a stored artifact.

## 4. LSTM Autoencoder

- Sequences: 60 timesteps × 7 continuous sensors; scaler fit on training data only
- Trained February 2020; threshold calibrated on March 2020 (percentiles 90–99.9 analysed)
- **Test evaluation population (kept separate): April–September 2020** — `gold.lstm_test_predictions`, **211,625 sequence rows**, of which **5,944 positive** sequence labels

| Model | Precision | Recall | F1 | Anomaly flags |
| --- | --- | --- | --- | --- |
| LSTM Autoencoder | 57.29 | 94.43 | 71.31 | 9,798 |

## 5. CNN Autoencoder

- Same sequence construction, months, and test population as the LSTM (defined in `04_predictive_models/03_lstm_cnn_test_evaluation_model_comparison.ipynb`)
- **Test evaluation population: April–September 2020** — `gold.cnn_test_predictions`, **211,625 rows**, 5,944 positives

| Model | Precision | Recall | F1 | Anomaly flags |
| --- | --- | --- | --- |
| CNN Autoencoder | 56.26 | 94.43 | 70.51 | 9,977 |

## 6. Model comparison

- Both sequence models recall 94.43% of documented-failure sequences on the shared Apr–Sep test population; LSTM leads slightly on precision/F1 (57.29/71.31 vs 56.26/70.51)
- The in-notebook comparison cell and the application's Equipment Health dashboard present the same metrics
- The Isolation Forest (March population) is **not directly comparable** to LSTM/CNN (Apr–Sep population) — populations are kept separate by design

## 7. RAG knowledge base

- `ai_search.maintenance_chunks` + index `intellimaintain.ai_search.maintenance_chunks_index` verified queryable (2026-11-29): retrieval test returned the expected sensor-dictionary chunks for maintenance questions
- Chunk metadata includes title, category, sensor_name, content, source

## 8. Agent evaluation — status and gaps

- The LangGraph agent (GPT-OSS-20B via Unity Gateway, tools: `search_maintenance_knowledge`, `get_documented_failure_summary`) was validated interactively during development: tool calling, grounding on retrieved chunks, and SQL aggregation answers all verified working
- **A standalone agent-evaluation notebook and evaluation CSV do not exist in the source workspace.** No quantitative agent-evaluation metrics (e.g., answer accuracy across a question set) are therefore reported — none were measured, and none are fabricated here
- Recommended manual action: build an evaluation question set with expected answers and record results before making quantitative claims about agent quality

## 9. Known gaps and manual actions

1. Notebook exports carry no saved outputs — the verified numbers above come from live artifact checks, not from re-executed notebooks in this export
2. Isolation Forest has no separate training notebook (embedded in Stage 03 notebook 02) and no persisted predictions table
3. No standalone agent-evaluation assets exist (see § 8)
4. CNN artifacts were produced in the combined LSTM/CNN evaluation notebook; if a standalone CNN training notebook is desired, it must be created deliberately and re-executed — not fabricated