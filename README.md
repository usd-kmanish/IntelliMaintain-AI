# IntelliMaintain AI

**Predictive and generative maintenance intelligence for the MetroPT-3 Air Production Unit** — an end-to-end Databricks project covering data engineering (Bronze → Silver → Gold), exploratory and failure-event analysis, sensor feature engineering, three anomaly-detection models (Isolation Forest, LSTM Autoencoder, CNN Autoencoder), a RAG knowledge base with a LangGraph agent, and a production Streamlit application.

All pipeline artifacts and metrics in this repository were verified against the live Databricks workspace on **2026-11-29**.

## Repository structure

```text
IntelliMaintain_GitHub_Final/
├── README.md
├── requirements.txt                 # combined notebook + application dependencies
├── .gitignore
├── docs/
│   ├── ARCHITECTURE.md              # medallion layers, tables, models, RAG, application
│   ├── EXECUTION_ORDER.md           # step-by-step run order with validation checkpoints
│   └── RESULTS_AND_EVALUATION.md    # verified metrics, thresholds, populations
├── 00_environment_validation/
│   └── 00_environment_validation.py
├── 01_data_ingestion_cleaning/
│   ├── 01_dataset_ingestion.py
│   ├── 02_data_profiling.py
│   └── 03_data_cleaning_bronze_to_silver.py
├── 02_eda_failure_analysis/
│   ├── 01_univariate_analysis.py
│   ├── 02_sensor_variable_analysis.py
│   ├── 03_correlation_analysis.py
│   ├── 04_correlation_validation.py
│   ├── 05_timeseries_analysis.py
│   └── 06_failure_event_analysis.py
├── 03_feature_engineering_model_prep/
│   ├── 01_feature_engineering.py
│   └── 02_model_dataset_preparation.py
├── 04_predictive_models/
│   ├── 01_lstm_autoencoder_training_validation.py
│   ├── 02_lstm_threshold_calibration.py
│   └── 03_lstm_cnn_test_evaluation_model_comparison.py
├── 05_rag_agent/
│   └── 01_build_maintenance_knowledge_base.py
└── 06_streamlit_app/
    ├── app.py
    ├── app.yaml
    └── requirements.txt
```

\n## Notebook file format\n\nThe notebooks in this repository are exported in **Databricks source format (`.py`)**. They contain Databricks cell separators (`# COMMAND ----------`) and markdown cell markers (`# MAGIC`). GitHub displays them as readable Python source. To use one in Databricks, import the `.py` file into your workspace as a notebook (or use the Databricks Git folder integration). These exports do not include saved cell outputs.\n\n## Pipeline stages

| Stage | Folder | Purpose | Key outputs |
| --- | --- | --- | --- |
| 00 | `00_environment_validation` | Workspace readiness check | Environment report |
| 01 | `01_data_ingestion_cleaning` | Ingestion, profiling, cleaning, Bronze → Silver | `bronze.sensor_raw`, `silver.sensor_cleaned` |
| 02 | `02_eda_failure_analysis` | Univariate, sensor, correlation, time-series, failure-event analysis | `gold.sensor_labeled` |
| 03 | `03_feature_engineering_model_prep` | Rolling features, segmentation, model matrix, Isolation Forest | `gold.sensor_features`, `gold.sensor_segmented` |
| 04 | `04_predictive_models` | LSTM/CNN training, calibration, test evaluation, comparison | `gold.lstm_test_predictions`, `gold.cnn_test_predictions` |
| 05 | `05_rag_agent` | Knowledge base, chunking, embeddings, AI Search index | `ai_search.maintenance_chunks` + index |
| 06 | `06_streamlit_app` | Production Streamlit copilot application | Deployed Databricks App |

## Verified data and model summary

- **Bronze** `intellimaintain.bronze.sensor_raw`: 1,516,948 rows, 21 columns
- **Silver** `intellimaintain.silver.sensor_cleaned`: 1,516,948 rows, 22 columns (row parity with Bronze verified)
- **Gold** `sensor_labeled`: 1,516,948 rows; 29,954 documented-failure records / 1,486,994 without label; events F1 (Apr 18 2020) 8,657, F2 (May 29–30 2020) 2,360, F3 (Jun 5–7 2020) 17,315, F4 (Jul 15 2020) 1,622
- **Gold** `sensor_features`: 1,516,948 rows, **60 columns** (50-feature model subset used by Isolation Forest); `sensor_segmented`: 332 segments
- **Isolation Forest**: trained Feb 2020, validated Mar 2020 (230,448 rows), threshold 0.7094 (99.5th percentile), 50 features, n_estimators 200
- **LSTM Autoencoder** (test Apr–Sep 2020, 211,625 rows, 5,944 positives): Precision 57.29, Recall 94.43, F1 71.31 (9,798 anomalies)
- **CNN Autoencoder** (same test population): Precision 56.26, Recall 94.43, F1 70.51 (9,977 anomalies)
- **RAG agent**: GPT-OSS-20B via Unity Gateway + Databricks AI Search index, LangGraph ReAct agent with SQL and knowledge-search tools

Full detail: [docs/RESULTS_AND_EVALUATION.md](docs/RESULTS_AND_EVALUATION.md).

## Running the project

The notebooks are Databricks workspace notebooks and run on Databricks compute with Unity Catalog access to the `intellimaintain` catalog. Run them in the order given in [docs/EXECUTION_ORDER.md](docs/EXECUTION_ORDER.md); each notebook's header states its objective, inputs, outputs, and dependencies.

The Streamlit application is deployed as a Databricks App (`app.yaml` binds the AI Search index, LLM endpoint, and SQL warehouse resources). See `06_streamlit_app/` — do **not** commit secrets; the app reads credentials from its Databricks App service principal bindings.

## Notes and known gaps

- Notebooks are exported without saved cell outputs; all counts and metrics quoted in headers and docs were verified via SQL / artifact inspection on 2026-11-29 and are labelled as such.
- Isolation Forest training is embedded in `03_feature_engineering_model_prep/02_model_dataset_preparation.py` (no separate notebook exists in the source workspace).
- CNN training/validation, CNN test inference/evaluation, and the model comparison are all contained in `04_predictive_models/03_lstm_cnn_test_evaluation_model_comparison.py`.
- No standalone agent-evaluation notebook or CSV exists in the source workspace; agent behaviour was validated interactively (see docs).
- `app.py` in this repository is the latest workspace version, which includes a validated streaming/progress performance fix for the copilot that had not yet been redeployed at export time.

## Data source

Sensor data: MetroPT-3 Air Production Unit dataset (15 sensors, Feb 1 – Sep 1 2020).