# Architecture

## Overview

IntelliMaintain AI is a layered pipeline on Databricks with Unity Catalog (`intellimaintain`) following the medallion architecture, feeding three anomaly-detection models, a RAG knowledge base, and an interactive Streamlit copilot application deployed as a Databricks App.

```text
MetroPT-3 raw sensor files
        │
        ▼
┌──────────────────────── Stage 01 ────────────────────────┐
│ Bronze: sensor_raw (1,516,948 rows, 21 cols)               │
│   → profiling → quality validation → cleaning              │
│ Silver: sensor_cleaned (1,516,948 rows, 22 cols)           │
└────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────── Stage 02: EDA + failure-event labelling ──────┐
│ Gold: sensor_labeled (1,516,948 rows; 29,954 labelled)    │
└────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────── Stage 03: feature engineering + segmentation ────┐
│ Gold: sensor_features (60 cols) / sensor_segmented        │
│ Isolation Forest trained (Feb) + calibrated (Mar)         │
└────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────── Stage 04: LSTM / CNN sequence models ────────────┐
│ Gold: lstm_test_predictions / cnn_test_predictions        │
│ (Apr–Sep 2020 test window, 211,625 rows each)             │
└────────────────────────────────────────────────────────────┘
        │                                   
        ▼                                   ▼
┌── Stage 05: RAG knowledge base ──┐   ┌── Stage 06: Streamlit App ──┐
│ ai_search.maintenance_chunks    │   │ LangGraph agent (GPT-OSS-  │
│ + AI Search index               │◄──┤ 20B via Unity Gateway)     │
│ (embeddings)                    │   │ + SQL / knowledge tools    │
└─────────────────────────────────┘   └─────────────────────────────┘
```

## Data layers (Unity Catalog `intellimaintain`)

| Table | Layer | Rows | Columns | Content |
| --- | --- | --- | --- | --- |
| `bronze.sensor_raw` | Bronze | 1,516,948 | 21 | Raw MetroPT-3 sensor readings + ingestion provenance |
| `silver.sensor_cleaned` | Silver | 1,516,948 | 22 | Standardized/cleaned readings, no labels; timestamp-quality flags |
| `gold.sensor_labeled` | Gold | 1,516,948 | 25 | Silver + `failure_event_id`, `is_documented_failure` (F1–F4 windows) |
| `gold.sensor_features` | Gold | 1,516,948 | 60 | Labeled + `segment_id` + 35 rolling features (7 sensors × mean/std 1m/5m + change) |
| `gold.sensor_segmented` | Gold | 1,516,948 | 26 | Labeled + `segment_id` (332 operating segments) |
| `gold.lstm_test_predictions` | Gold | 211,625 | 6 | Sequence-level LSTM reconstruction error + anomaly flag (test months) |
| `gold.cnn_test_predictions` | Gold | 211,625 | 6 | Sequence-level CNN reconstruction error + anomaly flag (test months) |
| `ai_search.maintenance_chunks` | AI Search | — | 8 | Knowledge chunks (chunk_id, document_id, title, category, sensor_name, content, source) |

**Feature-set distinction:** the feature table carries 60 columns; the model feature matrix used by Isolation Forest is the **50-feature** subset persisted in `isolation_forest_config.json`.

## Models

### Isolation Forest (Stage 03, embedded in `02_model_dataset_preparation`)
- Trained on **February 2020** sensor_features; threshold calibrated on **March 2020** (230,448 rows) anomaly scores
- Threshold **0.7094** = 99.5th percentile; n_estimators 200; 50 features
- Config persisted to `/Volumes/intellimaintain/ml/model_artifacts/isolation_forest_config.json`; parameters/metrics/artifacts logged to MLflow

### LSTM Autoencoder (Stage 04)
- Sequences: 60 timesteps × 7 continuous sensors; scaler fit on training month only
- Trained on February 2020; reconstruction-error threshold calibrated on March 2020 (percentiles 90–99.9)
- Test inference on **April–September 2020** writes `gold.lstm_test_predictions`

### CNN Autoencoder (Stage 04)
- Same sequence construction and months as LSTM for comparability
- Trained/calibrated in `03_lstm_cnn_test_evaluation_model_comparison.ipynb`, which also writes `gold.cnn_test_predictions` and produces the sequence-level model comparison

### Evaluation-population separation (by design)
- **Isolation Forest**: March 2020 validation population (230,448 rows)
- **LSTM / CNN**: April–September 2020 test population (211,625 rows, 5,944 positive sequence labels)
- Populations are kept separate and must not be pooled or compared directly.

## RAG knowledge base (Stage 05)

- Maintenance knowledge documents (dataset overview, sensor dictionary) are chunked with metadata (title, category, sensor_name, source) into `ai_search.maintenance_chunks`
- Chunks are embedded and served through the Databricks AI Search index `intellimaintain.ai_search.maintenance_chunks_index`
- Retrieval: similarity search, top_k = 5

## Copilot application (Stage 06)

The Streamlit application (Databricks App `intellimaintain-copilot`) has five modules:

1. **Equipment Health** — KPIs, F1–F4 failure events, hourly sensor trends, segment summary, LSTM/CNN monthly summaries and precision/recall/F1 comparison, Isolation Forest configuration card
2. **AI Maintenance Copilot** — LangGraph ReAct agent over GPT-OSS-20B (`system.ai.gpt-oss-20b` via Unity Gateway / AI Gateway), with streaming responses, bounded chat history (5 turns) and recursion limit 8, plus tool-use progress indicators
3. **Knowledge Base** — direct AI Search retrieval over the maintenance knowledge base
4. **Diagnostics (SQL)** — direct SQL query runner against the warehouse
5. **About Project** — project documentation

Agent tools:
- `search_maintenance_knowledge` — AI Search retrieval (top_k 5) over `maintenance_chunks_index`
- `get_documented_failure_summary` — SQL aggregation over `gold.sensor_labeled` documented failure events

`app.yaml` binds three Databricks App resources: the vector-search index, the LLM endpoint, and the SQL warehouse (injected as `VECTOR_SEARCH_INDEX`, `LLM_ENDPOINT`, `SQL_WAREHOUSE_ID` environment variables). Authentication uses the App service principal — no secrets are stored in code.

## Model artifacts

Trained binaries, scalers, and threshold calibration JSONs live in the Unity Catalog Volume `/Volumes/intellimaintain/ml/model_artifacts` and are intentionally excluded from this repository.