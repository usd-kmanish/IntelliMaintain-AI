# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Model Dataset Preparation, Isolation Forest Training and Threshold Calibration
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Prepare the model feature matrix (50 features), train the Isolation Forest on February 2020, calibrate the anomaly threshold on March 2020, and log parameters/metrics/artifacts to MLflow.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.gold.sensor_features` (60-column feature table; 50-feature model subset)
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Isolation Forest config `/Volumes/intellimaintain/ml/model_artifacts/isolation_forest_config.json` — verified: **threshold 0.7094 (99.5th percentile of March 2020 anomaly scores), 50 features, n_estimators 200, trained 2020-02, validated 2020-03**
# MAGIC - MLflow tracking (parameters, metrics, artifacts)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - scikit-learn, pandas, numpy, mlflow; Stage 03 step 01 outputs
# MAGIC
# MAGIC ## 5. Evaluation population (kept separate)
# MAGIC Isolation Forest is evaluated on **March 2020 sensor_features (230,448 rows)** only. LSTM/CNN are evaluated on the later Apr–Sep test months in Stage 04 — populations must not be mixed or compared directly.

# COMMAND ----------


from pyspark.sql import functions as F

gold = spark.table("intellimaintain.gold.sensor_features")

monthly_summary = (
    gold
    .withColumn("month", F.date_format("event_timestamp", "yyyy-MM"))
    .groupBy("month")
    .agg(
        F.count("*").alias("total_records"),
        F.sum("is_documented_failure").alias("documented_failure_records"),
        F.countDistinct("segment_id").alias("segments")
    )
    .orderBy("month")
)

display(monthly_summary)


# COMMAND ----------


failure_summary = (
    gold
    .filter(F.col("is_documented_failure") == 1)
    .groupBy("failure_event_id")
    .agg(
        F.count("*").alias("records"),
        F.min("event_timestamp").alias("event_start"),
        F.max("event_timestamp").alias("event_end")
    )
    .orderBy("event_start")
)

display(failure_summary)


# COMMAND ----------


feature_columns = [
    "TP2_mean_1m", "TP2_std_1m", "TP2_mean_5m", "TP2_std_5m", "TP2_change",
    "TP3_mean_1m", "TP3_std_1m", "TP3_mean_5m", "TP3_std_5m", "TP3_change",
    "H1_mean_1m", "H1_std_1m", "H1_mean_5m", "H1_std_5m", "H1_change",
    "DV_pressure_mean_1m", "DV_pressure_std_1m",
    "DV_pressure_mean_5m", "DV_pressure_std_5m", "DV_pressure_change",
    "Reservoirs_mean_1m", "Reservoirs_std_1m",
    "Reservoirs_mean_5m", "Reservoirs_std_5m", "Reservoirs_change",
    "Oil_temperature_mean_1m", "Oil_temperature_std_1m",
    "Oil_temperature_mean_5m", "Oil_temperature_std_5m",
    "Oil_temperature_change",
    "Motor_current_mean_1m", "Motor_current_std_1m",
    "Motor_current_mean_5m", "Motor_current_std_5m",
    "Motor_current_change"
]

null_counts = gold.select([
    F.sum(F.col(c).isNull().cast("long")).alias(c)
    for c in feature_columns
])

display(null_counts)


# COMMAND ----------


from pyspark.sql import functions as F

gold = spark.table("intellimaintain.gold.sensor_features")

continuous_sensors = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

digital_sensors = [
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

engineered_features = []

for sensor in continuous_sensors:
    engineered_features.extend([
        sensor,
        f"{sensor}_mean_1m",
        f"{sensor}_std_1m",
        f"{sensor}_mean_5m",
        f"{sensor}_std_5m",
        f"{sensor}_change"
    ])

model_features = engineered_features + digital_sensors

print("Number of model features:", len(model_features))
print(model_features)

# Confirm that every requested feature exists.
missing_features = [
    c for c in model_features if c not in gold.columns
]

print("Missing feature columns:", missing_features)

assert not missing_features, "Please investigate missing features."


# COMMAND ----------


# Exclude the first record of each segment, where change features are null.

model_data = (
    gold
    .filter(F.col("is_documented_failure").isNotNull())
    .filter(
        F.col("event_timestamp").isNotNull()
    )
    .filter(
        F.col("segment_id").isNotNull()
    )
    .filter(
        F.col("is_documented_failure").isin(0, 1)
    )
    .dropna(subset=model_features)
)

model_data = model_data.withColumn(
    "month",
    F.date_format("event_timestamp", "yyyy-MM")
)

train_spark = model_data.filter(
    F.col("month") == "2020-02"
)

validation_spark = model_data.filter(
    F.col("month") == "2020-03"
)

test_spark = model_data.filter(
    F.col("month") >= "2020-04"
)

print("TRAIN:", train_spark.count())
print("VALIDATION:", validation_spark.count())
print("TEST:", test_spark.count())

print("Training failure labels:")
display(
    train_spark.groupBy("is_documented_failure").count()
)

print("Validation failure labels:")
display(
    validation_spark.groupBy("is_documented_failure").count()
)


# COMMAND ----------


import pandas as pd
import numpy as np

train_pdf = (
    train_spark
    .select(*model_features)
    .toPandas()
)

validation_pdf = (
    validation_spark
    .select(*model_features)
    .toPandas()
)

X_train = train_pdf.astype("float32")
X_validation = validation_pdf.astype("float32")

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_validation.shape)

print("Training nulls:", X_train.isnull().sum().sum())
print("Validation nulls:", X_validation.isnull().sum().sum())


# COMMAND ----------


import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import IsolationForest

print("MLflow version:", mlflow.__version__)

# Train only on February observations.
# contamination is deliberately not used to set the final alert threshold.
isolation_model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

with mlflow.start_run(run_name="IntelliMaintain_IsolationForest") as run:

    isolation_model.fit(X_train)

    print("Isolation Forest training completed.")
    print("Run ID:", run.info.run_id)
    print("Training records:", len(X_train))
    print("Feature count:", X_train.shape[1])


# COMMAND ----------


# Higher score = more anomalous
validation_scores = -isolation_model.score_samples(
    X_validation
)

threshold = float(
    np.quantile(validation_scores, 0.995)
)

validation_predictions = (
    validation_scores >= threshold
).astype(int)

validation_alert_rate = float(
    validation_predictions.mean()
)

print("CALIBRATION RESULTS")
print("Threshold:", threshold)
print("Validation records:", len(X_validation))
print("Validation alerts:", int(validation_predictions.sum()))
print("Validation alert rate:", round(validation_alert_rate * 100, 3), "%")


# COMMAND ----------


from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# March has no documented failure labels.
# Therefore, do not calculate supervised precision/recall here.
# We measure the alert rate and retain it for threshold review.

with mlflow.start_run(
    run_name="IntelliMaintain_IsolationForest_Final",
    nested=False
) as run:

    mlflow.log_param("algorithm", "IsolationForest")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_samples", "auto")
    mlflow.log_param("training_month", "2020-02")
    mlflow.log_param("validation_month", "2020-03")
    mlflow.log_param("feature_count", len(model_features))
    mlflow.log_param("threshold_percentile", 99.5)

    mlflow.log_metric("anomaly_threshold", threshold)
    mlflow.log_metric(
        "validation_alert_rate",
        validation_alert_rate
    )

    mlflow.sklearn.log_model(
        sk_model=isolation_model,
        artifact_path="isolation_forest_model"
    )

    print("Model logged successfully.")
    print("MLflow Run ID:", run.info.run_id)


# COMMAND ----------


import json

model_config = {
    "model_name": "IntelliMaintain_IsolationForest",
    "training_month": "2020-02",
    "validation_month": "2020-03",
    "threshold": threshold,
    "threshold_percentile": 99.5,
    "anomaly_score_definition": "-score_samples",
    "features": model_features
}

config_json = json.dumps(model_config, indent=2)

config_path = (
    "/Volumes/intellimaintain/ml/model_artifacts/"
    "isolation_forest_config.json"
)

dbutils.fs.put(
    config_path,
    config_json,
    overwrite=True
)

print("Configuration saved:", config_path)


# COMMAND ----------


# Inspect the saved feature and labelled tables

feature_table = spark.table(
    "intellimaintain.gold.sensor_features"
)

label_table = spark.table(
    "intellimaintain.gold.sensor_labeled"
)

print("FEATURE TABLE")
print("Columns:", len(feature_table.columns))
print(feature_table.columns)

print("\nLABEL TABLE")
print("Columns:", len(label_table.columns))
print(label_table.columns)

print("\nTEST PERIOD DISTRIBUTION")
display(
    label_table
    .groupBy("dataset_period", "is_documented_failure")
    .count()
    .orderBy("dataset_period", "is_documented_failure")
)


# COMMAND ----------


feature_table = spark.table(
    "intellimaintain.gold.sensor_features"
)

label_table = spark.table(
    "intellimaintain.gold.sensor_labeled"
)

print("========== FEATURE TABLE ==========")
print("Total columns:", len(feature_table.columns))
for c in feature_table.columns:
    print(c)

print("\n========== LABEL TABLE ==========")
print("Total columns:", len(label_table.columns))
for c in label_table.columns:
    print(c)

print("\n========== LABEL DISTRIBUTION ==========")
display(
    label_table
    .groupBy("is_documented_failure")
    .count()
)

print("\n========== FAILURE EVENT SUMMARY ==========")
display(
    label_table
    .filter("is_documented_failure = 1")
    .groupBy("failure_event_id")
    .count()
    .orderBy("failure_event_id")
)


# COMMAND ----------


from pyspark.sql import functions as F

feature_table = spark.table(
    "intellimaintain.gold.sensor_features"
)

print("========== FEATURE DATE RANGE ==========")

display(
    feature_table.agg(
        F.min("event_timestamp").alias("first_timestamp"),
        F.max("event_timestamp").alias("last_timestamp"),
        F.count("*").alias("total_records")
    )
)

print("\n========== MONTHLY RECORD DISTRIBUTION ==========")

display(
    feature_table
    .withColumn("month", F.date_format("event_timestamp", "yyyy-MM"))
    .groupBy("month")
    .agg(
        F.count("*").alias("total_records"),
        F.sum("is_documented_failure").alias("failure_records")
    )
    .orderBy("month")
)

print("\n========== FAILURE EVENT INTERVALS ==========")

display(
    feature_table
    .filter(F.col("is_documented_failure") == 1)
    .groupBy("failure_event_id")
    .agg(
        F.min("event_timestamp").alias("event_start"),
        F.max("event_timestamp").alias("event_end"),
        F.count("*").alias("records")
    )
    .orderBy("event_start")
)

print("\n========== EXISTING NOTEBOOK VARIABLES ==========")

for name in [
    "X_train", "X_validation", "X_test",
    "train_pdf", "validation_pdf", "test_pdf",
    "feature_columns", "model_features",
    "feature_cols", "model"
]:
    print(name, "exists:", name in globals())


# COMMAND ----------


import json
import os

print("========== ORIGINAL DATA SPLITS ==========")

for name in ["train_pdf", "validation_pdf"]:
    df = globals().get(name)

    if df is not None:
        print(f"\n{name}:")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        if "event_timestamp" in df.columns:
            print("Start:", df["event_timestamp"].min())
            print("End:", df["event_timestamp"].max())
        elif "timestamp" in df.columns:
            print("Start:", df["timestamp"].min())
            print("End:", df["timestamp"].max())

print("\n========== MODEL FEATURE LIST ==========")

print("feature_columns:", globals().get("feature_columns"))
print("model_features:", globals().get("model_features"))

print("\n========== SAVED MODEL CONFIGURATION ==========")

config_path = (
    "/Volumes/intellimaintain/ml/model_artifacts/"
    "isolation_forest_config.json"
)

config = json.loads(dbutils.fs.head(config_path, 10000))
print(json.dumps(config, indent=2, default=str))


# COMMAND ----------


from pyspark.sql import functions as F

feature_table = spark.table(
    "intellimaintain.gold.sensor_features"
)

# Use the exact 50 features stored in the model configuration
model_features = config["features"]

print("Model feature count:", len(model_features))

# Count missing values in the model features
null_expressions = [
    F.sum(
        F.when(F.col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in model_features
]

null_summary = feature_table.agg(*null_expressions).first().asDict()

print("\nNULL COUNTS IN MODEL FEATURES")
for col_name, count in null_summary.items():
    if count and count > 0:
        print(col_name, count)

# Compare total records with records having all 50 features
valid_features = feature_table.filter(
    F.expr(
        " AND ".join([f"`{c}` IS NOT NULL" for c in model_features])
    )
)

print("\nTOTAL RECORDS:", feature_table.count())
print("RECORDS WITH ALL 50 FEATURES:", valid_features.count())
print("EXCLUDED RECORDS:", 
      feature_table.count() - valid_features.count())

print("\nMONTHLY VALID FEATURE RECORDS")

display(
    valid_features
    .withColumn("month", F.date_format("event_timestamp", "yyyy-MM"))
    .groupBy("month")
    .count()
    .orderBy("month")
)


# COMMAND ----------


display(
    valid_features
    .withColumn(
        "month",
        F.date_format("event_timestamp", "yyyy-MM")
    )
    .groupBy("month")
    .count()
    .orderBy("month")
)


# COMMAND ----------


import mlflow
import mlflow.sklearn

run_id = "2d471df9e9c84a698c0fdd0bd5c7d703"

model_uri = f"runs:/{run_id}/model"

isolation_forest = mlflow.sklearn.load_model(model_uri)

print("Model loaded successfully")
print("Model type:", type(isolation_forest))
print("Expected feature count:", isolation_forest.n_features_in_)
print("Configured feature count:", len(config["features"]))


# COMMAND ----------


from mlflow.tracking import MlflowClient

client = MlflowClient()

experiments = client.search_experiments()

print("========== AVAILABLE MLFLOW EXPERIMENTS ==========")

for exp in experiments:
    print(
        "\nExperiment:", exp.name,
        "| ID:", exp.experiment_id
    )

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        max_results=1000,
        order_by=["attributes.start_time DESC"]
    )

    for r in runs:
        run_name = r.data.tags.get("mlflow.runName", "")
        
        print(
            "Run name:", run_name,
            "| Run ID:", r.info.run_id,
            "| Status:", r.info.status,
            "| Artifact URI:", r.info.artifact_uri
        )


# COMMAND ----------


import mlflow
import mlflow.sklearn

# Correct MLflow run ID
run_id = "2df471df9e8c4a698c0fdd0bd5c7d703"

model_uri = f"runs:/{run_id}/model"

isolation_forest = mlflow.sklearn.load_model(model_uri)

print("MODEL LOADED SUCCESSFULLY")
print("Model type:", type(isolation_forest))
print("Expected feature count:", isolation_forest.n_features_in_)
print("Configured feature count:", len(config["features"]))
print("Threshold:", config["threshold"])


# COMMAND ----------


import pandas as pd
import numpy as np
from pyspark.sql import functions as F

# Use the 50 features in their exact training order
model_features = config["features"]
threshold = float(config["threshold"])

# Select only April-September 2020
test_spark = (
    spark.table("intellimaintain.gold.sensor_features")
    .filter(F.col("event_timestamp") >= F.to_timestamp(
        F.lit("2020-04-01 00:00:00")
    ))
    .filter(F.col("event_timestamp") < F.to_timestamp(
        F.lit("2020-10-01 00:00:00")
    ))
    .filter(F.col("is_documented_failure").isNotNull())
)

# Exclude rows with missing model features
for c in model_features:
    test_spark = test_spark.filter(F.col(c).isNotNull())

# Bring only required fields into Pandas
test_pdf = test_spark.select(
    "event_timestamp",
    "failure_event_id",
    "is_documented_failure",
    *model_features
).toPandas()

# Preserve exact model feature order
X_test = test_pdf[model_features].astype("float64")

# Calculate anomaly scores
test_pdf["anomaly_score"] = -isolation_forest.score_samples(X_test)

# Apply original validation threshold
test_pdf["predicted_anomaly"] = (
    test_pdf["anomaly_score"] >= threshold
).astype(int)

print("TEST SCORING COMPLETED")
print("Test records:", len(test_pdf))
print("Anomaly threshold:", threshold)
print("Detected anomalies:", test_pdf["predicted_anomaly"].sum())
print(
    "Anomaly rate:",
    round(test_pdf["predicted_anomaly"].mean() * 100, 3),
    "%"
)


# COMMAND ----------


import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()

experiment_id = "2951155155458978"

# Retrieve all runs in the experiment
runs = client.search_runs(
    experiment_ids=[experiment_id],
    max_results=100
)

print("RUNS FOUND:", len(runs))

for run in runs:
    print("-" * 60)
    print("Run name:", run.data.tags.get("mlflow.runName"))
    print("Run ID:", run.info.run_id)
    print("Status:", run.info.status)
    print("Artifact URI:", run.info.artifact_uri)
    print("Logged parameters:", run.data.params)


# COMMAND ----------


from mlflow.tracking import MlflowClient

client = MlflowClient()

run_id = "2d471dfe9c84a698c0fdd0bd5c7d703"

print("ARTIFACTS IN FINAL RUN")

artifacts = client.list_artifacts(run_id)

for artifact in artifacts:
    print(
        artifact.path,
        "| is_dir:", artifact.is_dir,
        "| size:", artifact.file_size
    )


# COMMAND ----------


import mlflow
from mlflow.tracking import MlflowClient

print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())

experiment_id = "2951155155458978"
run_id = "2d471dfe9c84a698c0fdd0bd5c7d703"

client = MlflowClient()

print("\n--- EXPERIMENT DETAILS ---")
try:
    exp = client.get_experiment(experiment_id)
    print("Experiment name:", exp.name)
    print("Experiment ID:", exp.experiment_id)
    print("Artifact location:", exp.artifact_location)
except Exception as e:
    print("Experiment error:", repr(e))

print("\n--- DIRECT RUN LOOKUP ---")
try:
    run = client.get_run(run_id)
    print("Run ID:", run.info.run_id)
    print("Status:", run.info.status)
    print("Artifact URI:", run.info.artifact_uri)
    print("Model parameters:", run.data.params)
except Exception as e:
    print("Run lookup error:", repr(e))


# COMMAND ----------


import mlflow
from mlflow.tracking import MlflowClient
import inspect

client = MlflowClient()
experiment_id = "2951155155458978"

# 1. Retrieve the final run through search
runs = client.search_runs(
    experiment_ids=[experiment_id],
    max_results=100
)

print("=== RUN SEARCH DETAILS ===")

for r in runs:
    print("\nRun ID:", repr(r.info.run_id))
    print("Run name:", r.data.tags.get("mlflow.runName"))
    print("Status:", r.info.status)
    print("Tags:", r.data.tags)
    print("Metrics:", r.data.metrics)

# 2. Check MLflow 3 logged-model API
print("\n=== LOGGED MODEL API ===")

if hasattr(client, "search_logged_models"):
    print("search_logged_models is available")
    print("Method signature:")
    print(inspect.signature(client.search_logged_models))

    try:
        logged_models = client.search_logged_models(
            experiment_ids=[experiment_id]
        )

        for m in logged_models:
            print("\nModel ID:", m.model_id)
            print("Name:", getattr(m, "name", None))
            print("Status:", getattr(m, "status", None))
            print("Artifact location:", getattr(m, "artifact_location", None))

    except Exception as e:
        print("Logged model search error:", repr(e))
else:
    print("search_logged_models is not available in this client")


# COMMAND ----------


import mlflow
import mlflow.sklearn

MODEL_ID = "m-412e557711a746e3b18c369577460f9d"
MODEL_URI = f"models:/{MODEL_ID}"

print("Loading Isolation Forest...")

isolation_model = mlflow.sklearn.load_model(MODEL_URI)

print("MODEL LOADED SUCCESSFULLY")
print("Model type:", type(isolation_model))
print("Number of estimators:", isolation_model.n_estimators)
print("Expected features:", isolation_model.n_features_in_)


# COMMAND ----------


import numpy as np
import pandas as pd

# Use the existing validation dataset
print("Validation matrix:", X_validation.shape)

# Calculate anomaly scores
validation_scores = -isolation_model.score_samples(X_validation)

# Use the previously calibrated threshold
ANOMALY_THRESHOLD = 0.7094046872329631

validation_predictions = (
    validation_scores >= ANOMALY_THRESHOLD
).astype(int)

print("\n=== VALIDATION INFERENCE ===")
print("Total records:", len(validation_predictions))
print("Anomalies detected:", int(validation_predictions.sum()))
print(
    "Alert rate (%):",
    round(validation_predictions.mean() * 100, 3)
)

print("\nScore statistics:")
print(pd.Series(validation_scores).describe())
