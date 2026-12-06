# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — LSTM and CNN Test Inference, Evaluation and Model Comparison
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Run test-month (Apr–Sep 2020) inference and evaluation for the LSTM autoencoder, train/calibrate/evaluate the CNN autoencoder, and compare the models.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - Trained LSTM model, scaler, thresholds (Stage 04 steps 01–02)
# MAGIC - `intellimaintain.gold.sensor_segmented`, `intellimaintain.gold.sensor_labeled`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.gold.lstm_test_predictions` — verified 2026-11-29: **211,625 rows** (Apr–Sep 2020, 5,944 positive labels; 9,798 anomaly flags). Metrics: **P 57.29 / R 94.43 / F1 71.31**
# MAGIC - `intellimaintain.gold.cnn_test_predictions` — verified 2026-11-29: **211,625 rows** (5,944 positives; 9,977 anomalies). Metrics: **P 56.26 / R 94.43 / F1 70.51**
# MAGIC - Model comparison (sequence-level precision/recall/F1 per model)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - PyTorch, scikit-learn metrics, pandas, matplotlib
# MAGIC
# MAGIC ## 5. Structure and notes
# MAGIC Part A: LSTM test inference and evaluation. Part B (`02_CNN_Autoencoder` marker): CNN training, calibration, test inference, evaluation and the final model comparison. An unimplemented GRU experiment stub and empty cells were removed from this repository copy (original notebook untouched). Both models share the same test population, which is kept separate from the Isolation Forest March-2020 population.

# COMMAND ----------

# MAGIC %pip install torch==2.15.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import torch
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Environment ready")

# COMMAND ----------

import torch.nn as nn

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size=7,
        hidden_size=64,
        latent_size=32
    ):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True
        )

        self.to_latent = nn.Linear(
            hidden_size,
            latent_size
        )

        self.decoder = nn.LSTM(
            latent_size,
            hidden_size,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)

        latent = self.to_latent(hidden[-1])

        repeated = latent.unsqueeze(1).repeat(
            1, x.size(1), 1
        )

        decoded, _ = self.decoder(repeated)

        return self.output_layer(decoded)

# COMMAND ----------

import os
import json
import joblib

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

device = torch.device("cpu")

reloaded_model = LSTMAutoencoder(
    input_size=7,
    hidden_size=64,
    latent_size=32
).to(device)

reloaded_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/lstm_autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)

reloaded_model.eval()

reloaded_scaler = joblib.load(
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

print("LSTM MODEL RECOVERED")
print("Scaler recovered:", type(reloaded_scaler).__name__)

# COMMAND ----------


import torch
import joblib
import os
import json
import numpy as np
import pandas as pd

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

MODEL_PATH = f"{MODEL_DIR}/lstm_autoencoder.pt"
SCALER_PATH = f"{MODEL_DIR}/lstm_scaler.joblib"
CONFIG_PATH = f"{MODEL_DIR}/lstm_autoencoder_config.json"

device = torch.device("cpu")

# Recreate model architecture
reloaded_model = LSTMAutoencoder(
    input_size=7,
    hidden_size=64,
    latent_size=32
).to(device)

# Load saved weights
reloaded_model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

reloaded_model.eval()

# Reload scaler
reloaded_scaler = joblib.load(SCALER_PATH)

# Load configuration
with open(CONFIG_PATH, "r") as f:
    saved_config = json.load(f)

print("MODEL RECOVERED SUCCESSFULLY")
print("Model:", saved_config["model_name"])
print("Best validation loss:", saved_config["best_validation_loss"])
print("Scaler:", type(reloaded_scaler).__name__)
print("Device:", device)


# COMMAND ----------

print("Model:", reloaded_model is not None)
print("Scaler:", reloaded_scaler is not None)


print("Threshold:", threshold_995)

# COMMAND ----------


import numpy as np
import pandas as pd
import torch
import json
import os
import joblib

from torch.utils.data import TensorDataset, DataLoader

# Configuration
SENSOR_COLUMNS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current"
]

WINDOW_SIZE = 60
SEQUENCE_STRIDE = 5

def create_lstm_sequences(
    dataframe,
    scaled_data,
    window_size=60,
    stride=5
):
    sequences = []
    sequence_labels = []
    sequence_timestamps = []

    skipped_segments = 0

    for segment_id, group in dataframe.groupby("segment_id"):

        group = group.sort_values("event_timestamp")

        positions = group.index.to_numpy()

        # Split at non-contiguous positions
        split_points = np.where(
            np.diff(positions) != 1
        )[0] + 1

        position_groups = np.split(
            positions,
            split_points
        )

        for position_group in position_groups:

            if len(position_group) < window_size:
                skipped_segments += 1
                continue

            segment_data = scaled_data[position_group]

            for start in range(
                0,
                len(segment_data) - window_size + 1,
                stride
            ):
                end = start + window_size

                sequences.append(
                    segment_data[start:end]
                )

                final_position = position_group[end - 1]

                sequence_labels.append(
                    dataframe.loc[
                        final_position,
                        "is_documented_failure"
                    ]
                )

                sequence_timestamps.append(
                    dataframe.loc[
                        final_position,
                        "event_timestamp"
                    ]
                )

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(sequence_labels),
        np.asarray(sequence_timestamps),
        skipped_segments
    )

print("Sequence generation function restored.")


# COMMAND ----------


MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

CALIBRATION_PATH = (
    f"{MODEL_DIR}/lstm_threshold_calibration.json"
)

with open(CALIBRATION_PATH, "r") as f:
    calibration = json.load(f)

threshold_99 = float(calibration["thresholds"]["99"])
threshold_995 = float(calibration["thresholds"]["99.5"])
threshold_999 = float(calibration["thresholds"]["99.9"])

LSTM_THRESHOLD = threshold_995

print("CALIBRATION RESTORED")
print("99% threshold:", threshold_99)
print("99.5% threshold:", threshold_995)
print("99.9% threshold:", threshold_999)
print("Selected threshold:", LSTM_THRESHOLD)


# COMMAND ----------


SCALER_PATH = f"{MODEL_DIR}/lstm_scaler.joblib"

reloaded_scaler = joblib.load(SCALER_PATH)

print("Scaler restored:", type(reloaded_scaler).__name__)
print("Number of sensor features:", len(reloaded_scaler.mean_))


# COMMAND ----------


import torch.nn as nn

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size=7,
        hidden_size=64,
        latent_size=32
    ):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True
        )

        self.to_latent = nn.Linear(
            hidden_size,
            latent_size
        )

        self.decoder = nn.LSTM(
            latent_size,
            hidden_size,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)

        latent = self.to_latent(hidden[-1])

        repeated = latent.unsqueeze(1).repeat(
            1, x.size(1), 1
        )

        decoded, _ = self.decoder(repeated)

        return self.output_layer(decoded)


device = torch.device("cpu")

reloaded_model = LSTMAutoencoder().to(device)

reloaded_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/lstm_autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)

reloaded_model.eval()

print("LSTM model restored successfully.")


# COMMAND ----------

segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

print("Records:", segmented.count())

# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Load existing table
sensor_df = spark.table(
    "intellimaintain.gold.sensor_labeled"
)

print("Source records:", sensor_df.count())

# Chronological window
window_spec = Window.orderBy("event_timestamp")

# Previous timestamp
sensor_df = sensor_df.withColumn(
    "previous_timestamp",
    F.lag("event_timestamp").over(window_spec)
)

# Identify gaps greater than 30 seconds
sensor_df = sensor_df.withColumn(
    "new_segment",
    F.when(
        F.col("previous_timestamp").isNull() |
        (
            F.col("event_timestamp").cast("long") -
            F.col("previous_timestamp").cast("long") > 30
        ),
        1
    ).otherwise(0)
)

# Generate segment IDs
cumulative_window = window_spec.rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

segmented = sensor_df.withColumn(
    "segment_id",
    F.sum("new_segment").over(cumulative_window)
).drop(
    "previous_timestamp",
    "new_segment"
)

print("Segmentation completed.")


# COMMAND ----------


SEGMENTED_TABLE = "intellimaintain.gold.sensor_segmented"

(
    segmented.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SEGMENTED_TABLE)
)

print("Segmented table saved successfully.")


# COMMAND ----------


segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

print("Records:", segmented.count())

print(
    "Distinct segments:",
    segmented.select("segment_id").distinct().count()
)

print(
    "Null segment IDs:",
    segmented.filter(
        F.col("segment_id").isNull()
    ).count()
)


# COMMAND ----------

segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

# COMMAND ----------

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import joblib

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"
device = torch.device("cpu")

# Define model
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=7, hidden_size=64, latent_size=32):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.decoder = nn.LSTM(latent_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        latent = self.to_latent(hidden[-1])
        repeated = latent.unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output_layer(decoded)

# Restore model
reloaded_model = LSTMAutoencoder().to(device)
reloaded_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/lstm_autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)
reloaded_model.eval()

# Restore scaler
reloaded_scaler = joblib.load(
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

# Restore threshold
with open(
    f"{MODEL_DIR}/lstm_threshold_calibration.json"
) as f:
    calibration = json.load(f)

LSTM_THRESHOLD = float(
    calibration["thresholds"]["99.5"]
)

print("Model restored")
print("Scaler restored")
print("Threshold:", LSTM_THRESHOLD)

# COMMAND ----------

segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

print("Test source ready")
print("Total records:", segmented.count())

# COMMAND ----------


SENSOR_COLUMNS = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

WINDOW_SIZE = 60
SEQUENCE_STRIDE = 5

def create_test_sequences(dataframe, scaled_data):

    X = []
    labels = []
    timestamps = []

    dataframe = dataframe.reset_index(drop=True)

    # Process each continuous operating segment
    for segment_id, group in dataframe.groupby("segment_id"):

        group = group.sort_values("event_timestamp")

        positions = group.index.to_numpy()
        times = pd.to_datetime(
            group["event_timestamp"]
        ).to_numpy()

        # Split where actual timestamp gap exceeds 30 seconds
        gaps = (
            np.diff(times) /
            np.timedelta64(1, "s")
        )

        split_points = np.where(gaps > 30)[0] + 1

        continuous_groups = np.split(
            positions,
            split_points
        )

        for positions_group in continuous_groups:

            if len(positions_group) < WINDOW_SIZE:
                continue

            segment_data = scaled_data[positions_group]

            for start in range(
                0,
                len(segment_data) - WINDOW_SIZE + 1,
                SEQUENCE_STRIDE
            ):

                end = start + WINDOW_SIZE
                final_position = positions_group[end - 1]

                X.append(segment_data[start:end])

                labels.append(
                    dataframe.loc[
                        final_position,
                        "is_documented_failure"
                    ]
                )

                timestamps.append(
                    dataframe.loc[
                        final_position,
                        "event_timestamp"
                    ]
                )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(labels),
        np.asarray(timestamps)
    )

print("Test sequence generator ready.")


# COMMAND ----------


TEST_MONTHS = [
    ("2020-04-01", "2020-05-01", "April"),
    ("2020-05-01", "2020-06-01", "May"),
    ("2020-06-01", "2020-07-01", "June"),
    ("2020-07-01", "2020-08-01", "July"),
    ("2020-08-01", "2020-09-01", "August"),
    ("2020-09-01", "2020-10-01", "September")
]

TEST_RESULTS = []

reloaded_model.eval()

for start_date, end_date, month_name in TEST_MONTHS:

    print(f"\nProcessing {month_name} 2020")

    # Load month plus 15-minute lookback
    month_df = (
        segmented
        .filter(
            (F.col("event_timestamp") >=
             F.to_timestamp(F.lit(start_date)) -
             F.expr("INTERVAL 15 MINUTES")) &
            (F.col("event_timestamp") <
             F.to_timestamp(F.lit(end_date)))
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
    )

    month_pd = month_df.toPandas().reset_index(drop=True)

    if month_pd.empty:
        print("No data found.")
        continue

    # Apply saved February scaler
    month_scaled = reloaded_scaler.transform(
        month_pd[SENSOR_COLUMNS].astype(np.float32)
    ).astype(np.float32)

    # Generate continuous sequences
    X_month, y_month, ts_month = create_test_sequences(
        month_pd,
        month_scaled
    )

    # Keep only sequences ending inside target month
    ts_month = pd.to_datetime(ts_month)

    keep = (
        (ts_month >= pd.Timestamp(start_date)) &
        (ts_month < pd.Timestamp(end_date))
    )

    X_month = X_month[keep]
    y_month = y_month[keep]
    ts_month = ts_month[keep]

    if len(X_month) == 0:
        print("No valid sequences.")
        continue

    # Calculate reconstruction errors in batches
    month_errors = []

    with torch.no_grad():

        for i in range(0, len(X_month), 512):

            batch = torch.tensor(
                X_month[i:i+512],
                dtype=torch.float32
            )

            reconstructed = reloaded_model(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=(1, 2)
            )

            month_errors.extend(
                errors.numpy()
            )

    # Build results
    month_result = pd.DataFrame({
        "event_timestamp": ts_month,
        "reconstruction_error": month_errors,
        "is_documented_failure": y_month.astype(int)
    })

    month_result["month"] = month_name

    month_result["is_anomaly"] = (
        month_result["reconstruction_error"] >
        LSTM_THRESHOLD
    ).astype(int)

    TEST_RESULTS.append(month_result)

    print("Sequences:", len(month_result))
    print("Anomalies:", month_result["is_anomaly"].sum())
    print(
        "Documented failure sequences:",
        month_result["is_documented_failure"].sum()
    )

    del month_pd, month_scaled, X_month

print("\nALL MONTHS PROCESSED")


# COMMAND ----------


test_results_df = pd.concat(
    TEST_RESULTS,
    ignore_index=True
)

monthly_summary = (
    test_results_df
    .groupby("month")
    .agg(
        total_sequences=("is_anomaly", "size"),
        anomalies_detected=("is_anomaly", "sum"),
        documented_failure_sequences=(
            "is_documented_failure", "sum"
        )
    )
    .reset_index()
)

monthly_summary["anomaly_percentage"] = (
    monthly_summary["anomalies_detected"] /
    monthly_summary["total_sequences"] * 100
)

display(monthly_summary)


# COMMAND ----------


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# Actual documented labels and model predictions
y_true = test_results_df[
    "is_documented_failure"
].astype(int)

y_pred = test_results_df[
    "is_anomaly"
].astype(int)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("LSTM FAILURE DETECTION - CONFUSION MATRIX")
print("-----------------------------------------")
print("                 Predicted Normal  Predicted Anomaly")
print("Actual Normal       ", cm[0, 0], "          ", cm[0, 1])
print("Actual Failure     ", cm[1, 0], "          ", cm[1, 1])

print("\nCLASSIFICATION METRICS")
print("----------------------")
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_true, y_pred, zero_division=0))

print("\nDETAILED REPORT")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Not documented failure", "Documented failure"],
        zero_division=0
    )
)


# COMMAND ----------


failure_events = [
    {
        "event": "F1",
        "start": "2020-04-18 00:00:00",
        "end": "2020-04-19 00:00:00"
    },
    {
        "event": "F2",
        "start": "2020-05-29 23:30:00",
        "end": "2020-05-30 06:00:00"
    },
    {
        "event": "F3",
        "start": "2020-06-05 10:00:00",
        "end": "2020-06-07 14:30:00"
    },
    {
        "event": "F4",
        "start": "2020-07-15 14:30:00",
        "end": "2020-07-15 19:00:00"
    }
]

event_results = []

for event in failure_events:

    start = pd.Timestamp(event["start"])
    end = pd.Timestamp(event["end"])

    event_data = test_results_df[
        (test_results_df["event_timestamp"] >= start) &
        (test_results_df["event_timestamp"] < end)
    ].copy()

    total = len(event_data)

    detected = int(event_data["is_anomaly"].sum())

    event_detected = detected > 0

    first_alert = None

    if event_detected:
        first_alert = event_data.loc[
            event_data["is_anomaly"] == 1,
            "event_timestamp"
        ].min()

    event_results.append({
        "event": event["event"],
        "total_sequences": total,
        "anomalies_detected": detected,
        "detection_percentage": (
            detected / total * 100 if total > 0 else 0
        ),
        "event_detected": event_detected,
        "first_anomaly": first_alert
    })

event_df = pd.DataFrame(event_results)

display(event_df)


# COMMAND ----------


failure_events = [
    ("F1", "2020-04-18 00:00:00", "2020-04-19 00:00:00"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00")
]

event_diagnostics = []

for name, start, end in failure_events:

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    event_data = test_results_df[
        (test_results_df["event_timestamp"] >= start) &
        (test_results_df["event_timestamp"] < end)
    ].copy()

    errors = event_data["reconstruction_error"]

    event_diagnostics.append({
        "event": name,
        "sequences": len(event_data),
        "mean_error": errors.mean(),
        "median_error": errors.median(),
        "max_error": errors.max(),
        "anomalies_at_99_5": (
            event_data["reconstruction_error"] >
            threshold_995
        ).sum()
    })

event_diagnostics_df = pd.DataFrame(event_diagnostics)

display(event_diagnostics_df)


# COMMAND ----------


threshold_values = {
    "99_percent": threshold_99,
    "99_5_percent": threshold_995,
    "99_9_percent": threshold_999
}

sensitivity_results = []

for name, start, end in failure_events:

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    event_data = test_results_df[
        (test_results_df["event_timestamp"] >= start) &
        (test_results_df["event_timestamp"] < end)
    ]

    row = {
        "event": name,
        "total_sequences": len(event_data)
    }

    for threshold_name, threshold in threshold_values.items():

        row[threshold_name] = int(
            (event_data["reconstruction_error"] > threshold).sum()
        )

    sensitivity_results.append(row)

sensitivity_df = pd.DataFrame(sensitivity_results)

display(sensitivity_df)


# COMMAND ----------


july_start = pd.Timestamp("2020-07-15 14:30:00")
july_end = pd.Timestamp("2020-07-15 19:00:00")

july_event = test_results_df[
    (test_results_df["event_timestamp"] >= july_start) &
    (test_results_df["event_timestamp"] < july_end)
].copy()

plt.figure(figsize=(14, 5))

plt.plot(
    july_event["event_timestamp"],
    july_event["reconstruction_error"],
    label="Reconstruction error"
)

plt.axhline(
    threshold_995,
    linestyle="--",
    label=f"99.5% threshold = {threshold_995:.3f}"
)

plt.title("F4 - July 15, 2020: LSTM Reconstruction Error")
plt.xlabel("Timestamp")
plt.ylabel("Reconstruction Error")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# COMMAND ----------


failure_events = [
    ("F1", "2020-04-18 00:00:00", "2020-04-19 00:00:00"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00")
]

event_sequences = {}

for name, start, end in failure_events:

    print("Preparing", name)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    # Include 15-minute lookback
    event_spark = (
        segmented
        .filter(
            (F.col("event_timestamp") >=
             F.lit(start_ts) - F.expr("INTERVAL 15 MINUTES")) &
            (F.col("event_timestamp") < F.lit(end_ts))
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
    )

    event_pd = event_spark.toPandas().reset_index(drop=True)

    scaled = reloaded_scaler.transform(
        event_pd[SENSOR_COLUMNS].astype(np.float32)
    ).astype(np.float32)

    X_event, y_event, ts_event = create_test_sequences(
        event_pd,
        scaled
    )

    ts_event = pd.to_datetime(ts_event)

    keep = (
        (ts_event >= start_ts) &
        (ts_event < end_ts)
    )

    event_sequences[name] = X_event[keep]

    print(
        name,
        "sequences:",
        len(event_sequences[name])
    )

print("\nALL FAILURE EVENT SEQUENCES PREPARED")


# COMMAND ----------


sensor_contributions = []

reloaded_model.eval()

for event_name, X_event in event_sequences.items():

    if len(X_event) == 0:
        continue

    channel_errors = []

    with torch.no_grad():

        for i in range(0, len(X_event), 512):

            batch = torch.tensor(
                X_event[i:i+512],
                dtype=torch.float32
            ).to(device)

            reconstructed = reloaded_model(batch)

            # Error per sequence, per sensor
            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            channel_errors.append(
                errors.cpu().numpy()
            )

    channel_errors = np.concatenate(
        channel_errors,
        axis=0
    )

    mean_sensor_error = channel_errors.mean(axis=0)

    for sensor, error in zip(
        SENSOR_COLUMNS,
        mean_sensor_error
    ):
        sensor_contributions.append({
            "event": event_name,
            "sensor": sensor,
            "mean_reconstruction_error": float(error)
        })

sensor_contribution_df = pd.DataFrame(
    sensor_contributions
)

sensor_pivot = sensor_contribution_df.pivot(
    index="sensor",
    columns="event",
    values="mean_reconstruction_error"
)

display(sensor_pivot)


# COMMAND ----------


sensor_pivot.plot(
    kind="bar",
    figsize=(13, 6)
)

plt.title("Sensor-wise Reconstruction Error Across Failure Events")
plt.xlabel("Sensor")
plt.ylabel("Mean Reconstruction Error")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)
plt.legend(title="Failure event")
plt.tight_layout()
plt.show()


# COMMAND ----------


# Persist sequence-level predictions as a Delta table
test_spark_df = spark.createDataFrame(test_results_df)

(
    test_spark_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        "intellimaintain.gold.lstm_test_predictions"
    )
)

print("LSTM test predictions saved successfully.")


# COMMAND ----------


from pyspark.sql import functions as F
import numpy as np
import pandas as pd
import torch

TEST_MONTHS = [
    ("2020-04-01", "2020-05-01", "April"),
    ("2020-05-01", "2020-06-01", "May"),
    ("2020-06-01", "2020-07-01", "June"),
    ("2020-07-01", "2020-08-01", "July"),
    ("2020-08-01", "2020-09-01", "August"),
    ("2020-09-01", "2020-10-01", "September")
]

TEST_RESULTS = []

# Use the calibrated threshold
LSTM_THRESHOLD = float(threshold_995)

reloaded_model.eval()

for start_date, end_date, month_name in TEST_MONTHS:

    print(f"\nProcessing {month_name} 2020...")

    # Include 15 minutes of lookback for sequence construction
    month_df = (
        segmented
        .filter(
            (F.col("event_timestamp") >=
             F.to_timestamp(F.lit(start_date)) - F.expr("INTERVAL 15 MINUTES")) &
            (F.col("event_timestamp") <
             F.to_timestamp(F.lit(end_date)))
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
    )

    month_pd = month_df.toPandas().reset_index(drop=True)

    print("Records including lookback:", len(month_pd))

    if month_pd.empty:
        print("No records found.")
        continue

    # Transform using February-fitted scaler
    month_scaled = reloaded_scaler.transform(
        month_pd[SENSOR_COLUMNS].astype(np.float32)
    ).astype(np.float32)

    # Create sequences without crossing segment boundaries
    X_month, y_month, ts_month, skipped = create_lstm_sequences(
        month_pd,
        month_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )

    if len(X_month) == 0:
        print("No valid sequences.")
        continue

    # Keep only sequences ending within the target month
    ts_month = pd.to_datetime(ts_month)

    keep = (
        (ts_month >= pd.Timestamp(start_date)) &
        (ts_month < pd.Timestamp(end_date))
    )

    X_month = X_month[keep]
    y_month = y_month[keep]
    ts_month = ts_month[keep]

    # Score in batches
    month_errors = []

    with torch.no_grad():

        for i in range(0, len(X_month), 512):

            batch_np = X_month[i:i+512]

            batch = torch.tensor(
                batch_np,
                dtype=torch.float32
            ).to(device)

            reconstructed = reloaded_model(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=(1, 2)
            )

            month_errors.extend(
                errors.cpu().numpy()
            )

    month_errors = np.asarray(month_errors)

    month_result = pd.DataFrame({
        "event_timestamp": ts_month,
        "reconstruction_error": month_errors,
        "is_documented_failure": y_month.astype(int)
    })

    month_result["month"] = month_name
    month_result["is_anomaly"] = (
        month_result["reconstruction_error"] > LSTM_THRESHOLD
    ).astype(int)

    TEST_RESULTS.append(month_result)

    print("Sequences scored:", len(month_result))
    print("Anomalies detected:", month_result["is_anomaly"].sum())
    print("Documented failure sequences:",
          month_result["is_documented_failure"].sum())

    # Release month-specific large arrays
    del X_month, month_scaled, month_pd

print("\nMONTH-WISE TEST SCORING COMPLETED")


# COMMAND ----------

test_results_df = pd.concat(
    TEST_RESULTS,
    ignore_index=True
)

monthly_summary = (
    test_results_df
    .groupby("month")
    .agg(
        total_sequences=("is_anomaly", "size"),
        anomalies_detected=("is_anomaly", "sum"),
        documented_failure_sequences=(
            "is_documented_failure", "sum"
        )
    )
    .reset_index()
)

monthly_summary["anomaly_percentage"] = (
    monthly_summary["anomalies_detected"] /
    monthly_summary["total_sequences"] * 100
)

display(monthly_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ``02_CNN_Autoencoder

# COMMAND ----------


import numpy as np
import pandas as pd
import json
import joblib
import torch
import torch.nn as nn

from pyspark.sql import functions as F

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

# Restore original configuration
with open(f"{MODEL_DIR}/lstm_autoencoder_config.json") as f:
    config = json.load(f)

SENSOR_COLUMNS = config["sensor_columns"]
WINDOW_SIZE = config["window_size"]
SEQUENCE_STRIDE = config["sequence_stride"]

# Restore February-fitted scaler
scaler = joblib.load(
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

device = torch.device("cpu")

print("CONFIGURATION RESTORED")
print("Sensors:", SENSOR_COLUMNS)
print("Window size:", WINDOW_SIZE)
print("Stride:", SEQUENCE_STRIDE)
print("Scaler:", type(scaler).__name__)


# COMMAND ----------


segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

def load_month(start_date, end_date):

    return (
        segmented
        .filter(
            (F.col("event_timestamp") >= start_date) &
            (F.col("event_timestamp") < end_date)
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
        .toPandas()
        .reset_index(drop=True)
    )

train_pd = load_month(
    "2020-02-01",
    "2020-03-01"
)

validation_pd = load_month(
    "2020-03-01",
    "2020-04-01"
)

print("February records:", len(train_pd))
print("March records:", len(validation_pd))


# COMMAND ----------


def create_lstm_sequences(
    dataframe,
    scaled_data,
    window_size=60,
    stride=5
):

    sequences = []
    labels = []
    timestamps = []

    dataframe = dataframe.reset_index(drop=True)

    for segment_id, group in dataframe.groupby("segment_id"):

        positions = group.index.to_numpy()

        times = pd.to_datetime(
            group["event_timestamp"]
        ).to_numpy()

        gaps = (
            np.diff(times) /
            np.timedelta64(1, "s")
        )

        # Split at gaps greater than 30 seconds
        split_points = np.where(gaps > 30)[0] + 1

        continuous_groups = np.split(
            positions,
            split_points
        )

        for position_group in continuous_groups:

            if len(position_group) < window_size:
                continue

            segment_data = scaled_data[position_group]

            for start in range(
                0,
                len(segment_data) - window_size + 1,
                stride
            ):

                end = start + window_size

                final_position = position_group[end - 1]

                sequences.append(
                    segment_data[start:end]
                )

                labels.append(
                    dataframe.loc[
                        final_position,
                        "is_documented_failure"
                    ]
                )

                timestamps.append(
                    dataframe.loc[
                        final_position,
                        "event_timestamp"
                    ]
                )

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(labels),
        np.asarray(timestamps)
    )

print("Sequence generator restored.")


# COMMAND ----------


train_scaled = scaler.transform(
    train_pd[SENSOR_COLUMNS].astype(np.float32)
).astype(np.float32)

validation_scaled = scaler.transform(
    validation_pd[SENSOR_COLUMNS].astype(np.float32)
).astype(np.float32)

print("February scaling completed.")
print("March scaling completed.")


# COMMAND ----------


X_train_lstm, y_train_lstm, ts_train_lstm = (
    create_lstm_sequences(
        train_pd,
        train_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

X_val_lstm, y_val_lstm, ts_val_lstm = (
    create_lstm_sequences(
        validation_pd,
        validation_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

print("SEQUENCE PREPARATION COMPLETED")

print("Training:", X_train_lstm.shape)
print("Validation:", X_val_lstm.shape)

print("Training nulls:", np.isnan(X_train_lstm).sum())
print("Validation nulls:", np.isnan(X_val_lstm).sum())


# COMMAND ----------

assert X_train_lstm.shape[1:] == (60, 7)
assert X_val_lstm.shape[1:] == (60, 7)

assert np.isfinite(X_train_lstm).all()
assert np.isfinite(X_val_lstm).all()

print("CNN TRAINING DATA READY")

# COMMAND ----------

from torch.utils.data import TensorDataset, DataLoader

BATCH_SIZE = 256

X_train_tensor = torch.tensor(
    X_train_lstm,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_lstm,
    dtype=torch.float32
)

train_loader = DataLoader(
    TensorDataset(X_train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

# COMMAND ----------


import torch
import torch.nn as nn

device = torch.device("cpu")

class CNNAutoencoder(nn.Module):

    def __init__(self, input_channels=7):

        super().__init__()

        # CNN Encoder
        self.encoder = nn.Sequential(

            nn.Conv1d(
                in_channels=input_channels,
                out_channels=32,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                in_channels=32,
                out_channels=16,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.ReLU()
        )

        # CNN Decoder
        self.decoder = nn.Sequential(

            nn.ConvTranspose1d(
                in_channels=16,
                out_channels=32,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.ConvTranspose1d(
                in_channels=32,
                out_channels=input_channels,
                kernel_size=4,
                stride=2,
                padding=1
            )
        )

    def forward(self, x):

        # Convert (batch, time, sensors)
        # to (batch, sensors, time)
        x = x.transpose(1, 2)

        encoded = self.encoder(x)

        decoded = self.decoder(encoded)

        return decoded.transpose(1, 2)


print("CNN AUTOENCODER ARCHITECTURE DEFINED")


# COMMAND ----------


cnn_model = CNNAutoencoder(
    input_channels=7
).to(device)

parameter_count = sum(
    p.numel() for p in cnn_model.parameters()
)

sample = torch.randn(5, 60, 7).to(device)

with torch.no_grad():
    output = cnn_model(sample)

print("CNN MODEL CREATED")
print("Parameters:", parameter_count)
print("Input shape:", tuple(sample.shape))
print("Output shape:", tuple(output.shape))

assert output.shape == sample.shape

print("ARCHITECTURE VALIDATION SUCCESSFUL")


# COMMAND ----------

cnn_model = CNNAutoencoder().to(device)

print("CNN AUTOENCODER CREATED")
print(
    "Parameters:",
    sum(p.numel() for p in cnn_model.parameters())
)

sample = torch.randn(5, 60, 7).to(device)

with torch.no_grad():
    output = cnn_model(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)

# COMMAND ----------


import os
import copy
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

CNN_MODEL_PATH = f"{MODEL_DIR}/cnn_autoencoder.pt"
CNN_CONFIG_PATH = f"{MODEL_DIR}/cnn_autoencoder_config.json"

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    cnn_model.parameters(),
    lr=0.001
)

EPOCHS = 20
PATIENCE = 4

best_val_loss = float("inf")
patience_counter = 0

train_losses = []
val_losses = []

for epoch in range(EPOCHS):

    # Training
    cnn_model.train()
    train_total = 0

    for (batch,) in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed = cnn_model(batch)

        loss = criterion(reconstructed, batch)

        loss.backward()
        optimizer.step()

        train_total += loss.item()

    avg_train = train_total / len(train_loader)

    # Validation
    cnn_model.eval()
    val_total = 0

    with torch.no_grad():

        for (batch,) in val_loader:

            batch = batch.to(device)

            reconstructed = cnn_model(batch)

            loss = criterion(reconstructed, batch)

            val_total += loss.item()

    avg_val = val_total / len(val_loader)

    train_losses.append(avg_train)
    val_losses.append(avg_val)

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {avg_train:.6f} | "
        f"Validation Loss: {avg_val:.6f}"
    )

    if avg_val < best_val_loss:

        best_val_loss = avg_val
        patience_counter = 0

        # Save best model immediately
        torch.save(
            cnn_model.state_dict(),
            CNN_MODEL_PATH
        )

        print("Best checkpoint saved.")

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Restore best checkpoint
cnn_model.load_state_dict(
    torch.load(
        CNN_MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

cnn_model.eval()

# Save configuration
cnn_config = {
    "model_name": "IntelliMaintain_CNN_Autoencoder",
    "input_channels": 7,
    "window_size": 60,
    "sequence_stride": 5,
    "batch_size": BATCH_SIZE,
    "training_period": "February 2020",
    "validation_period": "March 2020",
    "best_validation_loss": float(best_val_loss),
    "threshold_calibration": "Pending",
    "random_seed": 42
}

with open(CNN_CONFIG_PATH, "w") as f:
    json.dump(cnn_config, f, indent=4)

print("\nCNN TRAINING COMPLETED")
print("Best validation loss:", best_val_loss)
print("Model saved:", CNN_MODEL_PATH)
print("Configuration saved:", CNN_CONFIG_PATH)


# COMMAND ----------

plt.figure(figsize=(10, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("CNN Autoencoder Training Performance")

plt.legend()
plt.grid(alpha=0.3)
plt.show()

# COMMAND ----------


import torch
import torch.nn as nn
import numpy as np
import json

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

device = torch.device("cpu")

# Recreate architecture
cnn_reloaded = CNNAutoencoder(
    input_channels=7
).to(device)

# Load best saved checkpoint
cnn_reloaded.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/cnn_autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)

cnn_reloaded.eval()

print("CNN MODEL RECOVERED")

# Verify inference
sample = torch.tensor(
    X_val_lstm[:5],
    dtype=torch.float32
).to(device)

with torch.no_grad():
    reconstructed = cnn_reloaded(sample)

print("Input shape:", tuple(sample.shape))
print("Output shape:", tuple(reconstructed.shape))


# COMMAND ----------


from torch.utils.data import DataLoader, TensorDataset

cnn_val_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_val_lstm, dtype=torch.float32)
    ),
    batch_size=512,
    shuffle=False
)

cnn_val_errors = []

with torch.no_grad():

    for (batch,) in cnn_val_loader:

        batch = batch.to(device)

        reconstructed = cnn_reloaded(batch)

        errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=(1, 2)
        )

        cnn_val_errors.extend(
            errors.cpu().numpy()
        )

cnn_val_errors = np.asarray(cnn_val_errors)

print("CNN MARCH VALIDATION")
print("Sequences:", len(cnn_val_errors))
print("Mean:", np.mean(cnn_val_errors))
print("Median:", np.median(cnn_val_errors))
print("Std Dev:", np.std(cnn_val_errors))
print("Minimum:", np.min(cnn_val_errors))
print("Maximum:", np.max(cnn_val_errors))


# COMMAND ----------


cnn_percentiles = [90, 95, 99, 99.5, 99.9]

cnn_threshold_results = []

for p in cnn_percentiles:

    threshold = np.percentile(
        cnn_val_errors,
        p
    )

    flagged = np.sum(
        cnn_val_errors > threshold
    )

    cnn_threshold_results.append({
        "Percentile": p,
        "Threshold": float(threshold),
        "Flagged_sequences": int(flagged),
        "Flagged_percentage": (
            flagged / len(cnn_val_errors) * 100
        )
    })

cnn_threshold_df = pd.DataFrame(
    cnn_threshold_results
)

display(cnn_threshold_df)


# COMMAND ----------


cnn_calibration = {
    "model_name": "IntelliMaintain_CNN_Autoencoder",
    "validation_period": "March 2020",
    "sequence_count": int(len(cnn_val_errors)),
    "mean_error": float(np.mean(cnn_val_errors)),
    "median_error": float(np.median(cnn_val_errors)),
    "thresholds": {
        str(p): float(np.percentile(cnn_val_errors, p))
        for p in [99, 99.5, 99.9]
    }
}

with open(
    f"{MODEL_DIR}/cnn_threshold_calibration.json",
    "w"
) as f:
    json.dump(cnn_calibration, f, indent=4)

print("CNN calibration saved successfully.")


# COMMAND ----------


import json
import numpy as np
import pandas as pd
import torch

from pyspark.sql import functions as F

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

with open(
    f"{MODEL_DIR}/cnn_threshold_calibration.json"
) as f:
    cnn_calibration = json.load(f)

CNN_THRESHOLD = float(
    cnn_calibration["thresholds"]["99.5"]
)

segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

print("CNN threshold:", CNN_THRESHOLD)
print("Test source records:", segmented.count())
print("CNN model ready:", cnn_reloaded.training is False)


# COMMAND ----------


TEST_MONTHS = [
    ("2020-04-01", "2020-05-01", "April"),
    ("2020-05-01", "2020-06-01", "May"),
    ("2020-06-01", "2020-07-01", "June"),
    ("2020-07-01", "2020-08-01", "July"),
    ("2020-08-01", "2020-09-01", "August"),
    ("2020-09-01", "2020-10-01", "September")
]

CNN_TEST_RESULTS = []

cnn_reloaded.eval()

for start_date, end_date, month_name in TEST_MONTHS:

    print(f"\nProcessing {month_name} 2020")

    month_pd = (
        segmented
        .filter(
            (F.col("event_timestamp") >=
             F.to_timestamp(F.lit(start_date)) -
             F.expr("INTERVAL 15 MINUTES")) &
            (F.col("event_timestamp") <
             F.to_timestamp(F.lit(end_date)))
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
        .toPandas()
        .reset_index(drop=True)
    )

    if month_pd.empty:
        print("No records found.")
        continue

    month_scaled = reloaded_scaler.transform(
        month_pd[SENSOR_COLUMNS].astype(np.float32)
    ).astype(np.float32)

    X_month, y_month, ts_month = create_lstm_sequences(
        month_pd,
        month_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )

    ts_month = pd.to_datetime(ts_month)

    # Retain sequences ending within target month
    keep = (
        (ts_month >= pd.Timestamp(start_date)) &
        (ts_month < pd.Timestamp(end_date))
    )

    X_month = X_month[keep]
    y_month = y_month[keep]
    ts_month = ts_month[keep]

    month_errors = []

    with torch.no_grad():

        for i in range(0, len(X_month), 512):

            batch = torch.tensor(
                X_month[i:i+512],
                dtype=torch.float32
            ).to(device)

            reconstructed = cnn_reloaded(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=(1, 2)
            )

            month_errors.extend(
                errors.cpu().numpy()
            )

    month_errors = np.asarray(month_errors)

    result = pd.DataFrame({
        "event_timestamp": ts_month,
        "reconstruction_error": month_errors,
        "is_documented_failure": y_month.astype(int),
        "month": month_name
    })

    result["is_anomaly"] = (
        result["reconstruction_error"] > CNN_THRESHOLD
    ).astype(int)

    CNN_TEST_RESULTS.append(result)

    print("Sequences:", len(result))
    print("Anomalies:", result["is_anomaly"].sum())
    print(
        "Documented failure sequences:",
        result["is_documented_failure"].sum()
    )

    del month_pd, month_scaled, X_month

print("\nCNN TEST INFERENCE COMPLETED")


# COMMAND ----------


cnn_test_df = pd.concat(
    CNN_TEST_RESULTS,
    ignore_index=True
)

cnn_monthly_summary = (
    cnn_test_df
    .groupby("month")
    .agg(
        total_sequences=("is_anomaly", "size"),
        anomalies_detected=("is_anomaly", "sum"),
        documented_failure_sequences=(
            "is_documented_failure", "sum"
        )
    )
    .reset_index()
)

cnn_monthly_summary["anomaly_percentage"] = (
    cnn_monthly_summary["anomalies_detected"] /
    cnn_monthly_summary["total_sequences"] * 100
)

display(cnn_monthly_summary)


# COMMAND ----------


cnn_test_spark_df = spark.createDataFrame(cnn_test_df)

(
    cnn_test_spark_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        "intellimaintain.gold.cnn_test_predictions"
    )
)

print("CNN test predictions persisted successfully.")


# COMMAND ----------


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

y_true_cnn = cnn_test_df[
    "is_documented_failure"
].astype(int)

y_pred_cnn = cnn_test_df[
    "is_anomaly"
].astype(int)

cm_cnn = confusion_matrix(
    y_true_cnn,
    y_pred_cnn,
    labels=[0, 1]
)

print("CNN CONFUSION MATRIX")
print("--------------------")
print(cm_cnn)

print("\nCNN CLASSIFICATION METRICS")
print("--------------------------")

cnn_precision = precision_score(
    y_true_cnn, y_pred_cnn, zero_division=0
)

cnn_recall = recall_score(
    y_true_cnn, y_pred_cnn, zero_division=0
)

cnn_f1 = f1_score(
    y_true_cnn, y_pred_cnn, zero_division=0
)

print("Precision:", cnn_precision)
print("Recall:", cnn_recall)
print("F1 Score:", cnn_f1)

print("\nDETAILED CLASSIFICATION REPORT")

print(
    classification_report(
        y_true_cnn,
        y_pred_cnn,
        target_names=[
            "Not documented failure",
            "Documented failure"
        ],
        zero_division=0
    )
)


# COMMAND ----------


failure_events = [
    ("F1", "2020-04-18 00:00:00", "2020-04-19 00:00:00"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00")
]

cnn_event_results = []

for name, start, end in failure_events:

    event_data = cnn_test_df[
        (cnn_test_df["event_timestamp"] >= pd.Timestamp(start)) &
        (cnn_test_df["event_timestamp"] < pd.Timestamp(end))
    ].copy()

    total = len(event_data)
    detected = int(event_data["is_anomaly"].sum())

    cnn_event_results.append({
        "event": name,
        "total_sequences": total,
        "anomalies_detected": detected,
        "detection_percentage": (
            detected / total * 100 if total else 0
        ),
        "event_detected": detected > 0
    })

cnn_event_df = pd.DataFrame(cnn_event_results)

display(cnn_event_df)


# COMMAND ----------


model_comparison = pd.DataFrame([
    {
        "Model": "LSTM Autoencoder",
        "Precision": 0.5728720147,
        "Recall": 0.9443135935,
        "F1_Score": 0.7131241265,
        "Anomalies": 9798
    },
    {
        "Model": "CNN Autoencoder",
        "Precision": cnn_precision,
        "Recall": cnn_recall,
        "F1_Score": cnn_f1,
        "Anomalies": int(y_pred_cnn.sum())
    }
])

display(model_comparison)


# COMMAND ----------


import os
import json
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from pyspark.sql import functions as F

MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

device = torch.device("cpu")

# Restore original LSTM configuration
with open(
    f"{MODEL_DIR}/lstm_autoencoder_config.json"
) as f:
    base_config = json.load(f)

SENSOR_COLUMNS = base_config["sensor_columns"]
WINDOW_SIZE = base_config["window_size"]
SEQUENCE_STRIDE = base_config["sequence_stride"]

# Reuse original February-fitted scaler
scaler = joblib.load(
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

# Load persistent segmented data
segmented = spark.table(
    "intellimaintain.gold.sensor_segmented"
)

def load_month(start_date, end_date):

    return (
        segmented
        .filter(
            (F.col("event_timestamp") >= start_date) &
            (F.col("event_timestamp") < end_date)
        )
        .select(
            "event_timestamp",
            "segment_id",
            "is_documented_failure",
            *SENSOR_COLUMNS
        )
        .orderBy("event_timestamp")
        .toPandas()
        .reset_index(drop=True)
    )

train_pd = load_month(
    "2020-02-01",
    "2020-03-01"
)

validation_pd = load_month(
    "2020-03-01",
    "2020-04-01"
)

print("GRU DATA PREPARATION")
print("February records:", len(train_pd))
print("March records:", len(validation_pd))
print("Sensors:", SENSOR_COLUMNS)
print("Window:", WINDOW_SIZE)
print("Stride:", SEQUENCE_STRIDE)
print("Scaler restored:", type(scaler).__name__)
