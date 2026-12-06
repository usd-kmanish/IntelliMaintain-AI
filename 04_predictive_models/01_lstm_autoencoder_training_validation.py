# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — LSTM Autoencoder Training and Validation
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Train the LSTM autoencoder on normal-operation February 2020 sequences and validate reconstruction loss on held-out data.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.gold.sensor_features` / `intellimaintain.gold.sensor_segmented` (60-timestep, 7-sensor sequences)
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Trained LSTM autoencoder, scaler, and validation reconstruction-error distribution
# MAGIC - Model artifacts under `/Volumes/intellimaintain/ml/model_artifacts`
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - PyTorch (torch), scikit-learn StandardScaler, pandas, numpy
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 04, step 1. Obsolete first-attempt cell referencing a misspelled catalog table was removed in this repository copy (original notebook untouched). Sequence preparation and train/validation splits are defined here and reused by the test-evaluation notebook.

# COMMAND ----------


print("=== CURRENT DATABRICKS CONTEXT ===")

print("Current catalog:")
spark.sql("SELECT current_catalog()").show(truncate=False)

print("Current schema:")
spark.sql("SELECT current_schema()").show(truncate=False)

print("\n=== AVAILABLE CATALOGS ===")
spark.sql("SHOW CATALOGS").show(truncate=False)

print("\n=== SCHEMAS IN INTELLIMAINTAIN ===")

try:
    spark.sql("SHOW SCHEMAS IN intellimaintain").show(truncate=False)
except Exception as e:
    print("Catalog lookup error:", str(e))

print("\n=== TABLES IN GOLD SCHEMA ===")

try:
    spark.sql("SHOW TABLES IN intellimaintain.gold").show(truncate=False)
except Exception as e:
    print("Gold schema lookup error:", str(e))


# COMMAND ----------


spark.sql("USE CATALOG intellimaintain")
spark.sql("USE SCHEMA gold")

print("Current catalog:")
spark.sql("SELECT current_catalog()").show()

print("Current schema:")
spark.sql("SELECT current_schema()").show()


# COMMAND ----------


from pyspark.sql import functions as F

FEATURE_TABLE = "intellimaintain.gold.sensor_features"

df = spark.table(FEATURE_TABLE)

sensor_cols = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current"
]

print("=== LSTM INPUT DATA CHECK ===")

print("Total records:", df.count())

df.select(
    F.min("event_timestamp").alias("first_timestamp"),
    F.max("event_timestamp").alias("last_timestamp"),
    F.countDistinct("event_timestamp").alias("distinct_timestamps")
).show(truncate=False)

print("Sensor null counts:")

df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in sensor_cols
]).show()

print("Failure label distribution:")

df.groupBy("is_documented_failure").count().show()

print("Segment distribution:")

df.groupBy("segment_id").count().orderBy("segment_id").show(10)


# COMMAND ----------


from pyspark.sql import functions as F

FEATURE_TABLE = "intellimaintain.gold.sensor_features"

df = spark.table(FEATURE_TABLE)

print("========== MONTHLY FAILURE DISTRIBUTION ==========")

monthly = (
    df.withColumn("month", F.date_format("event_timestamp", "yyyy-MM"))
      .groupBy("month")
      .agg(
          F.count("*").alias("total_records"),
          F.sum("is_documented_failure").alias("failure_records"),
          F.countDistinct("segment_id").alias("segments")
      )
      .orderBy("month")
)

display(monthly)

print("========== SEGMENT SUMMARY ==========")

segments = (
    df.groupBy("segment_id")
      .agg(
          F.min("event_timestamp").alias("start_time"),
          F.max("event_timestamp").alias("end_time"),
          F.count("*").alias("records"),
          F.sum("is_documented_failure").alias("failure_records"),
          F.min("event_timestamp").alias("first_timestamp")
      )
      .orderBy("segment_id")
)

display(segments.limit(25))

print("========== LABEL DISTRIBUTION BY PERIOD ==========")

df.withColumn(
    "dataset_period",
    F.when(F.col("event_timestamp") < F.lit("2020-03-01"), "TRAIN")
     .when(F.col("event_timestamp") < F.lit("2020-04-01"), "VALIDATION")
     .otherwise("TEST")
).groupBy(
    "dataset_period", "is_documented_failure"
).count().orderBy(
    "dataset_period", "is_documented_failure"
).show(20, truncate=False)


# COMMAND ----------


import numpy as np
import pandas as pd

from pyspark.sql import functions as F

FEATURE_TABLE = "intellimaintain.gold.sensor_features"

SENSOR_COLS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current"
]

WINDOW_SIZE = 60

df = spark.table(FEATURE_TABLE)

# Chronological boundaries
train_spark = (
    df.filter(
        (F.col("event_timestamp") >= F.lit("2020-02-01")) &
        (F.col("event_timestamp") < F.lit("2020-03-01"))
    )
)

validation_spark = (
    df.filter(
        (F.col("event_timestamp") >= F.lit("2020-03-01")) &
        (F.col("event_timestamp") < F.lit("2020-04-01"))
    )
)

test_spark = (
    df.filter(
        F.col("event_timestamp") >= F.lit("2020-04-01")
    )
)

# Keep only necessary columns
selected_cols = [
    "event_timestamp",
    "segment_id",
    "is_documented_failure"
] + SENSOR_COLS

train_pdf = (
    train_spark.select(*selected_cols)
    .orderBy("event_timestamp")
    .toPandas()
)

validation_pdf = (
    validation_spark.select(*selected_cols)
    .orderBy("event_timestamp")
    .toPandas()
)

print("TRAIN:", train_pdf.shape)
print("VALIDATION:", validation_pdf.shape)

print("Training failure labels:",
      train_pdf["is_documented_failure"].sum())

print("Validation failure labels:",
      validation_pdf["is_documented_failure"].sum())

print("Training segments:",
      train_pdf["segment_id"].nunique())

print("Validation segments:",
      validation_pdf["segment_id"].nunique())


# COMMAND ----------


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Fit only on February observations
X_train_raw = train_pdf[SENSOR_COLS].to_numpy(
    dtype=np.float32
)

X_validation_raw = validation_pdf[SENSOR_COLS].to_numpy(
    dtype=np.float32
)

X_train_scaled = scaler.fit_transform(
    X_train_raw
).astype(np.float32)

X_validation_scaled = scaler.transform(
    X_validation_raw
).astype(np.float32)

print("Training scaled shape:", X_train_scaled.shape)
print("Validation scaled shape:", X_validation_scaled.shape)

print("Training mean:", np.round(X_train_scaled.mean(axis=0), 3))
print("Training std:", np.round(X_train_scaled.std(axis=0), 3))


# COMMAND ----------


import torch
from torch.utils.data import Dataset

class SensorSequenceDataset(Dataset):

    def __init__(
        self,
        scaled_data,
        source_pdf,
        window_size=60
    ):
        self.data = scaled_data
        self.window_size = window_size
        self.groups = []

        # Build valid sequence ranges within each segment
        segment_values = source_pdf["segment_id"].to_numpy()

        for segment_id in pd.unique(segment_values):

            positions = np.flatnonzero(
                segment_values == segment_id
            )

            if len(positions) < window_size:
                continue

            # Ensure rows in each segment are consecutive
            split_points = np.where(
                np.diff(positions) != 1
            )[0] + 1

            continuous_runs = np.split(
                positions,
                split_points
            )

            for run in continuous_runs:
                if len(run) >= window_size:
                    start = int(run[0])
                    end = int(run[-1]) + 1

                    self.groups.append((start, end))

        self.sequence_count = sum(
            end - start - window_size + 1
            for start, end in self.groups
        )

    def __len__(self):
        return self.sequence_count

    def __getitem__(self, idx):
        for start, end in self.groups:
            count = end - start - self.window_size + 1

            if idx < count:
                position = start + idx

                sequence = self.data[
                    position:position + self.window_size
                ]

                return torch.from_numpy(
                    sequence.copy()
                )

            idx -= count

        raise IndexError("Sequence index out of range")


train_dataset = SensorSequenceDataset(
    X_train_scaled,
    train_pdf,
    WINDOW_SIZE
)

validation_dataset = SensorSequenceDataset(
    X_validation_scaled,
    validation_pdf,
    WINDOW_SIZE
)

print("=== SEQUENCE GENERATION RESULTS ===")
print("Window size:", WINDOW_SIZE)
print("Training sequences:", len(train_dataset))
print("Validation sequences:", len(validation_dataset))
print("Training segment runs:", len(train_dataset.groups))
print("Validation segment runs:", len(validation_dataset.groups))

sample = train_dataset[0]

print("Sample tensor shape:", sample.shape)
print("Sample tensor type:", sample.dtype)


# COMMAND ----------

# MAGIC
# MAGIC %pip install torch
# MAGIC

# COMMAND ----------


dbutils.library.restartPython()


# COMMAND ----------


import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device:", "GPU" if torch.cuda.is_available() else "CPU")


# COMMAND ----------


# Verify the source table and required columns

from pyspark.sql import functions as F

SOURCE_TABLE = "intellimaintain.gold.sensor_labeled"

df = spark.table(SOURCE_TABLE)

sensor_columns = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

required_columns = sensor_columns + [
    "event_timestamp",
    "is_documented_failure",
    "segment_id"
]

missing = [c for c in required_columns if c not in df.columns]

print("Source table:", SOURCE_TABLE)
print("Total records:", df.count())
print("Missing columns:", missing)

display(
    df.select(
        "event_timestamp",
        "segment_id",
        "is_documented_failure",
        *sensor_columns
    ).orderBy("event_timestamp").limit(10)
)


# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.window import Window

SOURCE_TABLE = "intellimaintain.gold.sensor_labeled"

df = spark.table(SOURCE_TABLE)

# Ensure timestamps are correctly typed
df = df.withColumn(
    "event_timestamp",
    F.to_timestamp("event_timestamp")
)

# Global chronological ordering (single equipment timeline)
w_order = Window.orderBy("event_timestamp")

# Previous observation timestamp
df = df.withColumn(
    "previous_timestamp",
    F.lag("event_timestamp").over(w_order)
)

# Identify gaps greater than 30 seconds
df = df.withColumn(
    "time_gap_seconds",
    F.col("event_timestamp").cast("long")
    - F.col("previous_timestamp").cast("long")
)

df = df.withColumn(
    "new_segment",
    F.when(
        F.col("previous_timestamp").isNull()
        | (F.col("time_gap_seconds") > 30),
        1
    ).otherwise(0)
)

# Generate sequential segment IDs
w_running = w_order.rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

df = df.withColumn(
    "segment_id",
    F.sum("new_segment").over(w_running)
)

segmented = df.drop(
    "previous_timestamp",
    "time_gap_seconds",
    "new_segment"
)

print("SEGMENT GENERATION COMPLETED")
print("Total records:", segmented.count())

display(
    segmented.groupBy("segment_id")
    .agg(
        F.min("event_timestamp").alias("start_time"),
        F.max("event_timestamp").alias("end_time"),
        F.count("*").alias("records")
    )
    .orderBy("segment_id")
    .limit(30)
)


# COMMAND ----------


print("SEGMENT VALIDATION")

print("Distinct segments:", segmented.select("segment_id").distinct().count())

print("Null segment IDs:",
      segmented.filter(F.col("segment_id").isNull()).count())

display(
    segmented.select(
        "event_timestamp",
        "segment_id",
        "is_documented_failure",
        "TP2", "TP3", "H1",
        "Oil_temperature", "Motor_current"
    ).orderBy("event_timestamp").limit(20)
)


# COMMAND ----------


import pandas as pd
import numpy as np

from pyspark.sql import functions as F

SENSOR_COLUMNS = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

# Keep only fields required for LSTM
lstm_source = segmented.select(
    "event_timestamp",
    "segment_id",
    "is_documented_failure",
    *SENSOR_COLUMNS
)

# Chronological split
train_spark = lstm_source.filter(
    F.date_format("event_timestamp", "yyyy-MM") == "2020-02"
)

validation_spark = lstm_source.filter(
    F.date_format("event_timestamp", "yyyy-MM") == "2020-03"
)

test_spark = lstm_source.filter(
    F.date_format("event_timestamp", "yyyy-MM") >= "2020-04"
)

# Convert only the training and validation periods initially
train_pd = train_spark.orderBy("event_timestamp").toPandas()
validation_pd = validation_spark.orderBy("event_timestamp").toPandas()

print("TRAINING DATA")
print("Rows:", len(train_pd))
print("Failure labels:", train_pd["is_documented_failure"].sum())
print("Segments:", train_pd["segment_id"].nunique())

print("\nVALIDATION DATA")
print("Rows:", len(validation_pd))
print("Failure labels:", validation_pd["is_documented_failure"].sum())
print("Segments:", validation_pd["segment_id"].nunique())

print("\nTRAINING SENSOR NULLS")
print(train_pd[SENSOR_COLUMNS].isnull().sum())

print("\nVALIDATION SENSOR NULLS")
print(validation_pd[SENSOR_COLUMNS].isnull().sum())

print("\nTRAINING DATE RANGE")
print(train_pd["event_timestamp"].min(),
      "to", train_pd["event_timestamp"].max())

print("\nVALIDATION DATE RANGE")
print(validation_pd["event_timestamp"].min(),
      "to", validation_pd["event_timestamp"].max())


# COMMAND ----------


print("TRAINING ROWS:", len(train_pd))
print("VALIDATION ROWS:", len(validation_pd))

print("\nTRAINING FAILURE LABELS:")
print(train_pd["is_documented_failure"].value_counts(dropna=False))

print("\nVALIDATION FAILURE LABELS:")
print(validation_pd["is_documented_failure"].value_counts(dropna=False))

print("\nTRAINING SENSOR NULLS:")
print(train_pd[SENSOR_COLUMNS].isnull().sum())

print("\nVALIDATION SENSOR NULLS:")
print(validation_pd[SENSOR_COLUMNS].isnull().sum())

print("\nSEGMENTS IN TRAINING:", train_pd["segment_id"].nunique())
print("SEGMENTS IN VALIDATION:", validation_pd["segment_id"].nunique())


# COMMAND ----------


import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from numpy.lib.stride_tricks import sliding_window_view

# Configuration
WINDOW_SIZE = 60
SEQUENCE_STRIDE = 5

# Fit scaler ONLY on February training data
scaler = StandardScaler()
scaler.fit(train_pd[SENSOR_COLUMNS].astype("float32"))

print("SCALER FITTED")
print("Sensor count:", len(SENSOR_COLUMNS))
print("Window size:", WINDOW_SIZE)
print("Sequence stride:", SEQUENCE_STRIDE)


def create_sequences(data, scaler, window_size=60, stride=5):
    sequences = []
    labels = []
    timestamps = []
    skipped_segments = 0

    # Each continuous segment is processed independently
    for segment_id, group in data.groupby("segment_id", sort=False):

        group = group.sort_values("event_timestamp")

        values = group[SENSOR_COLUMNS].to_numpy(
            dtype=np.float32
        )

        segment_labels = group[
            "is_documented_failure"
        ].to_numpy(dtype=np.int32)

        segment_timestamps = group[
            "event_timestamp"
        ].to_numpy()

        if len(values) < window_size:
            skipped_segments += 1
            continue

        scaled_values = scaler.transform(values).astype(
            np.float32
        )

        # Shape returned: (samples, features, window)
        windows = sliding_window_view(
            scaled_values,
            window_shape=window_size,
            axis=0
        )

        # Convert to (samples, window, features)
        windows = windows.transpose(0, 2, 1)

        # Sample every fifth window
        windows = windows[::stride]

        # Label and timestamp of the final observation
        end_indices = np.arange(
            window_size - 1,
            len(values),
            stride
        )

        sequences.append(windows)
        labels.append(segment_labels[end_indices])
        timestamps.append(segment_timestamps[end_indices])

    if not sequences:
        raise ValueError("No valid sequences generated.")

    return (
        np.concatenate(sequences, axis=0),
        np.concatenate(labels),
        np.concatenate(timestamps),
        skipped_segments
    )


# Create training sequences
X_train_lstm, y_train_lstm, train_timestamps, train_skipped = (
    create_sequences(
        train_pd,
        scaler,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

# Create validation sequences
X_val_lstm, y_val_lstm, val_timestamps, val_skipped = (
    create_sequences(
        validation_pd,
        scaler,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

print("\nSEQUENCE GENERATION RESULTS")
print("Training shape:", X_train_lstm.shape)
print("Validation shape:", X_val_lstm.shape)

print("Training labels:", np.unique(y_train_lstm, return_counts=True))
print("Validation labels:", np.unique(y_val_lstm, return_counts=True))

print("Training segments skipped:", train_skipped)
print("Validation segments skipped:", val_skipped)

print("Training data type:", X_train_lstm.dtype)
print("Validation data type:", X_val_lstm.dtype)

print("Training sequence nulls:", np.isnan(X_train_lstm).sum())
print("Validation sequence nulls:", np.isnan(X_val_lstm).sum())


# COMMAND ----------


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

# Training configuration
BATCH_SIZE = 256
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 4

# Convert sequences into PyTorch tensors
train_tensor = torch.from_numpy(
    X_train_lstm.astype(np.float32)
)

validation_tensor = torch.from_numpy(
    X_val_lstm.astype(np.float32)
)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    TensorDataset(validation_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))
print("Execution device:", DEVICE)


# LSTM Autoencoder
class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim=7,
        hidden_dim=64,
        latent_dim=32
    ):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.to_latent = nn.Linear(
            hidden_dim,
            latent_dim
        )

        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            input_dim
        )

    def forward(self, x):

        _, (hidden, _) = self.encoder(x)

        latent = self.to_latent(
            hidden[-1]
        )

        repeated = latent.unsqueeze(1).repeat(
            1, x.size(1), 1
        )

        decoded, _ = self.decoder(repeated)

        reconstruction = self.output_layer(decoded)

        return reconstruction


model = LSTMAutoencoder().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nMODEL CREATED")
print("Parameters:", sum(p.numel() for p in model.parameters()))


# COMMAND ----------


best_val_loss = float("inf")
best_model_state = None
patience_counter = 0

train_losses = []
validation_losses = []

for epoch in range(EPOCHS):

    # Training
    model.train()
    running_train_loss = 0.0

    for (batch,) in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = criterion(
            reconstructed,
            batch
        )

        loss.backward()

        optimizer.step()

        running_train_loss += (
            loss.item() * batch.size(0)
        )

    epoch_train_loss = (
        running_train_loss / len(train_tensor)
    )

    # Validation
    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():

        for (batch,) in validation_loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch
            )

            running_val_loss += (
                loss.item() * batch.size(0)
            )

    epoch_val_loss = (
        running_val_loss / len(validation_tensor)
    )

    train_losses.append(epoch_train_loss)
    validation_losses.append(epoch_val_loss)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {epoch_train_loss:.6f} | "
        f"Validation Loss: {epoch_val_loss:.6f}"
    )

    # Early stopping
    if epoch_val_loss < best_val_loss:

        best_val_loss = epoch_val_loss

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# Restore best validation model
if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_model_state)

print("\nTRAINING COMPLETED")
print("Best validation loss:", best_val_loss)


# COMMAND ----------


plt.figure(figsize=(10, 5))

plt.plot(
    train_losses,
    label="Training Loss",
    marker="o"
)

plt.plot(
    validation_losses,
    label="Validation Loss",
    marker="o"
)

plt.title("LSTM Autoencoder Training Performance")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# COMMAND ----------


import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt

model.eval()

val_tensor = torch.tensor(X_val_lstm, dtype=torch.float32)
val_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(val_tensor),
    batch_size=512,
    shuffle=False
)

reconstruction_errors = []

with torch.no_grad():
    for (batch,) in val_loader:
        batch = batch.to(next(model.parameters()).device)
        reconstructed = model(batch)

        # One mean squared reconstruction error per sequence
        batch_errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=(1, 2)
        )

        reconstruction_errors.extend(
            batch_errors.cpu().numpy()
        )

val_errors = np.array(reconstruction_errors)

print("VALIDATION RECONSTRUCTION ERRORS")
print("Number of sequences:", len(val_errors))
print("Mean:", np.mean(val_errors))
print("Std Dev:", np.std(val_errors))
print("Minimum:", np.min(val_errors))
print("Median:", np.median(val_errors))
print("Maximum:", np.max(val_errors))

print("\nPERCENTILE DISTRIBUTION")
for p in [90, 95, 99, 99.5, 99.9]:
    print(f"{p}th percentile: {np.percentile(val_errors, p):.6f}")


# COMMAND ----------


plt.figure(figsize=(12, 5))

plt.hist(val_errors, bins=100)
plt.xlabel("Reconstruction Error")
plt.ylabel("Number of Sequences")
plt.title("LSTM Autoencoder - March Validation Error Distribution")
plt.grid(alpha=0.3)

plt.show()
