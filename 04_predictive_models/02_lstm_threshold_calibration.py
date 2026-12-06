# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — LSTM Reconstruction-Error Threshold Calibration
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Compute March 2020 reconstruction errors with the trained LSTM autoencoder, analyse percentile candidates, and persist the chosen threshold calibration.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - Trained LSTM autoencoder + scaler (Stage 04 step 01)
# MAGIC - `intellimaintain.gold.sensor_labeled` (March 2020 window)
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Threshold calibration JSON (`IntelliMaintain_LSTM_Autoencoder`) under `/Volumes/intellimaintain/ml/model_artifacts`
# MAGIC - Percentile analysis: 90 / 95 / 99 / 99.5 / 99.9
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - PyTorch, pandas, numpy, matplotlib
# MAGIC
# MAGIC ## 5. Evaluation population (kept separate)
# MAGIC Calibration uses **March 2020 validation data**; final test evaluation uses Apr–Sep 2020 in the next notebook.

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

print("Libraries imported successfully")
# Candidate threshold: 99.5th percentile
LSTM_THRESHOLD = np.percentile(val_errors, 99.5)

# Flag high reconstruction errors
val_anomaly_flags = val_errors > LSTM_THRESHOLD

print("LSTM THRESHOLD ANALYSIS")
print("-----------------------")
print(f"Threshold: {LSTM_THRESHOLD:.6f}")
print(f"Total sequences: {len(val_errors):,}")
print(f"Flagged sequences: {val_anomaly_flags.sum():,}")
print(f"Flagged percentage: {val_anomaly_flags.mean()*100:.3f}%")

# Inspect the highest-error sequences
top_indices = np.argsort(val_errors)[-20:][::-1]

top_errors = pd.DataFrame({
    "sequence_index": top_indices,
    "reconstruction_error": val_errors[top_indices]
})

display(top_errors)


# COMMAND ----------

# MAGIC %pip install torch==2.15.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA available:", torch.cuda.is_available())

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

device = torch.device("cpu")
torch.manual_seed(42)
torch.set_num_threads(4)

print("PyTorch:", torch.__version__)
print("Device:", device)

# COMMAND ----------


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

import joblib
import json
import os

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

device = torch.device("cpu")

# Sensor configuration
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
BATCH_SIZE = 256

print("Libraries loaded")
print("PyTorch version:", torch.__version__)
print("Execution device:", device)
print("Sensor count:", len(SENSOR_COLUMNS))


# COMMAND ----------


# Load existing Gold table
sensor_df = spark.table(
    "intellimaintain.gold.sensor_labeled"
)

print("Total records:", sensor_df.count())

# Define chronological window
window_spec = Window.orderBy("event_timestamp")

# Find previous timestamp
sensor_df = sensor_df.withColumn(
    "previous_timestamp",
    F.lag("event_timestamp").over(window_spec)
)

# Mark the beginning of a new segment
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

# Generate global segment IDs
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

print("Distinct segments:", segmented.select("segment_id").distinct().count())
print("Null segment IDs:", segmented.filter(F.col("segment_id").isNull()).count())


# COMMAND ----------


# Select only required columns
required_columns = [
    "event_timestamp",
    "segment_id",
    "is_documented_failure"
] + SENSOR_COLUMNS

sensor_df_selected = segmented.select(*required_columns)

# February training dataset
train_pd = (
    sensor_df_selected
    .filter(
        (F.col("event_timestamp") >= "2020-02-01") &
        (F.col("event_timestamp") < "2020-03-01")
    )
    .orderBy("event_timestamp")
    .toPandas()
)

# March validation dataset
validation_pd = (
    sensor_df_selected
    .filter(
        (F.col("event_timestamp") >= "2020-03-01") &
        (F.col("event_timestamp") < "2020-04-01")
    )
    .orderBy("event_timestamp")
    .toPandas()
)

print("TRAINING DATA")
print("Records:", len(train_pd))
print("Segments:", train_pd["segment_id"].nunique())
print("Date range:", train_pd["event_timestamp"].min(),
      "to", train_pd["event_timestamp"].max())

print("\nVALIDATION DATA")
print("Records:", len(validation_pd))
print("Segments:", validation_pd["segment_id"].nunique())
print("Date range:", validation_pd["event_timestamp"].min(),
      "to", validation_pd["event_timestamp"].max())

print("\nSensor nulls in training:")
print(train_pd[SENSOR_COLUMNS].isnull().sum())

print("\nSensor nulls in validation:")
print(validation_pd[SENSOR_COLUMNS].isnull().sum())


# COMMAND ----------


scaler = StandardScaler()

# Fit only on February
X_train_scaled = scaler.fit_transform(
    train_pd[SENSOR_COLUMNS].astype(np.float32)
)

# Transform March using the same February scaler
X_val_scaled = scaler.transform(
    validation_pd[SENSOR_COLUMNS].astype(np.float32)
)

X_train_scaled = X_train_scaled.astype(np.float32)
X_val_scaled = X_val_scaled.astype(np.float32)

print("SCALER FITTED")
print("Training shape:", X_train_scaled.shape)
print("Validation shape:", X_val_scaled.shape)
print("Sensor count:", len(SENSOR_COLUMNS))


# COMMAND ----------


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

    # Group by segment
    for segment_id, group in dataframe.groupby("segment_id"):

        group = group.sort_values("event_timestamp")

        # Get original row positions
        positions = group.index.to_numpy()

        # Split again if positions are not contiguous
        # This is an additional safeguard against gaps
        split_points = np.where(np.diff(positions) != 1)[0] + 1

        position_groups = np.split(positions, split_points)

        for position_group in position_groups:

            if len(position_group) < window_size:
                skipped_segments += 1
                continue

            # Extract scaled observations
            segment_data = scaled_data[position_group]

            # Generate windows
            for start in range(
                0,
                len(segment_data) - window_size + 1,
                stride
            ):
                end = start + window_size

                sequences.append(segment_data[start:end])

                # Label and timestamp at sequence end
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


# COMMAND ----------


X_train_lstm, y_train_lstm, train_timestamps, train_skipped = (
    create_lstm_sequences(
        train_pd,
        X_train_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

X_val_lstm, y_val_lstm, val_timestamps, val_skipped = (
    create_lstm_sequences(
        validation_pd,
        X_val_scaled,
        WINDOW_SIZE,
        SEQUENCE_STRIDE
    )
)

print("LSTM SEQUENCE PREPARATION COMPLETED")
print("-----------------------------------")

print("Training shape:", X_train_lstm.shape)
print("Validation shape:", X_val_lstm.shape)

print("Training skipped segments:", train_skipped)
print("Validation skipped segments:", val_skipped)

print("Training labels:", np.unique(y_train_lstm, return_counts=True))
print("Validation labels:", np.unique(y_val_lstm, return_counts=True))

print("Training NaNs:", np.isnan(X_train_lstm).sum())
print("Validation NaNs:", np.isnan(X_val_lstm).sum())


# COMMAND ----------


class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size=7,
        hidden_size=64,
        latent_size=32
    ):
        super().__init__()

        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.to_latent = nn.Linear(
            hidden_size,
            latent_size
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=latent_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def forward(self, x):

        # Encode input sequence
        _, (hidden, _) = self.encoder(x)

        # Convert to latent representation
        latent = self.to_latent(hidden[-1])

        # Repeat latent vector for all time steps
        repeated = latent.unsqueeze(1).repeat(
            1,
            x.size(1),
            1
        )

        # Decode
        decoded, _ = self.decoder(repeated)

        # Reconstruct original sensor dimensions
        reconstructed = self.output_layer(decoded)

        return reconstructed


model = LSTMAutoencoder(
    input_size=7,
    hidden_size=64,
    latent_size=32
).to(device)

print("MODEL CREATED")
print("Parameters:", sum(p.numel() for p in model.parameters()))


# COMMAND ----------


train_tensor = torch.tensor(
    X_train_lstm,
    dtype=torch.float32
)

val_tensor = torch.tensor(
    X_val_lstm,
    dtype=torch.float32
)

train_dataset = TensorDataset(train_tensor)
val_dataset = TensorDataset(val_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Execution device:", device)


# COMMAND ----------


criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

EPOCHS = 15
PATIENCE = 4

best_val_loss = float("inf")
best_model_state = None
patience_counter = 0

train_losses = []
val_losses = []

for epoch in range(EPOCHS):

    # Training
    model.train()
    train_loss_total = 0

    for (batch,) in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = criterion(reconstructed, batch)

        loss.backward()
        optimizer.step()

        train_loss_total += loss.item()

    avg_train_loss = train_loss_total / len(train_loader)

    # Validation
    model.eval()
    val_loss_total = 0

    with torch.no_grad():

        for (batch,) in val_loader:

            batch = batch.to(device)

            reconstructed = model(batch)

            loss = criterion(reconstructed, batch)

            val_loss_total += loss.item()

    avg_val_loss = val_loss_total / len(val_loader)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.6f} | "
        f"Validation Loss: {avg_val_loss:.6f}"
    )

    # Early stopping
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Restore best model
model.load_state_dict(best_model_state)

print("\nTRAINING COMPLETED")
print("Best validation loss:", best_val_loss)


# COMMAND ----------


MODEL_DIR = "/Volumes/intellimaintain/ml/model_artifacts"

os.makedirs(MODEL_DIR, exist_ok=True)

# Save model weights
torch.save(
    model.state_dict(),
    f"{MODEL_DIR}/lstm_autoencoder.pt"
)

# Save February-fitted scaler
joblib.dump(
    scaler,
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

# Save configuration
config = {
    "model_name": "IntelliMaintain_LSTM_Autoencoder",
    "input_size": 7,
    "hidden_size": 64,
    "latent_size": 32,
    "window_size": WINDOW_SIZE,
    "sequence_stride": SEQUENCE_STRIDE,
    "batch_size": BATCH_SIZE,
    "sensor_columns": SENSOR_COLUMNS,
    "training_period": "February 2020",
    "validation_period": "March 2020",
    "best_validation_loss": float(best_val_loss),
    "random_seed": 42
}

with open(
    f"{MODEL_DIR}/lstm_autoencoder_config.json",
    "w"
) as f:
    json.dump(config, f, indent=4)

print("MODEL, SCALER AND CONFIGURATION SAVED")


# COMMAND ----------


# Create a fresh model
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

# Run a reconstruction test
sample = torch.tensor(
    X_val_lstm[:5],
    dtype=torch.float32
).to(device)

with torch.no_grad():
    reconstructed = reloaded_model(sample)

print("MODEL RECOVERY VERIFIED")
print("Input shape:", tuple(sample.shape))
print("Output shape:", tuple(reconstructed.shape))
print("Scaler loaded:", type(reloaded_scaler).__name__)


# COMMAND ----------

# Create a fresh model instance
reloaded_model = LSTMAutoencoder(
    input_size=7,
    hidden_size=64,
    latent_size=32
).to(device)

# Load saved weights
reloaded_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/lstm_autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)

reloaded_model.eval()

# Load saved scaler
reloaded_scaler = joblib.load(
    f"{MODEL_DIR}/lstm_scaler.joblib"
)

# Test inference
sample = torch.tensor(
    X_val_lstm[:5],
    dtype=torch.float32
).to(device)

with torch.no_grad():
    reconstructed = reloaded_model(sample)

print("MODEL RECOVERY SUCCESSFUL")
print("Input shape:", tuple(sample.shape))
print("Output shape:", tuple(reconstructed.shape))
print("Scaler:", type(reloaded_scaler).__name__)

# COMMAND ----------

# MAGIC %md
# MAGIC Calculate March reconstruction errors
# MAGIC Create a notebook cell named 03_March_Reconstruction_Error.
# MAGIC
# MAGIC Use reloaded_model, not the original model.

# COMMAND ----------


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

reloaded_model.eval()

val_tensor = torch.tensor(
    X_val_lstm,
    dtype=torch.float32
)

val_loader = DataLoader(
    TensorDataset(val_tensor),
    batch_size=512,
    shuffle=False
)

reconstruction_errors = []

with torch.no_grad():
    for (batch,) in val_loader:

        batch = batch.to(device)

        reconstructed = reloaded_model(batch)

        # Calculate one reconstruction error per sequence
        batch_errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=(1, 2)
        )

        reconstruction_errors.extend(
            batch_errors.cpu().numpy()
        )

val_errors = np.array(reconstruction_errors)

print("MARCH RECONSTRUCTION ERROR ANALYSIS")
print("-----------------------------------")
print("Number of sequences:", len(val_errors))
print("Mean:", np.mean(val_errors))
print("Standard deviation:", np.std(val_errors))
print("Minimum:", np.min(val_errors))
print("Median:", np.median(val_errors))
print("Maximum:", np.max(val_errors))


# COMMAND ----------


percentiles = [90, 95, 99, 99.5, 99.9]

threshold_results = []

for p in percentiles:

    threshold = np.percentile(val_errors, p)

    flagged = np.sum(val_errors > threshold)

    threshold_results.append({
        "Percentile": p,
        "Threshold": threshold,
        "Flagged_sequences": int(flagged),
        "Flagged_percentage": flagged / len(val_errors) * 100
    })

threshold_df = pd.DataFrame(threshold_results)

display(threshold_df)


# COMMAND ----------


plt.figure(figsize=(12, 5))

plt.hist(val_errors, bins=100)

threshold_99 = np.percentile(val_errors, 99)
threshold_995 = np.percentile(val_errors, 99.5)
threshold_999 = np.percentile(val_errors, 99.9)

plt.axvline(
    threshold_99,
    linestyle="--",
    label=f"99% = {threshold_99:.3f}"
)

plt.axvline(
    threshold_995,
    linestyle="--",
    label=f"99.5% = {threshold_995:.3f}"
)

plt.axvline(
    threshold_999,
    linestyle="--",
    label=f"99.9% = {threshold_999:.3f}"
)

plt.xlabel("Reconstruction Error")
plt.ylabel("Number of Sequences")
plt.title("March 2020 - LSTM Reconstruction Error Distribution")
plt.legend()
plt.grid(alpha=0.3)

plt.show()


# COMMAND ----------


calibration = {
    "model_name": "IntelliMaintain_LSTM_Autoencoder",
    "validation_period": "March 2020",
    "sequence_count": int(len(val_errors)),
    "mean_error": float(np.mean(val_errors)),
    "median_error": float(np.median(val_errors)),
    "thresholds": {
        "99": float(threshold_99),
        "99.5": float(threshold_995),
        "99.9": float(threshold_999)
    }
}

CALIBRATION_PATH = (
    f"{MODEL_DIR}/lstm_threshold_calibration.json"
)

with open(CALIBRATION_PATH, "w") as f:
    json.dump(calibration, f, indent=4)

print("Calibration saved:", CALIBRATION_PATH)
