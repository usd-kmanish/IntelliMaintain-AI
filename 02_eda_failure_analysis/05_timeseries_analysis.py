# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Time-Series Analysis
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Temporal behaviour of the sensor signals (trends, periodicity, drift) over the Feb–Sep 2020 operating period.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Time-series plots/statistics (read-only)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark, pandas, matplotlib
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 02, step 5 of 6.

# COMMAND ----------


from pyspark.sql import functions as F
import matplotlib.pyplot as plt

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

# Get earliest timestamp
start_time = silver.agg(
    F.min("event_timestamp")
).first()[0]

print("Analysis starts:", start_time)

# Continuous 24-hour window
end_time = F.expr(
    "event_timestamp + INTERVAL 1 DAY"
)

time_sample = (
    silver
    .filter(
        (F.col("event_timestamp") >= F.lit(start_time)) &
        (F.col("event_timestamp") < F.lit(start_time) + F.expr("INTERVAL 1 DAY"))
    )
    .orderBy("event_timestamp")
    .select(
        "event_timestamp",
        "TP2",
        "TP3",
        "H1",
        "Oil_temperature",
        "Motor_current",
        "COMP",
        "MPG",
        "DV_eletric"
    )
    .toPandas()
)

print("Records in 24-hour window:", len(time_sample))


# COMMAND ----------


plt.figure(figsize=(16, 6))

plt.plot(
    time_sample["event_timestamp"],
    time_sample["TP2"],
    label="TP2",
    alpha=0.8
)

plt.plot(
    time_sample["event_timestamp"],
    time_sample["TP3"],
    label="TP3",
    alpha=0.8
)

plt.plot(
    time_sample["event_timestamp"],
    time_sample["H1"],
    label="H1",
    alpha=0.8
)

plt.title("Compressor Pressure Sensor Behaviour – 24 Hours")
plt.xlabel("Timestamp")
plt.ylabel("Sensor reading")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# COMMAND ----------


fig, axes = plt.subplots(
    2, 1,
    figsize=(16, 9),
    sharex=True
)

axes[0].plot(
    time_sample["event_timestamp"],
    time_sample["Oil_temperature"]
)

axes[0].set_title("Oil Temperature Over Time")
axes[0].set_ylabel("Temperature")

axes[1].plot(
    time_sample["event_timestamp"],
    time_sample["Motor_current"]
)

axes[1].set_title("Motor Current Over Time")
axes[1].set_ylabel("Motor current")
axes[1].set_xlabel("Timestamp")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# COMMAND ----------


plt.figure(figsize=(16, 4))

plt.step(
    time_sample["event_timestamp"],
    time_sample["COMP"],
    label="COMP",
    where="post"
)

plt.step(
    time_sample["event_timestamp"],
    time_sample["MPG"],
    label="MPG",
    where="post"
)

plt.step(
    time_sample["event_timestamp"],
    time_sample["DV_eletric"],
    label="DV_eletric",
    where="post"
)

plt.title("Equipment State Transitions")
plt.xlabel("Timestamp")
plt.ylabel("State (0/1)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# COMMAND ----------


import pandas as pd
import numpy as np

# Sort chronologically
ts = time_sample.sort_values(
    "event_timestamp"
).copy()

# Calculate interval between consecutive observations
ts["interval_seconds"] = (
    ts["event_timestamp"].diff().dt.total_seconds()
)

print("TIME GAP ANALYSIS")
print("=================")

print("Total records:", len(ts))
print("Minimum interval:", ts["interval_seconds"].min())
print("Median interval:", ts["interval_seconds"].median())
print("Maximum interval:", ts["interval_seconds"].max())

print("\nInterval distribution:")
display(
    ts["interval_seconds"]
    .value_counts()
    .sort_index()
    .head(20)
)

print("\nGaps exceeding 30 seconds:")
gaps = ts[
    ts["interval_seconds"] > 30
][[
    "event_timestamp",
    "interval_seconds"
]]

display(gaps.head(30))

print("\nTotal gaps above 30 seconds:", len(gaps))


# COMMAND ----------


signal_cols = [
    "COMP",
    "MPG",
    "DV_eletric"
]

print("SIGNAL DISTRIBUTIONS")

for col in signal_cols:
    print(f"\n{col}")
    display(
        ts[col].value_counts(dropna=False).sort_index()
    )

print("\nSIGNAL TRANSITION COUNTS")

for col in signal_cols:
    transitions = (
        ts[col].ne(ts[col].shift()).sum() - 1
    )
    print(col, "transitions:", transitions)


# COMMAND ----------


# STEP 1: Identify continuous time-series segments

ts = ts.sort_values("event_timestamp").copy()

ts["new_segment"] = (
    ts["interval_seconds"] > 30
).fillna(False).astype(int)

ts["segment_id"] = ts["new_segment"].cumsum()

segment_summary = (
    ts.groupby("segment_id")
    .agg(
        start_time=("event_timestamp", "min"),
        end_time=("event_timestamp", "max"),
        records=("event_timestamp", "count"),
        max_interval=("interval_seconds", "max")
    )
    .reset_index()
)

segment_summary["duration_minutes"] = (
    segment_summary["end_time"] -
    segment_summary["start_time"]
).dt.total_seconds() / 60

print("CONTINUOUS SEGMENTS")
display(segment_summary)

print("Number of segments:", len(segment_summary))


# COMMAND ----------


# STEP 2: Plot oil temperature without connecting across long gaps

import matplotlib.pyplot as plt
import numpy as np

plot_df = ts.copy()

plot_df.loc[
    plot_df["interval_seconds"] > 30,
    "Oil_temperature"
] = np.nan

plt.figure(figsize=(16, 5))

plt.plot(
    plot_df["event_timestamp"],
    plot_df["Oil_temperature"],
    linewidth=0.8
)

plt.title("Oil Temperature - Gaps Preserved")
plt.xlabel("Timestamp")
plt.ylabel("Oil Temperature")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()
