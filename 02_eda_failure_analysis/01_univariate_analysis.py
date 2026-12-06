# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Univariate Analysis
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Univariate distributions and statistics for each cleaned sensor variable.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Distribution statistics/plots (read-only)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark, pandas, matplotlib
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 02, step 1 of 6. Requires Stage 01 outputs.

# COMMAND ----------


from pyspark.sql import functions as F

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

# Continuous sensor measurements
continuous_sensors = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "MPG",
    "LPS",
    "Oil_level",
    "Caudal_impulses"
]

# Calculate descriptive statistics
sensor_stats = silver.select(
    *[
        F.col(c).cast("double").alias(c)
        for c in continuous_sensors
    ]
).describe()

display(sensor_stats)


# COMMAND ----------


import matplotlib.pyplot as plt
import math

# Take a reproducible sample
sample_df = (
    silver.select(*continuous_sensors)
    .sample(
        withReplacement=False,
        fraction=0.05,
        seed=42
    )
    .toPandas()
)

print("Sample records:", len(sample_df))

# Plot histograms
n = len(continuous_sensors)
cols = 3
rows = math.ceil(n / cols)

fig, axes = plt.subplots(
    rows, cols,
    figsize=(16, rows * 4)
)

axes = axes.flatten()

for i, sensor in enumerate(continuous_sensors):
    sample_df[sensor].dropna().hist(
        bins=50,
        ax=axes[i]
    )

    axes[i].set_title(f"Distribution: {sensor}")
    axes[i].set_xlabel("Sensor value")
    axes[i].set_ylabel("Frequency")

# Hide unused chart panels
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.show()


# COMMAND ----------


percentile_results = []

for sensor in continuous_sensors:
    values = silver.approxQuantile(
        sensor,
        [0.01, 0.25, 0.50, 0.75, 0.95, 0.99],
        0.01
    )

    percentile_results.append(
        (
            sensor,
            *values
        )
    )

percentile_df = spark.createDataFrame(
    percentile_results,
    [
        "sensor",
        "p01",
        "p25",
        "median",
        "p75",
        "p95",
        "p99"
    ]
)

display(percentile_df)
