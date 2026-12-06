# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Correlation Analysis
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Cross-sensor correlation structure of the cleaned Air Production Unit signals.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Correlation matrices/statistics (read-only)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark, pandas, numpy
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 02, step 3 of 6.

# COMMAND ----------


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

continuous_sensors = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current"
]

# Reproducible sample for visualization
correlation_sample = (
    silver.select(*continuous_sensors)
    .sample(
        withReplacement=False,
        fraction=0.05,
        seed=42
    )
    .toPandas()
)

print("Sample size:", len(correlation_sample))

# Pearson correlation
correlation_matrix = correlation_sample.corr(
    method="pearson"
)

display(correlation_matrix)


# COMMAND ----------


fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(continuous_sensors)))
ax.set_yticks(range(len(continuous_sensors)))

ax.set_xticklabels(
    continuous_sensors,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(continuous_sensors)

# Display correlation values
for i in range(len(continuous_sensors)):
    for j in range(len(continuous_sensors)):
        ax.text(
            j, i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=9
        )

plt.colorbar(image, label="Pearson correlation")
plt.title("MetroPT-3 Sensor Correlation Heatmap")
plt.tight_layout()
plt.show()


# COMMAND ----------


binary_sensors = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses"
]

binary_sample = (
    silver.select(*binary_sensors)
    .sample(False, 0.05, seed=42)
    .toPandas()
)

binary_correlation = binary_sample.corr(
    method="pearson"
)

fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(
    binary_correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(binary_sensors)))
ax.set_yticks(range(len(binary_sensors)))

ax.set_xticklabels(binary_sensors, rotation=45, ha="right")
ax.set_yticklabels(binary_sensors)

for i in range(len(binary_sensors)):
    for j in range(len(binary_sensors)):
        ax.text(
            j, i,
            f"{binary_correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.colorbar(image, label="Binary Pearson correlation")
plt.title("Equipment-State Signal Correlation")
plt.tight_layout()
plt.show()
