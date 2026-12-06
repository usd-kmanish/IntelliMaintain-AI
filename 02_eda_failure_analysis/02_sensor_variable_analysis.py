# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Sensor-Level Analysis
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Per-sensor behavioural analysis (operating regimes, value ranges, digital vs analogue behaviour).
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Sensor-level statistics (read-only)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark, pandas, matplotlib
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 02, step 2 of 6.

# COMMAND ----------


from pyspark.sql import functions as F

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

sensor_columns = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# Calculate distinct-value counts for every sensor
results = []

for c in sensor_columns:
    result = (
        silver.agg(
            F.countDistinct(c).alias("distinct_values"),
            F.min(c).alias("minimum"),
            F.max(c).alias("maximum")
        ).first()
    )

    results.append(
        (c, result["distinct_values"],
         result["minimum"], result["maximum"])
    )

classification_df = spark.createDataFrame(
    results,
    ["sensor", "distinct_values", "minimum", "maximum"]
)

display(classification_df.orderBy("distinct_values"))


# COMMAND ----------


candidate_columns = [
    "MPG",
    "LPS",
    "Oil_level",
    "Caudal_impulses"
]

for c in candidate_columns:
    print(f"Value distribution: {c}")

    display(
        silver.groupBy(c)
        .count()
        .orderBy(c)
    )
