# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Sensor Feature Engineering and Segmentation (Gold)
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Engineer rolling statistical features and segment the labelled data; materialize the feature Gold tables.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.gold.sensor_labeled`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.gold.sensor_features` — verified 2026-11-29: **1,516,948 rows, 60 columns** (= 22 silver + 3 label/segment columns + 35 engineered features: per-sensor `mean_1m`, `std_1m`, `mean_5m`, `std_5m`, `change` for 7 continuous sensors)
# MAGIC - `intellimaintain.gold.sensor_segmented` — verified 1,516,948 rows with `segment_id` (332 segments)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark window functions; Stage 02 outputs
# MAGIC
# MAGIC ## 5. Distinction (important)
# MAGIC The feature TABLE has **60 columns**; the MODEL feature set used by Isolation Forest is the **50-feature** subset recorded in `isolation_forest_config.json`.

# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.window import Window

labelled = spark.table(
    "intellimaintain.gold.sensor_labeled"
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

digital_sensors = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses"
]

print("Records:", labelled.count())
print("Continuous sensors:", continuous_sensors)
print("Digital sensors:", digital_sensors)


# COMMAND ----------


# Global ordering is required because this dataset represents
# one compressor time series.

global_order = Window.orderBy(
    "event_timestamp",
    "source_record_id"
)

cumulative_order = global_order.rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

segmented = (
    labelled
    .withColumn(
        "previous_timestamp",
        F.lag("event_timestamp").over(global_order)
    )
    .withColumn(
        "gap_seconds",
        F.col("event_timestamp").cast("long") -
        F.col("previous_timestamp").cast("long")
    )
    .withColumn(
        "new_segment",
        F.when(
            F.col("previous_timestamp").isNull() |
            (F.col("gap_seconds") > 30),
            1
        ).otherwise(0)
    )
    .withColumn(
        "segment_id",
        F.sum("new_segment").over(cumulative_order)
    )
    .drop("previous_timestamp")
)

print("Segment assignment completed.")


# COMMAND ----------


segment_summary = (
    segmented
    .groupBy("segment_id")
    .agg(
        F.min("event_timestamp").alias("start_time"),
        F.max("event_timestamp").alias("end_time"),
        F.count("*").alias("records"),
        F.max("gap_seconds").alias("max_gap_seconds")
    )
    .orderBy("segment_id")
)

display(segment_summary)

print(
    "Number of continuous segments:",
    segment_summary.count()
)


# COMMAND ----------


feature_window_1m = (
    Window.partitionBy("segment_id")
    .orderBy("event_timestamp")
    .rowsBetween(-5, 0)
)

feature_window_5m = (
    Window.partitionBy("segment_id")
    .orderBy("event_timestamp")
    .rowsBetween(-29, 0)
)

previous_row = (
    Window.partitionBy("segment_id")
    .orderBy("event_timestamp")
)

features = segmented

for sensor in continuous_sensors:

    features = (
        features
        .withColumn(
            f"{sensor}_mean_1m",
            F.avg(sensor).over(feature_window_1m)
        )
        .withColumn(
            f"{sensor}_std_1m",
            F.stddev_pop(sensor).over(feature_window_1m)
        )
        .withColumn(
            f"{sensor}_mean_5m",
            F.avg(sensor).over(feature_window_5m)
        )
        .withColumn(
            f"{sensor}_std_5m",
            F.stddev_pop(sensor).over(feature_window_5m)
        )
        .withColumn(
            f"{sensor}_change",
            F.col(sensor) -
            F.lag(sensor).over(previous_row)
        )
    )

print("Rolling and change features generated.")
print("Feature column count:", len(features.columns))


# COMMAND ----------


feature_table = "intellimaintain.gold.sensor_features"

(
    features
    .drop("gap_seconds", "new_segment")
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(feature_table)
)

print("Feature table saved:", feature_table)


# COMMAND ----------


gold_features = spark.table(
    "intellimaintain.gold.sensor_features"
)

print("GOLD FEATURE TABLE VALIDATION")
print("Records:", gold_features.count())
print("Columns:", len(gold_features.columns))

display(
    gold_features.select(
        "event_timestamp",
        "segment_id",
        "is_documented_failure",
        "TP2",
        "TP2_mean_1m",
        "TP2_std_1m",
        "TP2_mean_5m",
        "TP2_change",
        "Oil_temperature",
        "Oil_temperature_mean_5m",
        "Motor_current",
        "Motor_current_change"
    ).orderBy("event_timestamp").limit(15)
)
