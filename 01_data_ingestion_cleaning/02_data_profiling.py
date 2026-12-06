# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Schema Inspection and Data Profiling
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Inspect the Bronze schema and profile the raw sensor data (types, ranges, nulls, distributions) to drive quality rules.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.bronze.sensor_raw`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Profiling report (read-only; no table writes)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark; `intellimaintain.bronze.sensor_raw` from step 01
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 01, step 2 of 3. Runs after `01_dataset_ingestion`, before `03_data_cleaning_bronze_to_silver`.

# COMMAND ----------


from pyspark.sql import functions as F

df = spark.table("intellimaintain.bronze.sensor_raw")

profile_df = df.withColumn(
    "parsed_timestamp",
    F.to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss")
)

display(
    profile_df.agg(
        F.count("*").alias("total_records"),
        F.countDistinct("timestamp").alias("distinct_timestamps"),
        F.min("parsed_timestamp").alias("first_timestamp"),
        F.max("parsed_timestamp").alias("last_timestamp"),
        F.sum(
            F.when(F.col("parsed_timestamp").isNull(), 1)
             .otherwise(0)
        ).alias("invalid_timestamps")
    )
)


# COMMAND ----------


original_columns = [
    c for c in df.columns
    if c not in ["ingestion_timestamp", "source_file"]
]

missing_summary = []

for c in original_columns:
    missing_count = df.filter(
        F.col(c).isNull() | (F.trim(F.col(c)) == "")
    ).count()

    missing_summary.append((c, missing_count))

missing_df = spark.createDataFrame(
    missing_summary,
    ["column_name", "missing_count"]
)

display(
    missing_df.orderBy(F.desc("missing_count"))
)


# COMMAND ----------


# Duplicate source counter
duplicate_c0 = (
    df.groupBy("_c0")
      .count()
      .filter(F.col("count") > 1)
)

# Duplicate timestamps
duplicate_timestamps = (
    df.groupBy("timestamp")
      .count()
      .filter(F.col("count") > 1)
)

print("Duplicate _c0 groups:", duplicate_c0.count())
print("Duplicate timestamp groups:", duplicate_timestamps.count())

print("Sample duplicate counters:")
display(duplicate_c0.limit(10))


# COMMAND ----------


sensor_columns = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

numeric_df = df

for c in sensor_columns:
    numeric_df = numeric_df.withColumn(
        c,
        F.expr(f"try_cast(`{c}` AS DOUBLE)")
    )

display(
    numeric_df.select(*sensor_columns).describe()
)


# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.window import Window

df = spark.table("intellimaintain.bronze.sensor_raw")

time_df = (
    df.select(
        F.col("_c0").cast("long").alias("source_index"),
        F.to_timestamp(
            "timestamp", "yyyy-MM-dd HH:mm:ss"
        ).alias("event_timestamp")
    )
)

w = Window.orderBy("event_timestamp")

interval_df = (
    time_df
    .withColumn(
        "previous_timestamp",
        F.lag("event_timestamp").over(w)
    )
    .withColumn(
        "interval_seconds",
        F.unix_timestamp("event_timestamp") -
        F.unix_timestamp("previous_timestamp")
    )
    .filter(F.col("interval_seconds").isNotNull())
)

print("Sampling interval distribution")

display(
    interval_df.groupBy("interval_seconds")
    .count()
    .orderBy("interval_seconds")
)

print("Sampling interval statistics")

display(
    interval_df.agg(
        F.min("interval_seconds").alias("minimum_seconds"),
        F.max("interval_seconds").alias("maximum_seconds"),
        F.avg("interval_seconds").alias("average_seconds"),
        F.expr(
            "percentile_approx(interval_seconds, 0.5)"
        ).alias("median_seconds"),
        F.sum(
            F.when(F.col("interval_seconds") > 10, 1)
             .otherwise(0)
        ).alias("gaps_over_10_seconds")
    )
)


# COMMAND ----------


sensor_columns = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

conversion_results = []

for c in sensor_columns:
    invalid_count = df.filter(
        F.col(c).isNotNull() &
        (F.trim(F.col(c)) != "") &
        F.expr(f"try_cast(`{c}` AS DOUBLE)").isNull()
    ).count()

    conversion_results.append((c, invalid_count))

conversion_df = spark.createDataFrame(
    conversion_results,
    ["sensor", "non_numeric_values"]
)

display(conversion_df)


# COMMAND ----------


digital_columns = [
    "COMP",
    "DV_eletric",
    "Towers",
    "Pressure_switch"
]

for c in digital_columns:
    print(f"Distinct values for {c}")

    display(
        df.groupBy(c)
          .count()
          .orderBy(c)
    )
