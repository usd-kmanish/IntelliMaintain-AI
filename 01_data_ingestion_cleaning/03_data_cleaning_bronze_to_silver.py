# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Data Quality Validation, Cleaning and Bronze-to-Silver Processing
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Apply data quality validation, cleaning and standardization to the Bronze data and materialize the Silver layer.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.bronze.sensor_raw`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.silver.sensor_cleaned` — verified 2026-11-29: **1,516,948 rows, 22 columns** (15 sensor readings + ingestion/provenance/timestamp-quality columns)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark; `intellimaintain.bronze.sensor_raw` from step 01
# MAGIC
# MAGIC ## 5. Execution order and validation
# MAGIC Stage 01, step 3 of 3. Row-count validation: bronze rows must equal silver rows (1,516,948 = 1,516,948, verified 2026-11-29 via SQL).

# COMMAND ----------


from pyspark.sql import functions as F
from functools import reduce

# Read Bronze
bronze_df = spark.table(
    "intellimaintain.bronze.sensor_raw"
)

# Sensor columns
sensor_columns = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# Parse timestamp
silver_df = (
    bronze_df
    .withColumn(
        "source_record_id",
        F.col("_c0").cast("long")
    )
    .withColumn(
        "event_timestamp",
        F.to_timestamp(
            "timestamp", "yyyy-MM-dd HH:mm:ss"
        )
    )
)

# Convert all sensor values to DOUBLE
for c in sensor_columns:
    silver_df = silver_df.withColumn(
        c,
        F.expr(f"try_cast(`{c}` AS DOUBLE)")
    )

# Count sensor conversion failures
conversion_errors = []

for c in sensor_columns:
    conversion_errors.append(
        F.when(
            F.col(c).isNull() &
            F.col("_c0").isNotNull(),
            1
        ).otherwise(0)
    )

silver_df = silver_df.withColumn(
    "sensor_conversion_error_count",
    reduce(lambda a, b: a + b, conversion_errors)
)

# Add timestamp quality indicator
silver_df = silver_df.withColumn(
    "timestamp_valid",
    F.col("event_timestamp").isNotNull()
)

# Preserve original timestamp string for traceability
silver_df = silver_df.withColumn(
    "source_timestamp",
    F.col("timestamp")
)

# Remove original raw column names now represented
# by typed Silver columns
silver_df = silver_df.drop("_c0", "timestamp")

# Save Silver Delta table
silver_table = "intellimaintain.silver.sensor_cleaned"

(
    silver_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(silver_table)
)

print("Silver table created successfully!")
print("Table:", silver_table)
print("Records:", silver_df.count())


# COMMAND ----------


silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

print("SILVER VALIDATION")

print("Record count:", silver.count())
print("Column count:", len(silver.columns))

print("\nSchema:")
silver.printSchema()

print("\nTimestamp quality:")
display(
    silver.groupBy("timestamp_valid").count()
)

print("\nSensor conversion errors:")
display(
    silver.groupBy(
        "sensor_conversion_error_count"
    ).count()
)

print("\nSample records:")
display(silver.limit(10))


# COMMAND ----------


digital_columns = [
    "COMP",
    "DV_eletric",
    "Towers",
    "Pressure_switch"
]

for c in digital_columns:
    print(f"Values for {c}")

    display(
        silver.groupBy(c)
        .count()
        .orderBy(c)
    )


# COMMAND ----------


from pyspark.sql import functions as F

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

display(
    silver.agg(
        F.count("*").alias("total_records"),

        F.sum(
            F.when(~F.col("timestamp_valid"), 1)
             .otherwise(0)
        ).alias("invalid_timestamps"),

        F.sum(
            F.when(
                F.col("sensor_conversion_error_count") > 0,
                1
            ).otherwise(0)
        ).alias("records_with_conversion_errors"),

        F.sum(
            F.when(F.col("source_record_id").isNull(), 1)
             .otherwise(0)
        ).alias("missing_source_ids")
    )
)
