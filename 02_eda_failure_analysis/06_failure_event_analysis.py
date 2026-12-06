# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Documented Failure-Event Analysis and Labelling (Gold)
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Map the four documented maintenance events onto the sensor timeline and create the labelled Gold table.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC - Documented failure windows: **F1** Apr 18 2020, **F2** May 29–30 2020, **F3** Jun 5–7 2020, **F4** Jul 15 2020
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.gold.sensor_labeled` — verified 2026-11-29: **1,516,948 rows**; label distribution **29,954 documented-failure / 1,486,994 without a documented failure label**; per-event records F1 8,657 / F2 2,360 / F3 17,315 / F4 1,622; columns include `event_timestamp`, `failure_event_id`, `is_documented_failure`.
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark; Stage 01 outputs
# MAGIC
# MAGIC ## 5. Interpretation rule
# MAGIC Records without a documented failure label must NOT be interpreted as confirmed healthy — they are simply outside the four documented event windows.

# COMMAND ----------


from pyspark.sql import functions as F

silver_full = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

print("Full dataset record count:", silver_full.count())
print("Spark session timezone:",
      spark.conf.get("spark.sql.session.timeZone"))

display(
    silver_full.agg(
        F.min("event_timestamp").alias("first_timestamp"),
        F.max("event_timestamp").alias("last_timestamp"),
        F.countDistinct("event_timestamp").alias("distinct_timestamps")
    )
)


# COMMAND ----------


from pyspark.sql import functions as F

# Documented MetroPT-3 failure windows
# Times are interpreted using the dataset's timestamp clock.

failure_events = [
    ("F1", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00")
]

# Assign an event ID where a timestamp falls within a reported window
event_expression = F.lit(None).cast("string")

for event_id, start, end in reversed(failure_events):
    event_expression = (
        F.when(
            F.col("event_timestamp").between(
                F.to_timestamp(F.lit(start)),
                F.to_timestamp(F.lit(end))
            ),
            F.lit(event_id)
        )
        .otherwise(event_expression)
    )

labelled = (
    silver_full
    .withColumn("failure_event_id", event_expression)
    .withColumn(
        "is_documented_failure",
        F.col("failure_event_id").isNotNull().cast("integer")
    )
)

# Persist the labelled dataset
target = "intellimaintain.gold.sensor_labeled"

(labelled.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(target)
)

print("Failure labels created successfully!")
print("Target table:", target)


# COMMAND ----------


labelled = spark.table(
    "intellimaintain.gold.sensor_labeled"
)

print("FAILURE EVENT SUMMARY")

display(
    labelled.groupBy("failure_event_id")
    .agg(
        F.count("*").alias("record_count"),
        F.min("event_timestamp").alias("first_timestamp"),
        F.max("event_timestamp").alias("last_timestamp")
    )
    .orderBy("failure_event_id")
)

print("OVERALL LABEL DISTRIBUTION")

display(
    labelled.groupBy("is_documented_failure")
    .count()
    .orderBy("is_documented_failure")
)


# COMMAND ----------


print("CHRONOLOGICAL DATA SPLIT")

display(
    labelled.withColumn(
        "dataset_period",
        F.when(
            F.col("event_timestamp") < F.to_timestamp(
                F.lit("2020-03-01 00:00:00")
            ),
            "TRAINING_CANDIDATE"
        ).otherwise("TEST_CANDIDATE")
    )
    .groupBy("dataset_period", "is_documented_failure")
    .count()
    .orderBy("dataset_period", "is_documented_failure")
)
