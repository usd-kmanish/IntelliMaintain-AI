# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Correlation Validation
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Validate the correlation findings from step 03 (redundant sensor pairs, stability of correlations).
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - `intellimaintain.silver.sensor_cleaned`
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - Validation statistics (read-only)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Spark, pandas
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 02, step 4 of 6. Runs after `03_correlation_analysis`.

# COMMAND ----------


from pyspark.sql import functions as F

silver = spark.table(
    "intellimaintain.silver.sensor_cleaned"
)

# Validate selected continuous sensor relationships
pairs = [
    ("TP3", "Reservoirs"),
    ("TP2", "H1"),
    ("TP2", "Motor_current"),
    ("H1", "Motor_current")
]

print("FULL DATASET PEARSON CORRELATIONS")

for a, b in pairs:
    value = silver.stat.corr(a, b)
    print(f"{a} vs {b}: {value:.6f}")

# Investigate how closely TP3 and Reservoirs match
print("\nTP3 vs Reservoirs difference")

display(
    silver.select(
        F.abs(
            F.col("TP3") - F.col("Reservoirs")
        ).alias("absolute_difference")
    ).agg(
        F.avg("absolute_difference").alias("mean_difference"),
        F.max("absolute_difference").alias("maximum_difference"),
        F.sum(
            F.when(
                F.col("absolute_difference") < 0.001,
                1
            ).otherwise(0)
        ).alias("records_with_difference_below_001")
    )
)


# COMMAND ----------


binary_pairs = [
    ("COMP", "MPG"),
    ("COMP", "DV_eletric"),
    ("DV_eletric", "MPG")
]

print("FULL DATASET BINARY CORRELATIONS")

for a, b in binary_pairs:
    value = silver.stat.corr(a, b)

    mismatch_count = (
        silver.filter(F.col(a) != F.col(b))
        .count()
    )

    print(
        f"{a} vs {b}: "
        f"correlation={value:.6f}, "
        f"mismatches={mismatch_count}"
    )
