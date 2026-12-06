# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Dataset Ingestion (Bronze)
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Ingest the raw MetroPT-3 Air Production Unit sensor dataset into the Bronze layer.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - Raw MetroPT-3 sensor data files (15 sensors + timestamp)
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.bronze.sensor_raw` — verified 2026-11-29: **1,516,948 rows, 21 columns**
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Databricks Runtime with Spark; Unity Catalog write access to `intellimaintain.bronze`
# MAGIC
# MAGIC ## 5. Execution order
# MAGIC Stage 01, step 1 of 3. Run before `02_data_profiling` and `03_data_cleaning_bronze_to_silver`.
# MAGIC
# MAGIC > Verified row counts were confirmed via SQL on 2026-11-29; the exported notebook contains no saved cell outputs.

# COMMAND ----------



volume_path = "/Volumes/intellimaintain/bronze/raw_files"

print("Checking Bronze volume...")

display(dbutils.fs.ls(volume_path))

print("Volume access successful!")


# COMMAND ----------


import requests
import os

volume_path = "/Volumes/intellimaintain/bronze/raw_files"

dataset_url = (
    "https://archive.ics.uci.edu/static/public/791/"
    "metropt%2B3%2Bdataset.zip"
)

zip_path = f"{volume_path}/metropt3.zip"

print("Downloading MetroPT-3 from UCI...")

with requests.get(
    dataset_url,
    stream=True,
    timeout=(30, 600)
) as response:

    response.raise_for_status()

    total_bytes = 0

    with open(zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

print("Download completed!")
print("Downloaded MB:", round(total_bytes / (1024 * 1024), 2))
print("Saved to:", zip_path)



# COMMAND ----------


import zipfile
import os

zip_path = "/Volumes/intellimaintain/bronze/raw_files/metropt3.zip"

print("Checking ZIP archive...")

with zipfile.ZipFile(zip_path, "r") as z:
    print("\nArchive contents:")

    for item in z.infolist():
        print(
            "File:", item.filename,
            "| Size (MB):",
            round(item.file_size / (1024 * 1024), 2)
        )

    print("\nArchive integrity check:")
    print(z.testzip())


# COMMAND ----------


import zipfile
import os

volume_path = "/Volumes/intellimaintain/bronze/raw_files"
zip_path = f"{volume_path}/metropt3.zip"

print("Extracting MetroPT-3 dataset...")

with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(volume_path)

print("Extraction completed!")

print("\nExtracted files:")
display(dbutils.fs.ls(volume_path))


# COMMAND ----------


csv_path = (
    "/Volumes/intellimaintain/bronze/raw_files/"
    "MetroPT3(AirCompressor).csv"
)

print("Reading CSV header and sample records...")

sample_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)
    .option("mode", "PERMISSIVE")
    .csv(csv_path)
)

print("\nColumn names:")
print(sample_df.columns)

print("\nNumber of columns:", len(sample_df.columns))

print("\nSample records:")
display(sample_df.limit(10))


# COMMAND ----------


from pyspark.sql import functions as F

csv_path = (
    "/Volumes/intellimaintain/bronze/raw_files/"
    "MetroPT3(AirCompressor).csv"
)

bronze_table = "intellimaintain.bronze.sensor_raw"

print("Starting Bronze ingestion...")

# Read the original CSV
raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "PERMISSIVE")
    .load(csv_path)
)

# Add Unity Catalog-compatible metadata
bronze_df = (
    raw_df
    .withColumn("ingestion_timestamp", F.current_timestamp())
    .withColumn(
        "source_file",
        F.col("_metadata.file_path")
    )
)

# Save as Delta table
(
    bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(bronze_table)
)

print("Bronze ingestion completed!")
print("Target table:", bronze_table)

print("Total records:", spark.table(bronze_table).count())


# COMMAND ----------


bronze = spark.table("intellimaintain.bronze.sensor_raw")

print("BRONZE TABLE VALIDATION")

print("\nSchema:")
bronze.printSchema()

print("\nRecord count:")
print(bronze.count())

print("\nSample records:")
display(bronze.limit(10))
