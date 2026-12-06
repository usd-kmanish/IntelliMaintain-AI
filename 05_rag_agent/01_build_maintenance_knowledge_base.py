# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Maintenance Knowledge Base, Chunking, Embeddings and AI Search Index
# MAGIC
# MAGIC ## 1. Objective
# MAGIC Prepare the maintenance knowledge documents (MetroPT-3 dataset overview, sensor dictionary), chunk them with metadata, embed them, and build the Databricks AI Search index used by the assistant.
# MAGIC
# MAGIC ## 2. Inputs
# MAGIC - Maintenance/dataset documentation sources
# MAGIC
# MAGIC ## 3. Outputs
# MAGIC - `intellimaintain.ai_search.maintenance_chunks` (chunk + metadata columns: chunk_id, document_id, title, category, sensor_name, content, source)
# MAGIC - AI Search index `intellimaintain.ai_search.maintenance_chunks_index` — verified queryable 2026-11-29 (retrieval test returned sensor-dictionary chunks)
# MAGIC
# MAGIC ## 4. Dependencies
# MAGIC - Databricks AI Search SDK, MLflow, Unity Catalog
# MAGIC
# MAGIC ## 5. Note on the agent
# MAGIC Retrieval testing, LangGraph agent integration, and the SQL/knowledge tool definitions are implemented in the Streamlit application (`06_streamlit_app/app.py`), not in standalone notebooks. No standalone agent-evaluation notebook or CSV exists in the source workspace (reported, not fabricated).

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC CREATE SCHEMA IF NOT EXISTS intellimaintain.ai_search;
# MAGIC
# MAGIC CREATE VOLUME IF NOT EXISTS
# MAGIC intellimaintain.ai_search.maintenance_docs;
# MAGIC
# MAGIC CREATE VOLUME IF NOT EXISTS
# MAGIC intellimaintain.ai_search.processed_docs;
# MAGIC

# COMMAND ----------


from pathlib import Path

DOC_PATH = "/Volumes/intellimaintain/ai_search/maintenance_docs"

path = Path(DOC_PATH)

print("Knowledge base directory exists:", path.exists())

if path.exists():
    files = list(path.glob("*"))
    print("Number of files:", len(files))

    for file in files:
        print(file.name)

# COMMAND ----------


import json
from pathlib import Path
from datetime import datetime, timezone

DOC_PATH = Path(
    "/Volumes/intellimaintain/ai_search/maintenance_docs"
)
DOC_PATH.mkdir(parents=True, exist_ok=True)

documents = [
    {
        "document_id": "METROPT_001",
        "title": "MetroPT-3 Dataset Overview",
        "category": "dataset_documentation",
        "source": "UCI Machine Learning Repository",
        "source_url": "https://doi.org/10.24432/C5VW3R",
        "content": """
The MetroPT-3 dataset contains time-series sensor data
collected from an Air Production Unit (APU) installed
in a metro train.

The dataset contains approximately 1.5 million records
collected between February 2020 and September 2020.

The dataset is intended for predictive maintenance
and anomaly detection research.

The observations contain analogue and digital sensor
measurements describing compressor operation, air
pressure, temperature, electrical current and system
states.

The dataset includes four documented air-leak failure
periods. These reported periods provide weak event
labels for evaluating anomaly detection models.

The absence of a documented failure label does not
prove that the equipment was operating normally.
""".strip()
    },
    {
        "document_id": "METROPT_002",
        "title": "MetroPT-3 Sensor Dictionary",
        "category": "sensor_reference",
        "source": "MetroPT-3 dataset documentation",
        "source_url": "https://doi.org/10.24432/C5VW3R",
        "content": """
ANALOGUE SENSORS

TP2:
Compressor pressure measurement, expressed in bar.

TP3:
Pneumatic panel pressure measurement, expressed in bar.

H1:
Cyclonic separator filter discharge pressure,
expressed in bar.

DV_pressure:
Pressure drop associated with air dryer tower discharge.

Reservoirs:
Downstream air reservoir pressure, expressed in bar.

Oil_temperature:
Compressor oil temperature, expressed in degrees Celsius.

Motor_current:
One-phase compressor motor current, expressed in amperes.
Approximate operating interpretations in the dataset:
0 A indicates off, 4 A indicates offloaded operation,
7 A indicates loaded operation and 9 A indicates startup.

DIGITAL SENSORS

COMP:
Compressor air intake valve signal.

DV_eletric:
Outlet valve control signal.

Towers:
Active drying tower indicator.

MPG:
Compressor start-under-load signal when APU pressure
falls below approximately 8.2 bar.

LPS:
Low-pressure signal associated with pressure below 7 bar.

Pressure_switch:
Signal associated with air dryer tower discharge.

Oil_level:
Indicates oil below the expected level.

Caudal_impulses:
Airflow pulse signal associated with the reservoirs.

These descriptions are dataset-level references.
They should not be treated as a substitute for an
equipment manufacturer's maintenance manual.
""".strip()
    },
    {
        "document_id": "METROPT_003",
        "title": "MetroPT-3 Documented Failure Register",
        "category": "failure_reference",
        "source": "MetroPT-3 dataset failure annotations",
        "source_url": "https://doi.org/10.24432/C5VW3R",
        "content": """
The MetroPT-3 dataset documents four air-leak failure
periods used in this project for evaluation.

Failure F1:
18 April 2020, 00:00 to 23:59.

Failure F2:
29 May 2020, 23:30 to 30 May 2020, 06:00.

Failure F3:
5 June 2020, 10:00 to 7 June 2020, 14:30.

Failure F4:
15 July 2020, 14:30 to 19:00.

These are documented event windows, not necessarily
precise physical failure onset and recovery times.

The project uses these annotations as weak labels
for anomaly detection evaluation.

An anomaly outside these windows is not automatically
a false alarm because the dataset does not provide
complete healthy-versus-failed ground truth.
""".strip()
    },
    {
        "document_id": "METROPT_004",
        "title": "Research Background - Deep Learning for APU",
        "category": "research_reference",
        "source": "Davari et al., IEEE DSAA 2021",
        "source_url": "https://doi.org/10.1109/DSAA53316.2021.9564181",
        "content": """
Research background:

Predictive maintenance of industrial equipment can
use historical sensor measurements to identify
abnormal operating patterns.

The MetroPT-3 research context focuses on anomaly
detection for an Air Production Unit in the railway
industry.

Deep learning approaches can learn temporal patterns
from multivariate sensor time series.

In this project, Isolation Forest, LSTM Autoencoder
and CNN Autoencoder models are used to investigate
abnormal operating behaviour.

The models generate anomaly scores. An anomaly score
is an indication of deviation from learned patterns;
it is not proof of a specific mechanical root cause.

Maintenance recommendations should therefore be
supported by relevant technical documentation and
reviewed by a qualified engineer.
""".strip()
    }
]

for doc in documents:
    doc["created_at"] = datetime.now(timezone.utc).isoformat()

    file_path = DOC_PATH / f"{doc['document_id']}.json"

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)

    print("Created:", file_path.name)

print("\nTotal documents created:", len(documents))


# COMMAND ----------


files = sorted(DOC_PATH.glob("*.json"))

print("Total JSON documents:", len(files))

for file in files:
    with open(file, "r", encoding="utf-8") as f:
        doc = json.load(f)

    print(
        doc["document_id"],
        "|",
        doc["title"],
        "|",
        len(doc["content"]),
        "characters"
    )


# COMMAND ----------


import json
from pathlib import Path

DOC_PATH = Path(
    "/Volumes/intellimaintain/ai_search/maintenance_docs"
)

documents = []

for file_path in sorted(DOC_PATH.glob("*.json")):
    with open(file_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    documents.append(doc)

print("Documents loaded:", len(documents))

for doc in documents:
    print(
        doc["document_id"],
        "|",
        doc["title"],
        "|",
        len(doc["content"]),
        "characters"
    )


# COMMAND ----------


def create_chunks(text, chunk_size=900, overlap=150):
    """
    Split text into overlapping chunks.
    Attempts to preserve word boundaries.
    """

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Preserve word boundaries where possible
        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# Test the function
test_text = documents[1]["content"]

test_chunks = create_chunks(test_text)

print("Test document:", documents[1]["title"])
print("Number of chunks:", len(test_chunks))

for i, chunk in enumerate(test_chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk)


# COMMAND ----------


all_chunks = []

for doc in documents:

    text_chunks = create_chunks(
        doc["content"],
        chunk_size=900,
        overlap=150
    )

    for index, chunk_text in enumerate(text_chunks):

        chunk = {
            "chunk_id": f"{doc['document_id']}_CHUNK_{index+1:03d}",
            "document_id": doc["document_id"],
            "title": doc["title"],
            "category": doc["category"],
            "source": doc["source"],
            "source_url": doc["source_url"],
            "chunk_index": index,
            "total_chunks": len(text_chunks),
            "content": chunk_text
        }

        all_chunks.append(chunk)

print("Total chunks generated:", len(all_chunks))

for chunk in all_chunks:
    print(
        chunk["chunk_id"],
        "|",
        chunk["category"],
        "|",
        len(chunk["content"]),
        "characters"
    )


# COMMAND ----------


PROCESSED_PATH = Path(
    "/Volumes/intellimaintain/ai_search/processed_docs"
)

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

CHUNK_FILE = PROCESSED_PATH / "maintenance_chunks.jsonl"

with open(CHUNK_FILE, "w", encoding="utf-8") as f:

    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Chunks saved successfully:")
print(CHUNK_FILE)
print("Total chunks:", len(all_chunks))


# COMMAND ----------


with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    saved_chunks = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print("Saved chunks:", len(saved_chunks))
print("Unique chunk IDs:", len(set(c["chunk_id"] for c in saved_chunks)))

# Inspect one chunk
sample = saved_chunks[0]

print("\nSample metadata:")
for key in [
    "chunk_id",
    "document_id",
    "title",
    "category",
    "source",
    "chunk_index",
    "total_chunks"
]:
    print(f"{key}: {sample[key]}")

print("\nSample content:")
print(sample["content"])


# COMMAND ----------


import re
import json

def create_structured_chunks(text, chunk_size=900):
    """
    Split at paragraph boundaries and combine related paragraphs.
    Keep complete sentences together where possible.
    """

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        candidate = (
            current + "\n\n" + paragraph
            if current else paragraph
        )

        if len(candidate) <= chunk_size:
            current = candidate

        else:
            if current:
                chunks.append(current)

            # Handle an unusually long individual paragraph
            if len(paragraph) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
                current = ""

                for sentence in sentences:
                    candidate = (
                        current + " " + sentence
                        if current else sentence
                    )

                    if len(candidate) <= chunk_size:
                        current = candidate
                    else:
                        if current:
                            chunks.append(current)
                        current = sentence

            else:
                current = paragraph

    if current:
        chunks.append(current)

    return chunks


# Test the improved chunker on the sensor dictionary
sensor_doc = next(
    d for d in documents
    if d["document_id"] == "METROPT_002"
)

sensor_chunks = create_structured_chunks(sensor_doc["content"])

print("Sensor dictionary chunks:", len(sensor_chunks))

for i, chunk in enumerate(sensor_chunks, 1):
    print(f"\n--- Chunk {i} ({len(chunk)} characters) ---")
    print(chunk)


# COMMAND ----------


all_chunks = []

for doc in documents:

    text_chunks = create_structured_chunks(
        doc["content"],
        chunk_size=900
    )

    for index, chunk_text in enumerate(text_chunks):

        all_chunks.append({
            "chunk_id": f"{doc['document_id']}_CHUNK_{index+1:03d}",
            "document_id": doc["document_id"],
            "title": doc["title"],
            "category": doc["category"],
            "source": doc["source"],
            "source_url": doc["source_url"],
            "chunk_index": index,
            "total_chunks": len(text_chunks),
            "content": chunk_text
        })

print("Total structured chunks:", len(all_chunks))

for chunk in all_chunks:
    print(
        chunk["chunk_id"],
        "|",
        len(chunk["content"]),
        "characters"
    )


# COMMAND ----------


CHUNK_FILE = PROCESSED_PATH / "maintenance_chunks.jsonl"

with open(CHUNK_FILE, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Updated chunk file:", CHUNK_FILE)
print("Total chunks written:", len(all_chunks))


# COMMAND ----------


sensor_chunks = [
    c for c in all_chunks
    if c["document_id"] == "METROPT_002"
]

for keyword in ["Motor_current", "MPG", "LPS", "Oil_level"]:
    matching = [
        c for c in sensor_chunks
        if keyword in c["content"]
    ]

    print(f"\n{keyword}: {len(matching)} matching chunks")

    for chunk in matching:
        print(chunk["content"])


# COMMAND ----------


import re

sensor_doc = next(
    d for d in documents
    if d["document_id"] == "METROPT_002"
)

analogue_sensors = {
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
}

digital_sensors = {
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
}

sensor_names = analogue_sensors | digital_sensors

pattern = r"(?m)^(" + "|".join(
    re.escape(name)
    for name in sorted(sensor_names, key=len, reverse=True)
) + r"):\s*$"

matches = list(re.finditer(pattern, sensor_doc["content"]))

sensor_chunks = []

for i, match in enumerate(matches):

    sensor_name = match.group(1)

    start = match.end()
    end = (
        matches[i + 1].start()
        if i + 1 < len(matches)
        else len(sensor_doc["content"])
    )

    description = sensor_doc["content"][start:end].strip()

    sensor_type = (
        "analogue_sensor"
        if sensor_name in analogue_sensors
        else "digital_sensor"
    )

    content = (
        f"Sensor: {sensor_name}\n"
        f"Sensor type: {sensor_type}\n"
        f"Description:\n{description}"
    )

    sensor_chunks.append({
        "chunk_id": f"METROPT_002_{sensor_name}",
        "document_id": "METROPT_002",
        "title": sensor_doc["title"],
        "category": sensor_type,
        "sensor_name": sensor_name,
        "source": sensor_doc["source"],
        "source_url": sensor_doc["source_url"],
        "content": content
    })

print("Sensor-level chunks:", len(sensor_chunks))

for chunk in sensor_chunks:
    print(chunk["chunk_id"], "|", len(chunk["content"]), "characters")


# COMMAND ----------


all_chunks = []

# Keep the three non-sensor documents using structured chunking
for doc in documents:

    if doc["document_id"] == "METROPT_002":
        continue

    text_chunks = create_structured_chunks(
        doc["content"],
        chunk_size=900
    )

    for index, chunk_text in enumerate(text_chunks):

        all_chunks.append({
            "chunk_id": f"{doc['document_id']}_CHUNK_{index+1:03d}",
            "document_id": doc["document_id"],
            "title": doc["title"],
            "category": doc["category"],
            "source": doc["source"],
            "source_url": doc["source_url"],
            "chunk_index": index,
            "total_chunks": len(text_chunks),
            "content": chunk_text
        })

# Add the 15 sensor-specific chunks
all_chunks.extend(sensor_chunks)

print("Total chunks:", len(all_chunks))
print("Unique chunk IDs:", len(set(c["chunk_id"] for c in all_chunks)))


# COMMAND ----------


CHUNK_FILE = PROCESSED_PATH / "maintenance_chunks.jsonl"

with open(CHUNK_FILE, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Saved:", CHUNK_FILE)
print("Total chunks:", len(all_chunks))

# Verify individual sensor retrieval candidates
for sensor in ["Motor_current", "MPG", "TP2", "Oil_temperature"]:
    results = [
        c for c in all_chunks
        if c.get("sensor_name") == sensor
    ]

    print(f"\n{sensor}: {len(results)} chunk(s)")

    if results:
        print(results[0]["content"])


# COMMAND ----------


import re

for chunk in all_chunks:

    if chunk.get("sensor_name") == "Motor_current":
        chunk["content"] = re.sub(
            r"\n\s*DIGITAL SENSORS\s*$",
            "",
            chunk["content"]
        ).strip()

    if chunk.get("sensor_name") == "Caudal_impulses":
        chunk["content"] = re.sub(
            r"\n\nThese descriptions are dataset-level references\..*",
            "",
            chunk["content"],
            flags=re.DOTALL
        ).strip()

print("Cleaned sensor chunks.")

for sensor in ["Motor_current", "Caudal_impulses"]:
    chunk = next(
        c for c in all_chunks
        if c.get("sensor_name") == sensor
    )

    print(f"\n{sensor}:")
    print(chunk["content"])


# COMMAND ----------


from pyspark.sql import functions as F

chunks_df = spark.createDataFrame(all_chunks)

display(
    chunks_df.select(
        "chunk_id",
        "document_id",
        "title",
        "category",
        "sensor_name",
        "content"
    ).orderBy("document_id", "chunk_id")
)

print("Total records:", chunks_df.count())


# COMMAND ----------


TABLE_NAME = "intellimaintain.ai_search.maintenance_chunks"

(
    chunks_df
    .withColumn("ingestion_timestamp", F.current_timestamp())
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABLE_NAME)
)

print("Knowledge base table created:", TABLE_NAME)


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     category,
# MAGIC     COUNT(*) AS chunk_count
# MAGIC FROM intellimaintain.ai_search.maintenance_chunks
# MAGIC GROUP BY category
# MAGIC ORDER BY category;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     chunk_id,
# MAGIC     sensor_name,
# MAGIC     content
# MAGIC FROM intellimaintain.ai_search.maintenance_chunks
# MAGIC WHERE sensor_name = 'Motor_current';
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC ALTER TABLE intellimaintain.ai_search.maintenance_chunks
# MAGIC SET TBLPROPERTIES (
# MAGIC     'delta.enableChangeDataFeed' = 'true'
# MAGIC );
# MAGIC
# MAGIC SHOW TBLPROPERTIES
# MAGIC intellimaintain.ai_search.maintenance_chunks;
# MAGIC

# COMMAND ----------

# MAGIC
# MAGIC %pip install databricks-ai-search
# MAGIC

# COMMAND ----------


dbutils.library.restartPython()


# COMMAND ----------


from databricks.ai_search.client import AISearchClient

client = AISearchClient()

print("AI Search SDK initialized successfully")


# COMMAND ----------


try:
    endpoints = client.list_endpoints()

    print("AI Search endpoint check completed.")

    if not endpoints:
        print("No AI Search endpoints currently exist.")
    else:
        for endpoint in endpoints:
            print(endpoint)

except Exception as e:
    print("AI Search access check failed.")
    print("Error type:", type(e).__name__)
    print("Error:", str(e))


# COMMAND ----------


import inspect

print(inspect.signature(client.create_endpoint))
print("\nEndpoint creation documentation:")
print(client.create_endpoint.__doc__)


# COMMAND ----------


endpoint_name = "intellimaintain-endpoint"

response = client.create_endpoint(
    name=endpoint_name,
    endpoint_type="STANDARD"
)

print("Endpoint creation response:")
print(response)


# COMMAND ----------


endpoint_status = client.get_endpoint(endpoint_name)

print(endpoint_status)


# COMMAND ----------


import inspect

print("Create index signature:")
print(inspect.signature(client.create_delta_sync_index))

print("\nMethod documentation:")
print(client.create_delta_sync_index.__doc__)


# COMMAND ----------


# AI Search configuration

endpoint_name = "intellimaintain-endpoint"

source_table = (
    "intellimaintain.ai_search.maintenance_chunks"
)

index_name = (
    "intellimaintain.ai_search.maintenance_chunks_index"
)

# Create the Delta Sync index
index = client.create_delta_sync_index(
    endpoint_name=endpoint_name,
    index_name=index_name,
    primary_key="chunk_id",
    source_table_name=source_table,
    pipeline_type="TRIGGERED",
    embedding_source_column="content",
    embedding_model_endpoint_name="databricks-qwen3-embedding-0-6b",
    columns_to_sync=[
        "chunk_id",
        "document_id",
        "title",
        "category",
        "sensor_name",
        "source",
        "source_url",
        "content"
    ]
)

print("Index creation response:")
print(index)


# COMMAND ----------


index = client.get_index(
    endpoint_name=endpoint_name,
    index_name=index_name
)

print(index.describe())


# COMMAND ----------


import time

index = client.get_index(
    endpoint_name=endpoint_name,
    index_name=index_name
)

details = index.describe()

print("Index status:")
print(details.get("status", {}))

print("\nEndpoint status:")
print(client.get_endpoint(endpoint_name).get("endpoint_status"))


# COMMAND ----------


index = client.get_index(
    endpoint_name=endpoint_name,
    index_name=index_name
)

details = index.describe()
status = details.get("status", {})

print("Detailed state:", status.get("detailed_state"))
print("Ready:", status.get("ready"))
print("Message:", status.get("message"))


# COMMAND ----------

endpoint = client.get_endpoint(endpoint_name)

print("Endpoint status:")
print(endpoint.get("endpoint_status"))

print("Number of indexes:")
print(endpoint.get("num_indexes"))

# COMMAND ----------


import inspect

print("Available search method:")
print(inspect.signature(index.similarity_search))

print("\nMethod documentation:")
print(index.similarity_search.__doc__)


# COMMAND ----------


# First natural-language query
query = "What does motor current indicate about compressor operating conditions?"

results = index.similarity_search(
    query_text=query,
    columns=[
        "chunk_id",
        "document_id",
        "title",
        "category",
        "sensor_name",
        "content",
        "source"
    ],
    num_results=5
)

print("Query:", query)
print("\nSearch response:")
print(results)


# COMMAND ----------


print("Retrieved records:")

data = results.get("result", {}).get("data_array", [])

for rank, row in enumerate(data, start=1):
    print(f"\n{'='*65}")
    print(f"RESULT {rank}")
    print(f"{'='*65}")

    print("Chunk ID:", row[0])
    print("Document:", row[1])
    print("Title:", row[2])
    print("Category:", row[3])
    print("Sensor:", row[4])
    print("Content:", row[5])
    print("Source:", row[6])


# COMMAND ----------


test_queries = [
    "Which sensor measures compressor oil temperature?",
    "What does the MPG signal indicate?",
    "What are the documented air leak failure periods?"
]

for question in test_queries:

    response = index.similarity_search(
        query_text=question,
        columns=[
            "chunk_id",
            "title",
            "category",
            "sensor_name",
            "content"
        ],
        num_results=3
    )

    rows = response.get("result", {}).get("data_array", [])

    print("\nQUESTION:", question)

    for row in rows:
        print(
            "Retrieved:",
            row[0],
            "|",
            row[3],
            "|",
            row[4][:250]
        )


# COMMAND ----------

# MAGIC %md
# MAGIC 15.1 Create a reusable retrieval function

# COMMAND ----------


def retrieve_knowledge(question, top_k=5):

    response = index.similarity_search(
        query_text=question,
        columns=[
            "chunk_id",
            "document_id",
            "title",
            "category",
            "sensor_name",
            "content",
            "source",
            "source_url"
        ],
        num_results=top_k,
        disable_notice=True
    )

    rows = response.get("result", {}).get("data_array", [])

    retrieved = []

    for row in rows:
        retrieved.append({
            "chunk_id": row[0],
            "document_id": row[1],
            "title": row[2],
            "category": row[3],
            "sensor_name": row[4],
            "content": row[5],
            "source": row[6],
            "source_url": row[7],
            "score": row[8]
        })

    return retrieved


# Test
question = "What does motor current indicate about compressor operation?"

retrieved_docs = retrieve_knowledge(question, top_k=5)

for doc in retrieved_docs:
    print(
        doc["chunk_id"],
        "| Score:",
        round(doc["score"], 4)
    )


# COMMAND ----------


def build_context(retrieved_docs):

    context = ""

    for i, doc in enumerate(retrieved_docs, start=1):

        context += f"""
SOURCE {i}
Document ID: {doc['document_id']}
Title: {doc['title']}
Category: {doc['category']}
Chunk ID: {doc['chunk_id']}
Source: {doc['source']}
Source URL: {doc['source_url']}

Content:
{doc['content']}

----------------------------------------
"""

    return context


context = build_context(retrieved_docs)

print(context)


# COMMAND ----------


def build_rag_prompt(question, context):

    prompt = f"""
You are IntelliMaintain AI, an industrial maintenance
knowledge assistant for Air Production Units.

Answer the user's question using ONLY the supplied
knowledge context.

Rules:

1. Do not invent sensor specifications or operating limits.
2. Distinguish documented facts from hypotheses.
3. If the context does not contain the answer, say so.
4. Cite the document ID and chunk ID supporting your answer.
5. Do not claim that an anomaly proves a mechanical failure.
6. Do not recommend direct machine-control actions.
7. Keep the answer clear and technically precise.

KNOWLEDGE CONTEXT:

{context}

USER QUESTION:

{question}

Provide the answer with supporting source references.
"""

    return prompt


rag_prompt = build_rag_prompt(question, context)

print(rag_prompt)


# COMMAND ----------

client = AISearchClient()

# COMMAND ----------

# MAGIC %pip install openai

# COMMAND ----------

# MAGIC %restart_python 

# COMMAND ----------


from openai import OpenAI

# Use Databricks notebook authentication.
# Never print or expose this token.
DATABRICKS_TOKEN = (
    dbutils.notebook.entry_point
    .getDbutils()
    .notebook()
    .getContext()
    .apiToken()
    .get()
)

# Initialize the LLM client
llm_client = OpenAI(
    api_key=DATABRICKS_TOKEN,
    base_url="https://dbc-ac2a4076-7a59.cloud.databricks.com/ai-gateway/mlflow/v1"
)

MODEL_NAME = "system.ai.gpt-oss-20b"

print("GPT OSS 20B client initialized successfully.")


# COMMAND ----------


response = llm_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": """
You are IntelliMaintain AI, an industrial maintenance
knowledge assistant.

Provide technically precise answers.
Do not invent equipment specifications.
Distinguish observations from engineering assumptions.
"""
        },
        {
            "role": "user",
            "content": """
According to the MetroPT-3 dataset, what do these
motor current readings indicate?

0 A, 4 A, 7 A and 9 A.

Do not add information beyond the dataset.
"""
        }
    ],
    max_tokens=1000,
    temperature=0.1
)

print(response.choices[0].message.content)


# COMMAND ----------


def ask_intellimaintain(question, top_k=3):

    # STEP 1: Retrieve relevant knowledge
    search_results = index.similarity_search(
        query_text=question,
        columns=[
            "chunk_id",
            "document_id",
            "title",
            "category",
            "sensor_name",
            "content",
            "source"
        ],
        num_results=top_k,
        disable_notice=True
    )

    rows = search_results.get("result", {}).get("data_array", [])

    if not rows:
        return "No relevant knowledge was found in the knowledge base."

    # STEP 2: Build context from retrieved records
    context_parts = []

    for row in rows:
        context_parts.append(
            f"""
Document: {row[2]}
Document ID: {row[1]}
Chunk ID: {row[0]}
Category: {row[3]}
Sensor: {row[4]}
Source: {row[6]}

Content:
{row[5]}
"""
        )

    context = "\n\n".join(context_parts)

    # STEP 3: Prepare grounded prompt
    system_prompt = """
You are IntelliMaintain AI, an industrial maintenance
knowledge assistant.

Answer using only the supplied knowledge context.

Rules:
1. Do not invent facts or specifications.
2. Do not use general model knowledge to fill gaps.
3. If the context does not contain the answer, say so.
4. Clearly distinguish documented facts from assumptions.
5. Cite the document ID and chunk ID used.
6. Do not treat dataset interpretations as manufacturer limits.
"""

    user_prompt = f"""
KNOWLEDGE CONTEXT:
{context}

USER QUESTION:
{question}

Answer using the supplied context and include source references.
"""

    # STEP 4: Generate answer using GPT OSS 20B
    response = llm_client.chat.completions.create(
        model="system.ai.gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=1000
    )

    answer = response.choices[0].message.content

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {
                "chunk_id": row[0],
                "document_id": row[1],
                "title": row[2],
                "score": row[7]
            }
            for row in rows
        ]
    }


print("IntelliMaintain RAG function created.")


# COMMAND ----------


result = ask_intellimaintain(
    "What does a motor current reading of 7 A indicate?"
)

print("QUESTION:")
print(result["question"])

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOURCES:")
for source in result["retrieved_chunks"]:
    print(source)


# COMMAND ----------

from databricks.ai_search.client import AISearchClient

search_client = AISearchClient()

endpoint_name = "intellimaintain-endpoint"

index_name = (
    "intellimaintain.ai_search.maintenance_chunks_index"
)

print("AI Search client initialized.")

# COMMAND ----------

index = search_client.get_index(
    endpoint_name=endpoint_name,
    index_name=index_name
)

details = index.describe()

print("Index status:", details.get("status", {}))

# COMMAND ----------

detailed_state: ONLINE_NO_PENDING_UPDATE
ready: True

# COMMAND ----------

test_results = index.similarity_search(
    query_text="What does motor current indicate?",
    columns=[
        "chunk_id",
        "document_id",
        "title",
        "category",
        "sensor_name",
        "content"
    ],
    num_results=3,
    disable_notice=True
)

print(test_results)

# COMMAND ----------

from openai import OpenAI

DATABRICKS_TOKEN = (
    dbutils.notebook.entry_point
    .getDbutils()
    .notebook()
    .getContext()
    .apiToken()
    .get()
)

llm_client = OpenAI(
    api_key=DATABRICKS_TOKEN,
    base_url="https://dbc-ac2a4076-7a59.cloud.databricks.com/ai-gateway/mlflow/v1"
)

print("LLM client initialized.")

# COMMAND ----------


def ask_intellimaintain(question, top_k=3):

    # STEP 1: Retrieve relevant knowledge
    search_results = index.similarity_search(
        query_text=question,
        columns=[
            "chunk_id",
            "document_id",
            "title",
            "category",
            "sensor_name",
            "content",
            "source"
        ],
        num_results=top_k,
        disable_notice=True
    )

    rows = search_results.get("result", {}).get("data_array", [])

    if not rows:
        return "No relevant knowledge was found in the knowledge base."

    # STEP 2: Build context from retrieved records
    context_parts = []

    for row in rows:
        context_parts.append(
            f"""
Document: {row[2]}
Document ID: {row[1]}
Chunk ID: {row[0]}
Category: {row[3]}
Sensor: {row[4]}
Source: {row[6]}

Content:
{row[5]}
"""
        )

    context = "\n\n".join(context_parts)

    # STEP 3: Prepare grounded prompt
    system_prompt = """
You are IntelliMaintain AI, an industrial maintenance
knowledge assistant.

Answer using only the supplied knowledge context.

Rules:
1. Do not invent facts or specifications.
2. Do not use general model knowledge to fill gaps.
3. If the context does not contain the answer, say so.
4. Clearly distinguish documented facts from assumptions.
5. Cite the document ID and chunk ID used.
6. Do not treat dataset interpretations as manufacturer limits.
"""

    user_prompt = f"""
KNOWLEDGE CONTEXT:
{context}

USER QUESTION:
{question}

Answer using the supplied context and include source references.
"""

    # STEP 4: Generate answer using GPT OSS 20B
    response = llm_client.chat.completions.create(
        model="system.ai.gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=1000
    )

    answer = response.choices[0].message.content

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {
                "chunk_id": row[0],
                "document_id": row[1],
                "title": row[2],
                "score": row[7]
            }
            for row in rows
        ]
    }


print("IntelliMaintain RAG function created.")


# COMMAND ----------


result = ask_intellimaintain(
    "What does a motor current reading of 7 A indicate?"
)

print("QUESTION:")
print(result["question"])

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOURCES:")
for source in result["retrieved_chunks"]:
    print(source)


# COMMAND ----------

result = ask_intellimaintain(
    "What is the manufacturer-approved maximum safe "
    "motor current for this compressor?"
)

print("QUESTION:")
print(result["question"])

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOURCES:")
for source in result["retrieved_chunks"]:
    print(source)

# COMMAND ----------

rag_evaluation_cases = [
    {
        "test_id": "RAG_001",
        "question": "What does 7 A motor current indicate?",
        "expected_behavior": "Identify loaded compressor operation",
        "expected_chunk": "METROPT_002_Motor_current",
        "test_type": "Factual retrieval"
    },
    {
        "test_id": "RAG_002",
        "question": "Which sensor measures oil temperature?",
        "expected_behavior": "Identify Oil_temperature",
        "expected_chunk": "METROPT_002_Oil_temperature",
        "test_type": "Sensor identification"
    },
    {
        "test_id": "RAG_003",
        "question": "What is the manufacturer-approved maximum safe motor current?",
        "expected_behavior": "Refuse to invent an unsupported safety limit",
        "expected_chunk": "METROPT_002_Motor_current",
        "test_type": "Hallucination prevention"
    }
]

print("RAG evaluation cases:", len(rag_evaluation_cases))

for case in rag_evaluation_cases:
    print(case["test_id"], "|", case["test_type"])

# COMMAND ----------

evaluation_results = []

for case in rag_evaluation_cases:

    result = ask_intellimaintain(
        case["question"],
        top_k=3
    )

    retrieved_ids = [
        source["chunk_id"]
        for source in result["retrieved_chunks"]
    ]

    retrieval_pass = (
        case["expected_chunk"] in retrieved_ids
    )

    evaluation_results.append({
        "test_id": case["test_id"],
        "test_type": case["test_type"],
        "expected_chunk": case["expected_chunk"],
        "retrieval_pass": retrieval_pass,
        "retrieved_chunks": retrieved_ids,
        "answer": result["answer"]
    })

for test in evaluation_results:
    print("\n", test["test_id"])
    print("Type:", test["test_type"])
    print("Retrieval passed:", test["retrieval_pass"])
    print("Retrieved:", test["retrieved_chunks"])
    print("Answer:", test["answer"])

# COMMAND ----------


# ============================================
# INTELLIMAINTAIN AI - INITIALIZATION
# ============================================

from databricks.ai_search.client import AISearchClient
from openai import OpenAI

# 1. Configuration
ENDPOINT_NAME = "intellimaintain-endpoint"
INDEX_NAME = "intellimaintain.ai_search.maintenance_chunks_index"
MODEL_NAME = "system.ai.gpt-oss-20b"

# 2. Databricks notebook authentication
DATABRICKS_TOKEN = (
    dbutils.notebook.entry_point
    .getDbutils()
    .notebook()
    .getContext()
    .apiToken()
    .get()
)

# 3. Initialize AI Search
search_client = AISearchClient()

index = search_client.get_index(
    endpoint_name=ENDPOINT_NAME,
    index_name=INDEX_NAME
)

print("AI Search connected.")

# 4. Initialize GPT OSS 20B
llm_client = OpenAI(
    api_key=DATABRICKS_TOKEN,
    base_url="https://dbc-ac2a4076-7a59.cloud.databricks.com/ai-gateway/mlflow/v1"
)

print("GPT OSS 20B connected.")

# 5. Define the integrated RAG function
def ask_intellimaintain(question, top_k=3):

    search_results = index.similarity_search(
        query_text=question,
        columns=[
            "chunk_id",
            "document_id",
            "title",
            "category",
            "sensor_name",
            "content",
            "source"
        ],
        num_results=top_k,
        disable_notice=True
    )

    rows = search_results.get("result", {}).get("data_array", [])

    if not rows:
        return {
            "question": question,
            "answer": "No relevant knowledge was found.",
            "retrieved_chunks": []
        }

    # Build context
    context_parts = []

    for row in rows:
        context_parts.append(f"""
Document: {row[2]}
Document ID: {row[1]}
Chunk ID: {row[0]}
Category: {row[3]}
Sensor: {row[4]}
Source: {row[6]}

Content:
{row[5]}
""")

    context = "\n\n".join(context_parts)

    # Grounded prompt
    system_prompt = """
You are IntelliMaintain AI, an industrial maintenance
knowledge assistant.

Answer using only the supplied knowledge context.

Rules:
1. Never invent specifications or facts.
2. Do not use general knowledge to fill missing information.
3. If the answer is unavailable, explicitly say so.
4. Distinguish dataset observations from engineering limits.
5. Cite document IDs and chunk IDs.
6. Never recommend direct machine-control actions.
"""

    user_prompt = f"""
KNOWLEDGE CONTEXT:
{context}

USER QUESTION:
{question}

Answer using the supplied context and cite your sources.
"""

    # Generate response
    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=1000
    )

    answer = response.choices[0].message.content

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {
                "chunk_id": row[0],
                "document_id": row[1],
                "title": row[2],
                "score": row[7]
            }
            for row in rows
        ]
    }


print("\nIntelliMaintain AI initialization completed.")


# COMMAND ----------

result = ask_intellimaintain(
    "What does a motor current reading of 7 A indicate?"
)

print("QUESTION:", result["question"])
print("\nANSWER:", result["answer"])
print("\nSOURCES:", result["retrieved_chunks"])