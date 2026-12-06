import os
import datetime
import threading
import streamlit as st
import requests
import pandas as pd

from databricks.sdk import WorkspaceClient
from databricks.ai_search.client import AISearchClient
from databricks_langchain import ChatDatabricks

from databricks import sql
from langchain_core.tools import tool
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage
)
from langgraph.prebuilt import create_react_agent
from langgraph.errors import GraphRecursionError


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="IntelliMaintain AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ IntelliMaintain AI")
st.subheader("Industrial Predictive Maintenance Copilot")

st.caption(
    "AI-powered predictive maintenance, "
    "maintenance knowledge retrieval and failure investigation."
)


# =========================================================
# 2. INITIALIZE DATABRICKS SERVICES
# =========================================================

_services = None
_services_lock = threading.Lock()


def get_services():
    """
    Thread-safe, UI-free service initialization. Safe to call from
    LangGraph tool worker threads: requires no Streamlit context.
    """

    global _services

    with _services_lock:
        if _services is None:

            required_variables = [
                "DATABRICKS_HOST",
                "DATABRICKS_CLIENT_ID",
                "DATABRICKS_CLIENT_SECRET",
                "VECTOR_SEARCH_INDEX",
                "LLM_ENDPOINT",
                "SQL_WAREHOUSE_ID"
            ]

            missing = [
                name for name in required_variables
                if not os.getenv(name)
            ]

            if missing:
                raise RuntimeError(
                    f"Missing application environment variables: {missing}"
                )

            workspace = WorkspaceClient()

            host = workspace.config.host.rstrip("/")
            hostname = host.replace("https://", "").replace("http://", "")

            # AI Search
            search_client = AISearchClient(
                workspace_url=host,
                service_principal_client_id=os.environ["DATABRICKS_CLIENT_ID"],
                service_principal_client_secret=os.environ["DATABRICKS_CLIENT_SECRET"]
            )

            index = search_client.get_index(
                index_name=os.environ["VECTOR_SEARCH_INDEX"]
            )

            # SQL Warehouse
            warehouse_id = os.environ["SQL_WAREHOUSE_ID"]

            http_path = f"/sql/1.0/warehouses/{warehouse_id}"

            # GPT OSS 20B (Unity Gateway model service)
            llm = ChatDatabricks(
                model=os.environ["LLM_ENDPOINT"],
                use_ai_gateway=True,
                temperature=0.1,
                max_tokens=1500
            )

            _services = (workspace, index, hostname, http_path, llm)

    return _services


def get_sql_connection():
    """
    Open a new SQL warehouse connection for LangGraph tool threads.
    Thread-safe: each call gets its own connection; no Streamlit UI
    functions are used; callers must close it using try/finally.
    """

    workspace, _, hostname, http_path, _ = get_services()

    return sql.connect(
        server_hostname=hostname,
        http_path=http_path,
        credentials_provider=lambda: workspace.config.authenticate,
    )


def run_sql_diagnostics() -> str:
    """
    Temporary SQL connectivity diagnostics. Reports the precise
    failing stage without logging credentials or secrets.
    """

    stages = []
    connection = None

    try:
        stages.append("1. Opening SQL warehouse connection: STARTED")
        connection = get_sql_connection()
        stages.append("1. Opening SQL warehouse connection: OK")

        cursor = connection.cursor()

        stages.append("2. SELECT 1: STARTED")
        cursor.execute("SELECT 1")
        stages.append(f"2. SELECT 1: OK -> {cursor.fetchall()}")

        stages.append("3. Gold table aggregation: STARTED")
        cursor.execute("""
            SELECT is_documented_failure, COUNT(*) AS record_count
            FROM intellimaintain.gold.sensor_labeled
            GROUP BY is_documented_failure
            ORDER BY is_documented_failure
        """)
        rows = cursor.fetchall()
        stages.append(
            "3. Gold table aggregation: OK -> "
            + "; ".join(f"{row[0]}: {row[1]:,}" for row in rows)
        )

        cursor.close()

    except Exception as e:
        stages.append(
            f"FAILED at the last STARTED stage -> "
            f"{type(e).__name__}: {e}"
        )

    finally:
        if connection:
            connection.close()
            stages.append("4. Connection closed: OK")

    try:
        stages.append("5. LLM ping via ChatDatabricks: STARTED")
        _, _, _, _, llm = get_services()
        response = llm.invoke("Reply with the single word: OK")
        stages.append(f"5. LLM ping via ChatDatabricks: OK -> {response.content!r}")
    except Exception as e:
        stages.append(
            f"5. LLM ping via ChatDatabricks: FAILED -> "
            f"{type(e).__name__}: {e}"
        )

    return "\n".join(stages)


# =========================================================
# 2B. DASHBOARD DATA HELPERS (EQUIPMENT HEALTH)
# =========================================================

SENSOR_COLUMNS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
    "Oil_temperature", "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

MODEL_PREDICTION_TABLES = {
    "LSTM": "intellimaintain.gold.lstm_test_predictions",
    "CNN": "intellimaintain.gold.cnn_test_predictions"
}


def run_query(query, parameters=None):
    """
    Execute a read-only SQL query on a fresh warehouse connection
    and return the rows as a pandas DataFrame. The connection is
    always closed (try/finally), so callers never leak connections.
    """

    connection = get_sql_connection()

    try:

        cursor = connection.cursor()

        if parameters:
            cursor.execute(query, parameters=parameters)
        else:
            cursor.execute(query)

        columns = [
            description[0] for description in cursor.description
        ]

        rows = cursor.fetchall()

        return pd.DataFrame(rows, columns=columns)

    finally:
        connection.close()


@st.cache_data(ttl=3600, show_spinner="Loading executive KPIs...")
def fetch_kpis():

    return run_query("""
        SELECT
            COUNT(*) AS total_records,
            SUM(CASE WHEN is_documented_failure = 1 THEN 1 ELSE 0 END)
                AS documented_failures,
            SUM(CASE WHEN is_documented_failure = 0 THEN 1 ELSE 0 END)
                AS unlabelled_records,
            MIN(event_timestamp) AS period_start,
            MAX(event_timestamp) AS period_end
        FROM intellimaintain.gold.sensor_labeled
    """)


@st.cache_data(ttl=3600, show_spinner="Loading failure events...")
def fetch_failure_events():

    return run_query("""
        SELECT
            failure_event_id,
            COUNT(*) AS record_count,
            MIN(event_timestamp) AS start_time,
            MAX(event_timestamp) AS end_time
        FROM intellimaintain.gold.sensor_labeled
        WHERE is_documented_failure = 1
          AND failure_event_id IS NOT NULL
        GROUP BY failure_event_id
        ORDER BY failure_event_id
    """)


@st.cache_data(ttl=3600, show_spinner="Loading sensor trend...")
def fetch_sensor_trend(sensor, start_ts, end_ts):

    return run_query(f"""
        SELECT
            date_trunc('hour', event_timestamp) AS hour,
            AVG({sensor}) AS mean_value,
            MIN({sensor}) AS min_value,
            MAX({sensor}) AS max_value,
            COUNT(*) AS records
        FROM intellimaintain.gold.sensor_labeled
        WHERE event_timestamp >= :start_ts
          AND event_timestamp < :end_ts
          AND {sensor} IS NOT NULL
        GROUP BY 1
        ORDER BY 1
    """, {"start_ts": start_ts, "end_ts": end_ts})


@st.cache_data(ttl=3600, show_spinner="Loading segment summary...")
def fetch_segment_summary():

    return run_query("""
        SELECT
            segment_id,
            COUNT(*) AS records,
            SUM(is_documented_failure) AS failure_records,
            MIN(event_timestamp) AS start_time,
            MAX(event_timestamp) AS end_time
        FROM intellimaintain.gold.sensor_segmented
        GROUP BY segment_id
        ORDER BY failure_records DESC, records DESC
        LIMIT 15
    """)


@st.cache_data(ttl=3600, show_spinner="Loading model monthly summary...")
def fetch_model_monthly(model):

    table = MODEL_PREDICTION_TABLES[model]

    return run_query(f"""
        SELECT
            month,
            MIN(event_timestamp) AS first_timestamp,
            COUNT(*) AS records,
            SUM(is_anomaly) AS anomalies,
            SUM(is_documented_failure) AS positives
        FROM {table}
        GROUP BY month
        ORDER BY first_timestamp
    """)


@st.cache_data(ttl=3600, show_spinner="Loading model metrics...")
def fetch_model_metrics(model):

    table = MODEL_PREDICTION_TABLES[model]

    return run_query(f"""
        SELECT
            COUNT(*) AS records,
            SUM(CASE WHEN is_anomaly = 1
                      AND is_documented_failure = 1 THEN 1 ELSE 0 END)
                AS true_positives,
            SUM(CASE WHEN is_anomaly = 1
                      AND is_documented_failure = 0 THEN 1 ELSE 0 END)
                AS false_positives,
            SUM(CASE WHEN is_anomaly = 0
                      AND is_documented_failure = 1 THEN 1 ELSE 0 END)
                AS false_negatives,
            SUM(is_anomaly) AS anomalies,
            SUM(is_documented_failure) AS positives
        FROM {table}
    """)


# =========================================================
# 3. TOOL 1 - MAINTENANCE KNOWLEDGE SEARCH
# =========================================================

def retrieve_documents(question, top_k=5):

    _, index, _, _, _ = get_services()

    response = index.similarity_search(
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
        num_results=top_k
    )

    manifest_columns = [
        column["name"]
        for column in response["manifest"]["columns"]
    ]

    documents = []

    for row in response["result"]["data_array"]:
        documents.append(dict(zip(manifest_columns, row)))

    return documents


@tool
def search_maintenance_knowledge(question: str) -> str:
    """
    Search the maintenance knowledge base for sensor definitions,
    technical maintenance information, dataset documentation
    and manufacturer specifications explicitly present in the sources.
    """

    documents = retrieve_documents(question, top_k=5)

    if not documents:
        return "No relevant maintenance knowledge was found."

    output = []

    for doc in documents:

        output.append(
            f"""
Document ID: {doc.get('document_id')}
Chunk ID: {doc.get('chunk_id')}
Title: {doc.get('title')}
Category: {doc.get('category')}
Sensor: {doc.get('sensor_name')}
Content: {doc.get('content')}
Source: {doc.get('source')}
"""
        )

    return "\n".join(output)


# =========================================================
# 4. TOOL 2 - DOCUMENTED FAILURE SUMMARY
# =========================================================

@tool
def get_documented_failure_summary() -> str:
    """
    Query the Gold sensor_labeled table for documented failure
    counts and failure event IDs, periods and record counts.
    """

    connection = get_sql_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                is_documented_failure,
                COUNT(*) AS record_count
            FROM intellimaintain.gold.sensor_labeled
            GROUP BY is_documented_failure
            ORDER BY is_documented_failure
        """)

        distribution = cursor.fetchall()

        cursor.execute("""
            SELECT
                failure_event_id,
                MIN(event_timestamp) AS start_time,
                MAX(event_timestamp) AS end_time,
                COUNT(*) AS record_count
            FROM intellimaintain.gold.sensor_labeled
            WHERE is_documented_failure = 1
              AND failure_event_id IS NOT NULL
            GROUP BY failure_event_id
            ORDER BY start_time
        """)

        events = cursor.fetchall()

        output = ["DOCUMENTED FAILURE SUMMARY"]

        for row in distribution:

            label = (
                "Documented failure"
                if row[0] == 1
                else "No documented failure label"
            )

            output.append(
                f"{label}: {row[1]:,} records"
            )

        for event in events:

            output.append(
                f"""
Failure event: {event[0]}
Start: {event[1]}
End: {event[2]}
Records: {event[3]:,}
"""
            )

        output.append(
            "Records without a documented failure label "
            "must not be interpreted as confirmed healthy."
        )

        cursor.close()

        return "\n".join(output)

    finally:
        connection.close()


# =========================================================
# 5. LANGGRAPH AGENT
# =========================================================

@st.cache_resource
def initialize_agent():

    _, _, _, _, llm = get_services()

    tools = [
        search_maintenance_knowledge,
        get_documented_failure_summary
    ]

    system_prompt = """
You are IntelliMaintain AI, an industrial predictive
maintenance assistant for an Air Production Unit.

TOOL SELECTION RULES:

1. Use search_maintenance_knowledge for:
   - Sensor definitions.
   - Technical maintenance information.
   - Manufacturer specifications.
   - Operating limits.
   - General maintenance questions.

2. Use get_documented_failure_summary only for:
   - Documented failure counts.
   - Failure event IDs.
   - Documented failure periods and timestamps.

3. Use both tools when the question requires both
   technical knowledge and documented failure statistics.

4. Do not call the failure summary tool for questions
   that only require sensor definitions or general knowledge.

SAFETY AND GROUNDING:

- Never describe unlabelled records as confirmed healthy.
- Never invent manufacturer-approved operating limits.
- Never treat dataset operating examples as OEM limits.
- Do not infer physical failure causes without evidence.
- Distinguish documented failures from model-predicted anomalies.
- If evidence is unavailable, explicitly say so.
- Cite document IDs and chunk IDs when using retrieved documents.
- Do not claim that anomaly detection proves physical failure.
- You are an advisory assistant, not an equipment control system.
- Maintenance decisions require qualified human review.
"""

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )

    return agent


# =========================================================
# 5b. COPILOT EXECUTION SETTINGS AND HISTORY MANAGEMENT
# =========================================================

# Recursion limit for the LangGraph agent. Validated as the smallest
# value that still completes normal tool-calling workflows (a normal
# knowledge question can require four agent hops plus three tool
# executions).
AGENT_RECURSION_LIMIT = 8

# Number of recent conversational turns retained as agent context.
CHAT_HISTORY_TURNS = 5


def trim_chat_history(messages, keep_turns=CHAT_HISTORY_TURNS):
    """Keep the most recent conversational turns for the agent.

    A turn is a HumanMessage plus everything the agent produced for it.
    The latest turn keeps its complete tool-call and tool-result chain
    so the LangGraph message structure stays valid. Older retained
    turns keep only the human message and the final assistant text,
    dropping historical tool payloads. Turns older than ``keep_turns``
    are removed entirely.
    """

    turns = []
    current = None

    for message in messages:

        if getattr(message, "type", "") == "human":
            current = [message]
            turns.append(current)

        elif current is not None:
            current.append(message)

    turns = turns[-keep_turns:]

    trimmed = []

    for position, turn in enumerate(turns):

        if position == len(turns) - 1:
            # Latest turn: keep the complete chain including tool pairs.
            trimmed.extend(turn)

        else:
            # Older turns: human message plus final assistant text only.
            trimmed.append(turn[0])

            for message in reversed(turn):

                is_final_answer = (
                    getattr(message, "type", "") == "ai"
                    and message.content
                    and not getattr(message, "tool_calls", None)
                )

                if is_final_answer:
                    trimmed.append(message)
                    break

    return trimmed


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select module",
    [
        "Equipment Health",
        "AI Maintenance Copilot",
        "Knowledge Base",
        "Diagnostics (SQL)",
        "About Project"
    ]
)


# =========================================================
# 7. EQUIPMENT HEALTH
# =========================================================

if page == "Equipment Health":

    st.header("Equipment Health & Predictive Maintenance Dashboard")

    st.info(
        "Predictive maintenance results generated from the "
        "MetroPT-3 dataset (Air Production Unit)."
    )

    # -----------------------------------------------------
    # 1. EXECUTIVE KPI CARDS
    # -----------------------------------------------------
    try:

        kpis = fetch_kpis().iloc[0]

        kpi_columns = st.columns(5)

        kpi_columns[0].metric(
            "Total records", f"{int(kpis.total_records):,}"
        )
        kpi_columns[1].metric(
            "Documented failure records",
            f"{int(kpis.documented_failures):,}"
        )
        kpi_columns[2].metric(
            "Unlabelled records", f"{int(kpis.unlabelled_records):,}"
        )
        kpi_columns[3].metric("Failure events", "4 (F1-F4)")
        kpi_columns[4].metric("Coverage", "Feb 1 - Sep 1, 2020")

        st.caption(
            "A missing documented failure label does not establish "
            "that the equipment was healthy."
        )

    except Exception as e:

        st.error("Could not load executive KPIs.")
        st.exception(e)

    # -----------------------------------------------------
    # 2. DOCUMENTED FAILURE EVENTS (F1-F4)
    # -----------------------------------------------------
    try:

        events = fetch_failure_events()

        events["duration_hours"] = (
            (events["end_time"] - events["start_time"])
            .dt.total_seconds() / 3600
        ).round(1)

        st.subheader("Documented Failure Events (F1-F4)")

        st.bar_chart(
            events.set_index("failure_event_id")["record_count"]
        )

        st.dataframe(
            events[[
                "failure_event_id", "record_count", "start_time",
                "end_time", "duration_hours"
            ]],
            hide_index=True
        )

        st.caption(
            "Documented failure events are ground-truth maintenance "
            "records. They are independent of model-detected anomalies."
        )

    except Exception as e:

        st.error("Could not load failure events.")
        st.exception(e)

    # -----------------------------------------------------
    # 3. SENSOR TRENDS (HOURLY AGGREGATES)
    # -----------------------------------------------------
    try:

        st.subheader("Sensor Trends")

        selector_columns = st.columns([2, 2])

        sensor = selector_columns[0].selectbox(
            "Sensor", SENSOR_COLUMNS, index=6
        )

        date_range = selector_columns[1].date_input(
            "Date range",
            (
                datetime.date(2020, 6, 5),
                datetime.date(2020, 6, 8)
            ),
            min_value=datetime.date(2020, 2, 1),
            max_value=datetime.date(2020, 9, 1)
        )

        if len(date_range) == 2:

            start_ts = date_range[0].isoformat() + "T00:00:00"
            end_ts = (
                date_range[1] + datetime.timedelta(days=1)
            ).isoformat() + "T00:00:00"

            trend = fetch_sensor_trend(sensor, start_ts, end_ts)

            if trend.empty:

                st.warning(
                    "No sensor records in the selected range."
                )

            else:

                st.line_chart(
                    trend.set_index("hour")[["mean_value"]]
                )

                st.caption(
                    f"{sensor}: hourly mean aggregated over "
                    f"{len(trend):,} hour buckets from minute-level "
                    "records."
                )

        else:

            st.info("Select a complete start and end date.")

    except Exception as e:

        st.error("Could not load sensor trends.")
        st.exception(e)

    # -----------------------------------------------------
    # 4. SEGMENT-LEVEL SENSOR BEHAVIOUR
    # -----------------------------------------------------
    try:

        segments = fetch_segment_summary()

        st.subheader("Segment-Level Sensor Behaviour")

        st.dataframe(segments, hide_index=True)

        st.caption(
            "Segments are contiguous operating periods identified in "
            "gold.sensor_segmented (332 segments in total). Shown are "
            "the 15 segments with the most documented failure records; "
            "remaining segments represent baseline operating behaviour."
        )

    except Exception as e:

        st.error("Could not load segment summary.")
        st.exception(e)

    # -----------------------------------------------------
    # 5. MONTHLY MODEL ANOMALY SUMMARIES (LSTM & CNN)
    # -----------------------------------------------------
    try:

        st.subheader("Monthly Model Anomaly Summaries")

        monthly = {
            model: fetch_model_monthly(model)
            for model in ["LSTM", "CNN"]
        }

        combined = monthly["LSTM"][["month", "anomalies"]].rename(
            columns={"anomalies": "LSTM anomalies"}
        )

        combined["CNN anomalies"] = (
            monthly["CNN"]["anomalies"].values
        )

        st.bar_chart(combined.set_index("month"))

        tab_lstm, tab_cnn = st.tabs(["LSTM", "CNN"])

        tab_lstm.dataframe(monthly["LSTM"], hide_index=True)
        tab_cnn.dataframe(monthly["CNN"], hide_index=True)

        lstm_metrics = fetch_model_metrics("LSTM").iloc[0]

        st.caption(
            f"Model-detected anomalies are predictions on the shared "
            f"test subset: {int(lstm_metrics.records):,} records "
            f"(April-September 2020) containing "
            f"{int(lstm_metrics.positives):,} documented-failure "
            "records. They are distinct from documented failures."
        )

    except Exception as e:

        st.error("Could not load model anomaly summaries.")
        st.exception(e)

    # -----------------------------------------------------
    # 6. MODEL COMPARISON (PRECISION / RECALL / F1)
    # -----------------------------------------------------
    try:

        st.subheader("Model Comparison")

        rows = []

        for model in ["LSTM", "CNN"]:

            metrics = fetch_model_metrics(model).iloc[0]

            precision = (
                metrics.true_positives /
                (metrics.true_positives + metrics.false_positives)
            )
            recall = (
                metrics.true_positives /
                (metrics.true_positives + metrics.false_negatives)
            )
            f1_score = (
                2 * precision * recall / (precision + recall)
            )

            rows.append({
                "Model": f"{model} autoencoder",
                "Precision": f"{precision:.2%}",
                "Recall": f"{recall:.2%}",
                "F1": f"{f1_score:.2%}",
                "Anomalies flagged": int(metrics.anomalies),
                "Test records": int(metrics.records),
                "Documented failures in test set": int(metrics.positives)
            })

        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.caption(
            "Precision, recall and F1 compare model is_anomaly flags "
            "against documented failure labels on the shared test "
            "subset (April-September 2020). Evaluation populations "
            "must not be mixed: documented failures cover all 1,516,948 "
            "labelled records; model metrics cover only the test subset."
        )

    except Exception as e:

        st.error("Could not load model comparison.")
        st.exception(e)

    # -----------------------------------------------------
    # 7. ISOLATION FOREST (STATIC CONFIGURATION SUMMARY)
    # -----------------------------------------------------
    st.subheader("Isolation Forest (Configuration Summary)")

    st.markdown(
        """
- **Training period:** February 2020
- **Validation period:** March 2020
- **Anomaly score:** `-score_samples` over 51 engineered sensor features
- **Threshold:** 99.5th percentile of validation scores (0.7094)
- **Reported result:** 1,153 anomalies on 230,405 validation records
"""
    )

    st.caption(
        "Isolation Forest predictions are not persisted as a table or "
        "file at this stage. The reported 1,153 anomalies cannot be "
        "independently verified from a persisted prediction dataset. "
        "Its validation population (March 2020) also differs from the "
        "LSTM/CNN test subset (April-September 2020): these figures "
        "must not be compared directly."
    )


# =========================================================
# 8. AI MAINTENANCE COPILOT
# =========================================================

elif page == "AI Maintenance Copilot":

    st.header("Ask IntelliMaintain AI")

    st.write(
        "Ask questions about compressor sensors, "
        "equipment behaviour and documented failures."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display previous conversation
    for message in st.session_state.chat_history:

        if message.type == "human":

            with st.chat_message("user"):
                st.markdown(message.content)

        elif message.type == "ai" and message.content:

            with st.chat_message("assistant"):
                st.markdown(message.content)

    question = st.chat_input(
        "Ask about sensor behaviour or documented failures..."
    )

    if question:

        if st.session_state.get("agent_busy"):

            st.warning(
                "The assistant is still completing the previous "
                "question. Please wait for it to finish."
            )

        else:

            st.session_state.agent_busy = True

            try:

                st.session_state.chat_history.append(
                    HumanMessage(content=question)
                )

                with st.chat_message("user"):
                    st.markdown(question)

                agent = initialize_agent()

                with st.chat_message("assistant"):

                    status = st.status(
                        "IntelliMaintain AI is investigating...",
                        expanded=False
                    )

                    history = st.session_state.chat_history

                    stream_state = {
                        "new_messages": [],
                        "error": None
                    }

                    answer_chunks = []

                    def answer_stream():

                        hop_tool_calls = False

                        try:

                            for item in agent.stream(
                                {"messages": history},
                                config={
                                    "recursion_limit": AGENT_RECURSION_LIMIT
                                },
                                stream_mode=["messages", "updates"]
                            ):

                                if len(item) == 3:
                                    _, mode, payload = item
                                else:
                                    mode, payload = item

                                if mode == "updates":

                                    for node, update in payload.items():

                                        node_messages = (
                                            update.get("messages", [])
                                            if isinstance(update, dict)
                                            else []
                                        )

                                        stream_state[
                                            "new_messages"
                                        ].extend(node_messages)

                                        if node == "agent":

                                            for message in node_messages:

                                                calls = [
                                                    tool_call["name"]
                                                    for tool_call in (
                                                        getattr(
                                                            message,
                                                            "tool_calls",
                                                            None
                                                        )
                                                        or []
                                                    )
                                                ]

                                                if (
                                                    "search_maintenance"
                                                    "_knowledge"
                                                    in calls
                                                ):
                                                    status.update(
                                                        label=(
                                                            "Searching "
                                                            "maintenance "
                                                            "knowledge..."
                                                        )
                                                    )

                                                elif (
                                                    "get_documented"
                                                    "_failure_summary"
                                                    in calls
                                                ):
                                                    status.update(
                                                        label=(
                                                            "Executing "
                                                            "documented "
                                                            "failure query..."
                                                        )
                                                    )

                                elif mode == "messages":

                                    chunk, meta = payload

                                    if isinstance(chunk, ToolMessage):
                                        hop_tool_calls = False
                                        continue

                                    if not isinstance(
                                        chunk, AIMessageChunk
                                    ):
                                        continue

                                    if meta.get(
                                        "langgraph_node"
                                    ) != "agent":
                                        continue

                                    if getattr(
                                        chunk, "tool_call_chunks", None
                                    ):
                                        hop_tool_calls = True
                                        continue

                                    text = (
                                        chunk.content
                                        if isinstance(chunk.content, str)
                                        else ""
                                    )

                                    if not text or hop_tool_calls:
                                        continue

                                    if not answer_chunks:
                                        status.update(
                                            label=(
                                                "Preparing final "
                                                "response..."
                                            )
                                        )

                                    answer_chunks.append(text)
                                    yield text

                        except GraphRecursionError:
                            stream_state["error"] = "recursion"

                        if not answer_chunks:

                            stream_state["error"] = (
                                stream_state["error"] or "empty"
                            )

                            fallback = (
                                "The investigation could not be completed "
                                "within the allowed reasoning steps. Please "
                                "rephrase the question or ask it in smaller "
                                "parts."
                            )

                            answer_chunks.append(fallback)
                            yield fallback

                    answer = st.write_stream(answer_stream)

                    if stream_state["error"] is None:

                        status.update(
                            label="Investigation complete",
                            state="complete",
                            expanded=False
                        )

                    else:

                        status.update(
                            label="Investigation stopped early",
                            state="error",
                            expanded=False
                        )

                        st.session_state.chat_history.append(
                            AIMessage(content=answer)
                        )

                    st.session_state.chat_history = trim_chat_history(
                        st.session_state.chat_history
                        + stream_state["new_messages"],
                        keep_turns=CHAT_HISTORY_TURNS
                    )

            except Exception as e:

                st.error(
                    "The AI investigation could not be completed."
                )

                st.exception(e)

            finally:
                st.session_state.agent_busy = False


# =========================================================
# 9. KNOWLEDGE BASE
# =========================================================

elif page == "Knowledge Base":

    st.header("Maintenance Knowledge Base")

    st.write(
        "Semantic retrieval from the MetroPT-3 "
        "maintenance knowledge collection."
    )

    search_question = st.text_input(
        "Search maintenance knowledge",
        placeholder="Search for a sensor or failure..."
    )

    if st.button("Search Knowledge"):

        if search_question.strip():

            try:

                with st.spinner("Searching knowledge base..."):

                    results = retrieve_documents(
                        search_question,
                        top_k=5
                    )

                if not results:

                    st.warning("No relevant knowledge found.")

                for result in results:

                    st.markdown(
                        f"### {result.get('title')}"
                    )

                    st.write(result.get("content"))

                    st.caption(
                        f"Document: {result.get('document_id')} | "
                        f"Chunk: {result.get('chunk_id')}"
                    )

                    st.divider()

            except Exception as e:

                st.error("Knowledge search failed.")
                st.exception(e)


# =========================================================
# 9B. SQL DIAGNOSTICS (TEMPORARY)
# =========================================================

elif page == "Diagnostics (SQL)":

    st.header("SQL Connectivity Diagnostics")

    st.caption(
        "Runs SELECT 1, then the Gold table aggregation, "
        "reporting the exact failing stage. "
        "Remove this module after troubleshooting."
    )

    st.code(run_sql_diagnostics())


# =========================================================
# 10. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.header("IntelliMaintain AI")

    st.write("""
    IntelliMaintain AI is an academic industrial
    intelligence and predictive maintenance project.

    **Project capabilities**

    - Bronze, Silver and Gold data architecture.
    - Isolation Forest anomaly detection.
    - LSTM Autoencoder.
    - CNN Autoencoder comparison.
    - Databricks AI Search and RAG.
    - GPT OSS 20B.
    - LangGraph tool-calling agent.
    - Structured Gold data queries.
    - MLflow model tracking and agent observability.
    - Agent evaluation and monitoring.
    """)

    st.warning(
        "This application is an experimental academic "
        "decision-support system, not a certified "
        "industrial safety system."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.caption(
    "IntelliMaintain AI | Industrial Intelligence "
    "and Predictive Maintenance Copilot"
)