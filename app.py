"""
app.py
======
Streamlit entrypoint for the LLM-Powered Data Analyst Agent.

Run with:
    streamlit run app.py
"""
import os
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent.core import build_agent, run_query
from agent.memory import clear_memory
from utils.data_loader import get_quick_stats, load_csv, sample_for_agent

load_dotenv()

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Analyst Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .chat-user   { background:#1e2130; border-radius:12px; padding:12px 16px; margin:8px 0; }
  .chat-agent  { background:#0e1525; border-radius:12px; padding:12px 16px; margin:8px 0;
                 border-left:3px solid #4f8ef7; }
  .stat-card   { background:#1a1d2e; border-radius:10px; padding:14px; text-align:center; }
  .stat-val    { font-size:1.6rem; font-weight:700; color:#4f8ef7; }
  .stat-label  { font-size:.78rem; color:#8a8faa; margin-top:2px; }
  .suggestion  { cursor:pointer; background:#1e2130; border:1px solid #2e3150;
                 border-radius:8px; padding:8px 12px; font-size:.85rem;
                 margin:4px 0; transition:border-color .2s; }
  .suggestion:hover { border-color:#4f8ef7; }
  .badge       { display:inline-block; padding:2px 8px; border-radius:12px;
                 font-size:.72rem; font-weight:600; margin-right:4px; }
  .badge-blue  { background:#0c2a5e; color:#4f8ef7; }
  .badge-green { background:#0a2a0a; color:#00c896; }
</style>
""", unsafe_allow_html=True)

# ─── Session state defaults ───────────────────────────────────────────────────
for key, default in {
    "df": None,
    "agent": None,
    "messages": [],
    "agent_charts": [],
    "file_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Data Analyst Agent")
    st.markdown(
        "<span class='badge badge-blue'>LangChain</span>"
        "<span class='badge badge-blue'>GPT-4o mini</span>"
        "<span class='badge badge-green'>Pandas</span>"
        "<span class='badge badge-green'>Plotly</span>",
        unsafe_allow_html=True,
    )
    st.divider()

    # File uploader
    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help="Any CSV with headers. Max 50 MB recommended.",
    )

    # Load sample data button
    if st.button("Load sample sales data", use_container_width=True):
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "sales.csv")
        with open(sample_path, "rb") as f:
            import io
            uploaded = io.BytesIO(f.read())
            uploaded.name = "sales.csv"  # type: ignore[attr-defined]

    if uploaded is not None:
        if st.session_state["file_name"] != getattr(uploaded, "name", "sales.csv"):
            with st.spinner("Loading data…"):
                df = load_csv(uploaded)
                st.session_state["df"] = df
                st.session_state["file_name"] = getattr(uploaded, "name", "sales.csv")
                st.session_state["agent"] = build_agent(df)
                st.session_state["messages"] = []
                st.session_state["agent_charts"] = []
                clear_memory(st.session_state)
            st.success(f"Loaded {len(df):,} rows")

    # Dataset stats
    if st.session_state["df"] is not None:
        st.divider()
        st.markdown("**Dataset overview**")
        stats = get_quick_stats(st.session_state["df"])

        cols = st.columns(2)
        for i, (label, val) in enumerate([
            ("Rows",    f"{stats['rows']:,}"),
            ("Columns", stats["columns"]),
            ("Numeric", stats["numeric_cols"]),
            ("Categoric", stats["categorical_cols"]),
            ("Dates",   stats["date_cols"]),
            ("Missing", f"{stats['missing_pct']}%"),
        ]):
            with cols[i % 2]:
                st.markdown(
                    f"<div class='stat-card'>"
                    f"<div class='stat-val'>{val}</div>"
                    f"<div class='stat-label'>{label}</div></div>",
                    unsafe_allow_html=True,
                )
            if i % 2 == 1:
                st.markdown("")

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["agent_charts"] = []
            clear_memory(st.session_state)
            st.rerun()

    # API key input if not in env
    if not os.getenv("OPENAI_API_KEY"):
        st.divider()
        api_key = st.text_input("OpenAI API Key", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            if st.session_state["df"] is not None:
                st.session_state["agent"] = build_agent(st.session_state["df"])


# ─── Main panel ──────────────────────────────────────────────────────────────
if st.session_state["df"] is None:
    # Landing page
    st.markdown("## Welcome to the Data Analyst Agent")
    st.markdown(
        "Upload a CSV in the sidebar (or load the sample dataset) "
        "then ask questions in plain English."
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Ask anything**\n\nWhat are the top 5 products by revenue?")
    with col2:
        st.info("**Get charts**\n\nShow me a bar chart of sales by region")
    with col3:
        st.info("**Deep analysis**\n\nFind outliers in the revenue column")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

# Data preview tab
tab_chat, tab_data, tab_schema = st.tabs(["Chat", "Data preview", "Schema"])

with tab_data:
    n = min(int(os.getenv("MAX_ROWS_DISPLAY", 500)), len(df))
    st.caption(f"Showing first {n:,} of {len(df):,} rows")
    st.dataframe(df.head(n), use_container_width=True, height=400)

with tab_schema:
    from utils.data_loader import build_schema_description
    st.code(build_schema_description(df), language="text")

with tab_chat:
    # Suggested questions (shown only when conversation is empty)
    if not st.session_state["messages"]:
        st.markdown("#### Suggested questions")
        suggestions = [
            "What are the top 5 products by total revenue?",
            "Show me a bar chart of revenue by region",
            "Are there any outliers in the revenue column?",
            "What is the monthly revenue trend?",
            "Which sales rep has the highest average deal size?",
            "Show the correlation between quantity and revenue",
        ]
        cols = st.columns(2)
        for i, q in enumerate(suggestions):
            if cols[i % 2].button(q, key=f"sug_{i}", use_container_width=True):
                st.session_state["messages"].append({"role": "user", "content": q})
                st.rerun()

    # Render chat history
    for msg in st.session_state["messages"]:
        role_class = "chat-user" if msg["role"] == "user" else "chat-agent"
        prefix     = "**You:** " if msg["role"] == "user" else "**Agent:** "
        st.markdown(
            f"<div class='{role_class}'>{prefix}{msg['content']}</div>",
            unsafe_allow_html=True,
        )

    # Render any charts produced so far
    for fig in st.session_state.get("agent_charts", []):
        st.plotly_chart(fig, use_container_width=True)

    # Chat input
    question = st.chat_input("Ask anything about your data…")

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        st.session_state["agent_charts"] = []   # clear old charts for this turn

        with st.spinner("Thinking…"):
            agent = st.session_state["agent"]
            if agent is None:
                st.error("Agent not initialised. Check your OpenAI API key.")
                st.stop()
            answer = run_query(agent, question)

        st.session_state["messages"].append({"role": "assistant", "content": answer})

        # Render new charts
        for fig in st.session_state.get("agent_charts", []):
            st.plotly_chart(fig, use_container_width=True)

        st.rerun()
