"""
agent/core.py
=============
Assembles and runs the LangChain ReAct agent.

Architecture
------------
  LLM           : OpenAI GPT-4o-mini (configurable via env)
  Agent type    : OPENAI_FUNCTIONS — uses native function-calling,
                  more reliable than text-based ReAct for structured tool inputs
  Tools         : PandasTool, PlotlyTool, StatsTool
  Memory        : ConversationBufferWindowMemory (last 10 turns)
  System prompt : Injected with the full DataFrame schema so the LLM
                  always knows column names + dtypes without needing to ask
"""
from __future__ import annotations

import logging
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.memory import get_memory
from agent.tools.pandas_tool import PandasTool
from agent.tools.plotly_tool import PlotlyTool
from agent.tools.stats_tool import StatsTool
from utils.data_loader import build_schema_description

load_dotenv()
logger = logging.getLogger(__name__)

SYSTEM_TEMPLATE = """\
You are an expert data analyst assistant. You help users understand their data \
by answering questions, running analyses, and generating charts.

You have access to three tools:
  - pandas_query      : filter, group, sort, and explore the dataset
  - generate_chart    : create Plotly visualisations (bar, line, scatter, etc.)
  - statistical_analysis : outliers, distributions, trends, correlations

Always think step-by-step:
1. Understand what the user wants
2. Choose the right tool(s)
3. Interpret the result and reply in plain English with key insights
4. Suggest follow-up analyses when relevant

Current dataset schema:
{schema}

Rules:
- Never make up data — always use a tool to look up values
- When plotting, also describe what the chart shows in text
- Keep answers concise but insightful
- If a question is ambiguous, make a reasonable assumption and state it
"""


def build_agent(df: pd.DataFrame) -> AgentExecutor:
    """Build a fresh AgentExecutor for the given DataFrame."""
    schema = build_schema_description(df)

    llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    tools = [
        PandasTool(df=df),
        PlotlyTool(df=df),
        StatsTool(df=df),
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE.format(schema=schema)),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_functions_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=get_memory(st.session_state),
        verbose=True,
        max_iterations=6,
        handle_parsing_errors=True,
    )


def run_query(agent_executor: AgentExecutor, question: str) -> str:
    """
    Run a user question through the agent and return the final answer.
    Charts are side-effected into st.session_state["agent_charts"].
    """
    try:
        result = agent_executor.invoke({"input": question})
        return result.get("output", "No response generated.")
    except Exception as exc:
        logger.error(f"Agent error: {exc}")
        return f"I encountered an error: {exc}\nTry rephrasing your question."
