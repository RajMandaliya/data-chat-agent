"""
agent/tools/plotly_tool.py
==========================
Generates Plotly figures from structured JSON instructions.
The agent emits chart specs; this tool renders them and stores
the figure in Streamlit session_state so the UI can display it.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from langchain.tools import BaseTool
from pydantic import Field

logger = logging.getLogger(__name__)

CHART_TYPES = {
    "bar", "line", "scatter", "histogram", "box", "pie",
    "area", "heatmap", "violin", "treemap",
}


class PlotlyTool(BaseTool):
    """Generate Plotly charts from the dataset and display them in the UI."""

    name: str = "generate_chart"
    description: str = (
        "Generate a Plotly chart from the dataset. "
        "Returns a confirmation message; the chart appears in the UI automatically.\n"
        "Input must be JSON with keys:\n"
        "  chart_type : bar | line | scatter | histogram | box | pie | area | heatmap | violin | treemap\n"
        "  x          : column name for x-axis (or 'index')\n"
        "  y          : column name(s) for y-axis — string or list of strings\n"
        "  color      : (optional) column name to color-code series\n"
        "  title      : (optional) chart title string\n"
        "  agg        : (optional) pre-aggregate: {\"by\": \"region\", \"col\": \"revenue\", \"func\": \"sum\"}\n"
        "  orientation: (optional) 'h' for horizontal bars\n"
        "Examples:\n"
        "  {\"chart_type\":\"bar\",\"x\":\"region\",\"y\":\"revenue\",\"agg\":{\"by\":\"region\",\"col\":\"revenue\",\"func\":\"sum\"},\"title\":\"Revenue by region\"}\n"
        "  {\"chart_type\":\"line\",\"x\":\"date\",\"y\":\"revenue\",\"color\":\"category\",\"title\":\"Revenue over time\"}\n"
        "  {\"chart_type\":\"scatter\",\"x\":\"quantity\",\"y\":\"revenue\",\"color\":\"region\"}"
    )

    df: Any = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, tool_input: str) -> str:
        try:
            spec = json.loads(tool_input)
        except json.JSONDecodeError as exc:
            return f"Invalid JSON: {exc}"

        chart_type = spec.get("chart_type", "bar").lower()
        if chart_type not in CHART_TYPES:
            return f"Unknown chart type '{chart_type}'. Choose from: {', '.join(sorted(CHART_TYPES))}"

        try:
            fig = self._build_figure(spec, chart_type)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif"),
                margin=dict(t=50, l=60, r=20, b=60),
            )
            # Push into session state so Streamlit can render it
            if "agent_charts" not in st.session_state:
                st.session_state["agent_charts"] = []
            st.session_state["agent_charts"].append(fig)
            return f"Chart '{spec.get('title', chart_type)}' generated successfully and displayed below."
        except Exception as exc:
            logger.warning(f"PlotlyTool error: {exc}")
            return f"Chart error: {exc}"

    async def _arun(self, tool_input: str) -> str:
        return self._run(tool_input)

    def _build_figure(self, spec: dict, chart_type: str) -> go.Figure:
        df = self._prepare_df(spec)
        x      = spec.get("x")
        y      = spec.get("y")
        color  = spec.get("color")
        title  = spec.get("title", "")
        orient = spec.get("orientation", "v")

        kwargs = dict(data_frame=df, title=title)
        if x:
            kwargs["x"] = x
        if y:
            kwargs["y"] = y
        if color:
            kwargs["color"] = color

        if chart_type == "bar":
            kwargs["barmode"] = spec.get("barmode", "group")
            if orient == "h":
                kwargs["orientation"] = "h"
                kwargs["x"], kwargs["y"] = kwargs.get("y"), kwargs.get("x")
            return px.bar(**kwargs)

        if chart_type == "line":
            return px.line(**kwargs, markers=spec.get("markers", False))

        if chart_type == "scatter":
            if spec.get("size"):
                kwargs["size"] = spec["size"]
            return px.scatter(**kwargs)

        if chart_type == "histogram":
            kwargs.pop("y", None)
            kwargs["nbins"] = spec.get("nbins", 30)
            return px.histogram(**kwargs)

        if chart_type == "box":
            return px.box(**kwargs)

        if chart_type == "pie":
            kwargs.pop("x", None)
            kwargs.pop("color", None)
            kwargs["names"] = x
            kwargs["values"] = y
            return px.pie(**kwargs)

        if chart_type == "area":
            return px.area(**kwargs)

        if chart_type == "heatmap":
            pivot = df.pivot_table(
                index=spec.get("index", x),
                columns=spec.get("columns", color),
                values=y,
                aggfunc=spec.get("aggfunc", "mean"),
            )
            return px.imshow(pivot, title=title, aspect="auto")

        if chart_type == "violin":
            return px.violin(**kwargs, box=True)

        if chart_type == "treemap":
            kwargs["path"] = spec.get("path", [x])
            kwargs.pop("x", None)
            return px.treemap(**kwargs)

        raise ValueError(f"Unhandled chart type: {chart_type}")

    def _prepare_df(self, spec: dict) -> pd.DataFrame:
        """Optionally aggregate the DataFrame before charting."""
        agg = spec.get("agg")
        if not agg:
            return self.df

        by   = agg["by"]
        col  = agg["col"]
        func = agg.get("func", "sum")

        grouped = self.df.groupby(by)[col].agg(func).reset_index()
        grouped.columns = [by, col]
        sort = agg.get("sort", True)
        if sort:
            grouped = grouped.sort_values(col, ascending=agg.get("ascending", False))
        return grouped
