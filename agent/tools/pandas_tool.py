"""
agent/tools/pandas_tool.py
==========================
Gives the LangChain agent the ability to run Pandas operations
against the uploaded DataFrame.

Safety model
------------
We do NOT use `eval()` or `exec()` on arbitrary strings.
Instead the tool accepts a structured JSON payload that maps to
a pre-approved set of operations (filter, groupby, sort, head, …).
The LLM is prompted to emit this JSON format, and the tool validates
and executes it — no code injection possible.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from langchain.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PandasInput(BaseModel):
    operation: str = Field(
        description=(
            "One of: describe | head | tail | filter | groupby | sort | "
            "value_counts | correlation | missing | shape | columns"
        )
    )
    params: dict = Field(default_factory=dict, description="Operation parameters")


class PandasTool(BaseTool):
    """Execute structured Pandas operations against the loaded DataFrame."""

    name: str = "pandas_query"
    description: str = (
        "Run a Pandas operation on the dataset. "
        "Use for filtering rows, grouping, sorting, counting, or describing data. "
        "Input must be JSON: {\"operation\": \"<op>\", \"params\": {...}}\n"
        "Operations:\n"
        "  describe  — {}  summary statistics for all numeric columns\n"
        "  head      — {\"n\": 5}  first N rows\n"
        "  tail      — {\"n\": 5}  last N rows\n"
        "  shape     — {}  number of rows and columns\n"
        "  columns   — {}  column names and dtypes\n"
        "  filter    — {\"column\": \"region\", \"op\": \"==\", \"value\": \"North\"}\n"
        "  groupby   — {\"by\": \"region\", \"agg\": {\"revenue\": \"sum\"}}\n"
        "  sort      — {\"by\": \"revenue\", \"ascending\": false, \"n\": 10}\n"
        "  value_counts — {\"column\": \"category\"}\n"
        "  correlation  — {\"columns\": [\"revenue\", \"quantity\"]}\n"
        "  missing   — {}  count of null values per column"
    )

    df: Any = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, tool_input: str) -> str:
        try:
            payload = json.loads(tool_input)
            op      = payload.get("operation", "").lower()
            params  = payload.get("params", {})
        except json.JSONDecodeError:
            # Be lenient: treat plain operation names with no params
            op, params = tool_input.strip().lower(), {}

        try:
            result = self._dispatch(op, params)
            return self._format(result)
        except Exception as exc:
            logger.warning(f"PandasTool error [{op}]: {exc}")
            return f"Error executing '{op}': {exc}"

    async def _arun(self, tool_input: str) -> str:
        return self._run(tool_input)

    # ------------------------------------------------------------------ #
    # Dispatch                                                             #
    # ------------------------------------------------------------------ #
    def _dispatch(self, op: str, params: dict) -> Any:
        df = self.df

        if op == "describe":
            return df.describe(include="all").round(3)

        if op == "head":
            return df.head(params.get("n", 5))

        if op == "tail":
            return df.tail(params.get("n", 5))

        if op == "shape":
            return {"rows": df.shape[0], "columns": df.shape[1]}

        if op == "columns":
            return {col: str(dtype) for col, dtype in df.dtypes.items()}

        if op == "missing":
            missing = df.isna().sum()
            return missing[missing > 0].to_dict() or {"message": "No missing values"}

        if op == "filter":
            col   = params["column"]
            op_   = params.get("op", "==")
            value = params["value"]
            if op_ == "==":
                filtered = df[df[col] == value]
            elif op_ == "!=":
                filtered = df[df[col] != value]
            elif op_ == ">":
                filtered = df[df[col] > value]
            elif op_ == ">=":
                filtered = df[df[col] >= value]
            elif op_ == "<":
                filtered = df[df[col] < value]
            elif op_ == "<=":
                filtered = df[df[col] <= value]
            elif op_ == "contains":
                filtered = df[df[col].astype(str).str.contains(str(value), case=False, na=False)]
            else:
                raise ValueError(f"Unknown filter op: {op_}")
            return filtered.head(params.get("n", 20))

        if op == "groupby":
            by  = params["by"]
            agg = params.get("agg", {"*": "count"})
            if "*" in agg:
                result = df.groupby(by).size().reset_index(name="count")
            else:
                result = df.groupby(by).agg(agg).reset_index().round(3)
            sort_col = params.get("sort_by")
            if sort_col and sort_col in result.columns:
                result = result.sort_values(sort_col, ascending=params.get("ascending", False))
            return result

        if op == "sort":
            by_col = params["by"]
            asc    = params.get("ascending", True)
            n      = params.get("n", 10)
            return df.sort_values(by_col, ascending=asc).head(n)

        if op == "value_counts":
            col = params["column"]
            normalize = params.get("normalize", False)
            result = df[col].value_counts(normalize=normalize)
            if normalize:
                result = result.round(4)
            return result.reset_index().rename(columns={"index": col, col: "count"})

        if op == "correlation":
            cols = params.get("columns")
            sub  = df[cols] if cols else df.select_dtypes(include="number")
            return sub.corr().round(4)

        raise ValueError(f"Unknown operation: '{op}'. Valid ops: describe, head, tail, shape, columns, filter, groupby, sort, value_counts, correlation, missing")

    # ------------------------------------------------------------------ #
    # Formatting                                                           #
    # ------------------------------------------------------------------ #
    def _format(self, result: Any) -> str:
        if isinstance(result, pd.DataFrame):
            if len(result) > 50:
                result = result.head(50)
            return result.to_markdown(index=False)
        if isinstance(result, pd.Series):
            return result.to_markdown()
        if isinstance(result, dict):
            return json.dumps(result, indent=2, default=str)
        return str(result)
