"""
utils/data_loader.py
====================
Handles CSV ingestion, type inference, and produces a concise
schema string that gets injected into every agent prompt so the
LLM always knows what columns it has to work with.
"""
from __future__ import annotations

import io
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Maximum rows to keep in memory; larger files are sampled for the agent
# but the full frame is used for aggregations.
MAX_AGENT_ROWS = 5_000


def load_csv(source: io.BytesIO | str) -> pd.DataFrame:
    """
    Read a CSV from a file-like object or path.
    Attempts smart dtype inference: dates, booleans, numerics.
    """
    df = pd.read_csv(source, low_memory=False)
    # Pre-parse any columns named 'date' or ending in '_date' / '_at'
    for col in df.columns:
        if col.lower() in ("date", "datetime") or col.lower().endswith(("_date", "_at")):
            try:
                df[col] = pd.to_datetime(df[col])
            except Exception:
                pass
    df = _infer_types(df)
    logger.info(f"Loaded CSV: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


def _infer_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        # Try datetime
        if df[col].dtype == object:
            try:
                converted = pd.to_datetime(df[col], infer_datetime_format=True)
                if converted.notna().sum() > 0.8 * len(df):
                    df[col] = converted
                    continue
            except Exception:
                pass

        # Try boolean
        if df[col].dtype == object:
            uniq = set(df[col].dropna().str.lower().unique())
            if uniq <= {"true", "false", "yes", "no", "1", "0"}:
                df[col] = df[col].map(
                    lambda v: str(v).lower() in ("true", "yes", "1")
                    if pd.notna(v) else np.nan
                )
                continue

        # Try numeric
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col])
            except Exception:
                pass

    return df


def build_schema_description(df: pd.DataFrame) -> str:
    """
    Return a compact schema string for injection into the agent system prompt.

    Example output:
        Columns (10 total):
          date          datetime64[ns]   800 non-null
          region        object           4 unique values: North, South, East, West
          revenue       float64          min=39.0  max=23940.0  mean=1847.3
          ...
    """
    lines = [f"DataFrame shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n", "Columns:"]
    for col in df.columns:
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        null_pct = 100 * (1 - non_null / len(df))

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            mn, mx = df[col].min(), df[col].max()
            lines.append(f"  {col:<22} {dtype:<20} range: {mn.date()} → {mx.date()}")

        elif pd.api.types.is_numeric_dtype(df[col]):
            mn  = round(float(df[col].min()), 3)
            mx  = round(float(df[col].max()), 3)
            avg = round(float(df[col].mean()), 3)
            lines.append(
                f"  {col:<22} {dtype:<20} min={mn}  max={mx}  mean={avg}"
                + (f"  ({null_pct:.0f}% null)" if null_pct > 0 else "")
            )

        else:
            n_unique = df[col].nunique()
            if n_unique <= 8:
                sample = ", ".join(str(v) for v in df[col].dropna().unique()[:8])
                lines.append(f"  {col:<22} {dtype:<20} {n_unique} unique: {sample}")
            else:
                lines.append(f"  {col:<22} {dtype:<20} {n_unique} unique values")

    return "\n".join(lines)


def sample_for_agent(df: pd.DataFrame) -> pd.DataFrame:
    """Return a representative sample if the frame exceeds MAX_AGENT_ROWS."""
    if len(df) <= MAX_AGENT_ROWS:
        return df
    return df.sample(MAX_AGENT_ROWS, random_state=42).reset_index(drop=True)


def get_quick_stats(df: pd.DataFrame) -> dict:
    """Return a dict of quick summary stats shown in the UI sidebar."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    date_cols    = df.select_dtypes(include="datetime").columns.tolist()
    cat_cols     = df.select_dtypes(include="object").columns.tolist()

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_cols": len(numeric_cols),
        "categorical_cols": len(cat_cols),
        "date_cols": len(date_cols),
        "missing_pct": round(100 * df.isna().sum().sum() / df.size, 2),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }
