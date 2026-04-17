"""
agent/tools/stats_tool.py
=========================
Statistical analysis tools: describe, outlier detection,
correlation analysis, distribution tests, and trend detection.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from langchain.tools import BaseTool
from pydantic import Field

logger = logging.getLogger(__name__)


class StatsTool(BaseTool):
    """Run statistical analyses on the dataset."""

    name: str = "statistical_analysis"
    description: str = (
        "Run statistical analysis on the dataset. "
        "Input must be JSON with key 'analysis' and optional params.\n"
        "Analyses:\n"
        "  outliers      — {\"analysis\":\"outliers\",\"column\":\"revenue\",\"method\":\"iqr\"}\n"
        "  distribution  — {\"analysis\":\"distribution\",\"column\":\"revenue\"}\n"
        "  trend         — {\"analysis\":\"trend\",\"date_col\":\"date\",\"value_col\":\"revenue\"}\n"
        "  top_n         — {\"analysis\":\"top_n\",\"group_col\":\"sales_rep\",\"value_col\":\"revenue\",\"n\":5}\n"
        "  segment_perf  — {\"analysis\":\"segment_perf\",\"segment_col\":\"region\",\"value_col\":\"revenue\"}\n"
        "  correlation   — {\"analysis\":\"correlation\",\"columns\":[\"revenue\",\"quantity\"]}"
    )

    df: Any = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, tool_input: str) -> str:
        try:
            payload = json.loads(tool_input)
        except json.JSONDecodeError:
            payload = {"analysis": tool_input.strip()}

        analysis = payload.get("analysis", "").lower()

        dispatch = {
            "outliers":     self._outliers,
            "distribution": self._distribution,
            "trend":        self._trend,
            "top_n":        self._top_n,
            "segment_perf": self._segment_perf,
            "correlation":  self._correlation,
        }
        fn = dispatch.get(analysis)
        if not fn:
            return (
                f"Unknown analysis '{analysis}'. "
                f"Choose from: {', '.join(dispatch.keys())}"
            )
        try:
            return fn(payload)
        except Exception as exc:
            logger.warning(f"StatsTool error [{analysis}]: {exc}")
            return f"Analysis error: {exc}"

    async def _arun(self, tool_input: str) -> str:
        return self._run(tool_input)

    # ------------------------------------------------------------------ #
    def _outliers(self, p: dict) -> str:
        col    = p["column"]
        method = p.get("method", "iqr")
        series = self.df[col].dropna()

        if method == "iqr":
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask = (self.df[col] < lo) | (self.df[col] > hi)
        elif method == "zscore":
            z = (series - series.mean()) / series.std()
            mask = z.abs() > 3
            lo, hi = series.mean() - 3 * series.std(), series.mean() + 3 * series.std()
        else:
            return f"Unknown method '{method}'. Use 'iqr' or 'zscore'."

        outliers = self.df[mask]
        pct = 100 * len(outliers) / len(self.df)
        result = {
            "column": col, "method": method,
            "outlier_count": len(outliers),
            "outlier_pct": round(pct, 2),
            "lower_bound": round(lo, 3),
            "upper_bound": round(hi, 3),
            "min_outlier": round(float(self.df.loc[mask, col].min()), 3) if len(outliers) else None,
            "max_outlier": round(float(self.df.loc[mask, col].max()), 3) if len(outliers) else None,
        }
        return json.dumps(result, indent=2)

    def _distribution(self, p: dict) -> str:
        col = p["column"]
        s   = self.df[col].dropna()

        try:
            from scipy import stats as sp_stats
            _, p_norm = sp_stats.normaltest(s)
            skew = round(float(sp_stats.skew(s)), 4)
            kurt = round(float(sp_stats.kurtosis(s)), 4)
            normal_flag = "likely normal" if p_norm > 0.05 else "not normal"
        except ImportError:
            p_norm = skew = kurt = None
            normal_flag = "scipy not installed"

        result = {
            "column": col,
            "count":  int(s.count()),
            "mean":   round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std":    round(float(s.std()), 4),
            "min":    round(float(s.min()), 4),
            "p25":    round(float(s.quantile(0.25)), 4),
            "p75":    round(float(s.quantile(0.75)), 4),
            "max":    round(float(s.max()), 4),
            "skewness":    skew,
            "kurtosis":    kurt,
            "normality":   normal_flag,
        }
        return json.dumps(result, indent=2)

    def _trend(self, p: dict) -> str:
        date_col  = p.get("date_col", "date")
        value_col = p["value_col"]
        freq      = p.get("freq", "ME")          # Month-End

        df = self.df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])

        ts = (
            df.set_index(date_col)[value_col]
            .resample(freq).sum()
            .reset_index()
        )
        ts.columns = ["period", value_col]

        if len(ts) >= 3:
            x   = np.arange(len(ts))
            y   = ts[value_col].values
            m, b = np.polyfit(x, y, 1)
            direction = "upward" if m > 0 else "downward"
            trend_str = f"{direction} trend (slope ≈ {round(m, 2)} per period)"
        else:
            trend_str = "Not enough periods for trend"

        ts["period"] = ts["period"].dt.strftime("%Y-%m")
        result = ts.to_dict(orient="records")
        return json.dumps({"trend": trend_str, "periods": result[:24]}, indent=2, default=str)

    def _top_n(self, p: dict) -> str:
        group_col = p["group_col"]
        value_col = p["value_col"]
        n         = p.get("n", 5)
        agg_func  = p.get("agg", "sum")

        result = (
            self.df.groupby(group_col)[value_col]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(n)
            .reset_index()
            .round(3)
        )
        result.columns = [group_col, f"{agg_func}_{value_col}"]
        return result.to_markdown(index=False)

    def _segment_perf(self, p: dict) -> str:
        seg_col   = p["segment_col"]
        value_col = p["value_col"]

        summary = (
            self.df.groupby(seg_col)[value_col]
            .agg(["sum", "mean", "count", "std"])
            .round(3)
            .reset_index()
        )
        summary.columns = [seg_col, "total", "avg", "count", "std_dev"]
        total = summary["total"].sum()
        summary["share_pct"] = (100 * summary["total"] / total).round(2)
        summary = summary.sort_values("total", ascending=False)
        return summary.to_markdown(index=False)

    def _correlation(self, p: dict) -> str:
        cols = p.get("columns")
        sub  = self.df[cols] if cols else self.df.select_dtypes(include="number")
        corr = sub.corr().round(4)

        # Highlight strong pairs
        pairs = []
        for i, c1 in enumerate(corr.columns):
            for c2 in corr.columns[i+1:]:
                v = corr.loc[c1, c2]
                if abs(v) >= 0.5:
                    pairs.append({"col1": c1, "col2": c2, "correlation": v,
                                  "strength": "strong" if abs(v) >= 0.7 else "moderate"})

        return json.dumps({
            "matrix": corr.to_dict(),
            "notable_pairs": pairs,
        }, indent=2)
