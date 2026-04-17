"""
test_stats_tool.py
==================
Tests for agent/tools/stats_tool.py.
"""
import json

import pytest

from agent.tools.stats_tool import StatsTool


@pytest.fixture
def tool(sample_df):
    return StatsTool(df=sample_df)


class TestOutliers:
    def test_iqr_returns_json(self, tool):
        payload = json.dumps({"analysis": "outliers", "column": "revenue", "method": "iqr"})
        result  = json.loads(tool._run(payload))
        assert "outlier_count" in result
        assert "lower_bound" in result
        assert "upper_bound" in result

    def test_zscore_method(self, tool):
        payload = json.dumps({"analysis": "outliers", "column": "revenue", "method": "zscore"})
        result  = json.loads(tool._run(payload))
        assert result["method"] == "zscore"

    def test_outlier_count_non_negative(self, tool):
        payload = json.dumps({"analysis": "outliers", "column": "quantity"})
        result  = json.loads(tool._run(payload))
        assert result["outlier_count"] >= 0

    def test_bounds_are_ordered(self, tool):
        payload = json.dumps({"analysis": "outliers", "column": "revenue"})
        result  = json.loads(tool._run(payload))
        assert result["lower_bound"] < result["upper_bound"]

    def test_invalid_method_returns_error(self, tool):
        payload = json.dumps({"analysis": "outliers", "column": "revenue", "method": "magic"})
        result  = tool._run(payload)
        assert "Unknown" in result or "error" in result.lower()


class TestDistribution:
    def test_returns_all_stats(self, tool):
        payload = json.dumps({"analysis": "distribution", "column": "revenue"})
        result  = json.loads(tool._run(payload))
        for key in ("mean", "median", "std", "min", "max", "p25", "p75"):
            assert key in result, f"Missing stat: {key}"

    def test_mean_is_positive(self, tool):
        payload = json.dumps({"analysis": "distribution", "column": "revenue"})
        result  = json.loads(tool._run(payload))
        assert result["mean"] > 0

    def test_min_lte_median_lte_max(self, tool):
        payload = json.dumps({"analysis": "distribution", "column": "revenue"})
        r = json.loads(tool._run(payload))
        assert r["min"] <= r["median"] <= r["max"]


class TestTrend:
    def test_returns_trend_string(self, tool):
        payload = json.dumps({"analysis": "trend", "date_col": "date", "value_col": "revenue"})
        result  = json.loads(tool._run(payload))
        assert "trend" in result
        assert "upward" in result["trend"] or "downward" in result["trend"]

    def test_periods_list_not_empty(self, tool):
        payload = json.dumps({"analysis": "trend", "date_col": "date", "value_col": "revenue"})
        result  = json.loads(tool._run(payload))
        assert len(result["periods"]) > 0

    def test_period_has_value(self, tool):
        payload = json.dumps({"analysis": "trend", "date_col": "date", "value_col": "revenue"})
        result  = json.loads(tool._run(payload))
        first   = result["periods"][0]
        assert "revenue" in first


class TestTopN:
    def test_returns_n_rows(self, tool):
        payload = json.dumps({
            "analysis": "top_n",
            "group_col": "sales_rep",
            "value_col": "revenue",
            "n": 3
        })
        result = tool._run(payload)
        data_rows = [l for l in result.split("\n") if l.startswith("|") and "---" not in l]
        assert len(data_rows) == 4  # header + 3 data rows

    def test_contains_sales_reps(self, tool):
        payload = json.dumps({
            "analysis": "top_n",
            "group_col": "sales_rep",
            "value_col": "revenue",
            "n": 4
        })
        result = tool._run(payload)
        assert any(name in result for name in ("Alice", "Bob", "Carlos", "Diana"))


class TestSegmentPerf:
    def test_contains_all_regions(self, tool):
        payload = json.dumps({
            "analysis": "segment_perf",
            "segment_col": "region",
            "value_col": "revenue"
        })
        result = tool._run(payload)
        for region in ("North", "South", "East", "West"):
            assert region in result

    def test_contains_share_pct(self, tool):
        payload = json.dumps({
            "analysis": "segment_perf",
            "segment_col": "region",
            "value_col": "revenue"
        })
        result = tool._run(payload)
        assert "share_pct" in result


class TestCorrelation:
    def test_returns_matrix_and_pairs(self, tool):
        payload = json.dumps({
            "analysis": "correlation",
            "columns": ["revenue", "quantity", "unit_price"]
        })
        result = json.loads(tool._run(payload))
        assert "matrix" in result
        assert "notable_pairs" in result

    def test_self_correlation_is_one(self, tool):
        payload = json.dumps({
            "analysis": "correlation",
            "columns": ["revenue", "quantity"]
        })
        result = json.loads(tool._run(payload))
        assert result["matrix"]["revenue"]["revenue"] == 1.0


class TestUnknownAnalysis:
    def test_unknown_returns_error(self, tool):
        payload = json.dumps({"analysis": "magic_insights"})
        result  = tool._run(payload)
        assert "Unknown" in result or "error" in result.lower()
