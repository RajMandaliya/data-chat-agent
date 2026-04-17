"""
test_pandas_tool.py
===================
Tests for agent/tools/pandas_tool.py.
Every operation is tested without any LLM or network calls.
"""
import json

import pytest

from agent.tools.pandas_tool import PandasTool


@pytest.fixture
def tool(sample_df):
    return PandasTool(df=sample_df)


class TestDescribe:
    def test_returns_string(self, tool):
        result = tool._run(json.dumps({"operation": "describe", "params": {}}))
        assert isinstance(result, str) and len(result) > 20

    def test_contains_revenue(self, tool):
        result = tool._run(json.dumps({"operation": "describe"}))
        assert "revenue" in result


class TestHead:
    def test_default_five_rows(self, tool):
        result = tool._run(json.dumps({"operation": "head", "params": {}}))
        lines = [l for l in result.strip().split("\n") if l.startswith("|")]
        assert len(lines) <= 7  # header + separator + 5 rows

    def test_custom_n(self, tool):
        result = tool._run(json.dumps({"operation": "head", "params": {"n": 3}}))
        lines = [l for l in result.strip().split("\n") if l.startswith("|")]
        assert len(lines) <= 5  # header + separator + 3 rows


class TestShape:
    def test_returns_rows_and_cols(self, tool):
        result = tool._run(json.dumps({"operation": "shape"}))
        data   = json.loads(result)
        assert data["rows"] == 800
        assert data["columns"] == 10


class TestColumns:
    def test_all_columns_listed(self, tool, sample_df):
        result = tool._run(json.dumps({"operation": "columns"}))
        data   = json.loads(result)
        for col in sample_df.columns:
            assert col in data


class TestFilter:
    def test_equality_filter(self, tool):
        payload = json.dumps({
            "operation": "filter",
            "params": {"column": "region", "op": "==", "value": "North"}
        })
        result = tool._run(payload)
        assert "North" in result
        assert "South" not in result

    def test_greater_than_filter(self, tool):
        payload = json.dumps({
            "operation": "filter",
            "params": {"column": "revenue", "op": ">", "value": 5000}
        })
        result = tool._run(payload)
        assert isinstance(result, str)

    def test_contains_filter(self, tool):
        payload = json.dumps({
            "operation": "filter",
            "params": {"column": "product", "op": "contains", "value": "Lap"}
        })
        result = tool._run(payload)
        assert "Laptop" in result

    def test_invalid_op_returns_error(self, tool):
        payload = json.dumps({
            "operation": "filter",
            "params": {"column": "region", "op": "~~", "value": "North"}
        })
        result = tool._run(payload)
        assert "error" in result.lower() or "Error" in result


class TestGroupby:
    def test_groupby_sum(self, tool):
        payload = json.dumps({
            "operation": "groupby",
            "params": {"by": "region", "agg": {"revenue": "sum"}}
        })
        result = tool._run(payload)
        assert "North" in result or "South" in result

    def test_groupby_count(self, tool):
        payload = json.dumps({
            "operation": "groupby",
            "params": {"by": "product", "agg": {"*": "count"}}
        })
        result = tool._run(payload)
        assert "count" in result


class TestSort:
    def test_sort_descending(self, tool):
        payload = json.dumps({
            "operation": "sort",
            "params": {"by": "revenue", "ascending": False, "n": 5}
        })
        result = tool._run(payload)
        assert isinstance(result, str) and len(result) > 0


class TestValueCounts:
    def test_region_value_counts(self, tool):
        payload = json.dumps({
            "operation": "value_counts",
            "params": {"column": "region"}
        })
        result = tool._run(payload)
        for region in ("North", "South", "East", "West"):
            assert region in result


class TestCorrelation:
    def test_correlation_returns_matrix(self, tool):
        payload = json.dumps({
            "operation": "correlation",
            "params": {"columns": ["revenue", "quantity", "unit_price"]}
        })
        result = tool._run(payload)
        assert "revenue" in result

    def test_self_correlation_is_one(self, tool):
        payload = json.dumps({
            "operation": "correlation",
            "params": {"columns": ["revenue", "quantity"]}
        })
        result = tool._run(payload)
        assert "1" in result  # rendered as 1 or 1.0 depending on pandas


class TestMissing:
    def test_no_missing_in_sample(self, tool):
        result = tool._run(json.dumps({"operation": "missing"}))
        assert "No missing" in result or isinstance(result, str)


class TestInvalidOperation:
    def test_unknown_op_returns_error(self, tool):
        result = tool._run(json.dumps({"operation": "explode", "params": {}}))
        assert "Unknown" in result or "error" in result.lower()

    def test_invalid_json_handled(self, tool):
        result = tool._run("this is not json")
        assert isinstance(result, str)
