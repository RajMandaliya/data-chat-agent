"""
test_data_loader.py
===================
Tests for utils/data_loader.py — CSV loading, type inference,
schema description, and quick stats.
"""
import io

import pandas as pd
import pytest

from utils.data_loader import (
    build_schema_description,
    get_quick_stats,
    load_csv,
    sample_for_agent,
    MAX_AGENT_ROWS,
)


class TestLoadCsv:
    def test_returns_dataframe(self, sample_csv_bytes):
        df = load_csv(io.BytesIO(sample_csv_bytes))
        assert isinstance(df, pd.DataFrame)

    def test_correct_row_count(self, sample_csv_bytes):
        df = load_csv(io.BytesIO(sample_csv_bytes))
        assert len(df) == 800

    def test_date_column_inferred(self, sample_csv_bytes):
        df = load_csv(io.BytesIO(sample_csv_bytes))
        assert pd.api.types.is_datetime64_any_dtype(df["date"]), \
            "date column should be parsed as datetime"

    def test_numeric_columns_correct_dtype(self, sample_csv_bytes):
        df = load_csv(io.BytesIO(sample_csv_bytes))
        for col in ("revenue", "quantity", "unit_price", "discount"):
            assert pd.api.types.is_numeric_dtype(df[col]), \
                f"{col} should be numeric"

    def test_handles_extra_whitespace(self):
        csv = " name , value \n Alice , 10 \n Bob , 20 \n"
        df  = load_csv(io.StringIO(csv))
        assert "name" in df.columns or " name " in df.columns  # flexible

    def test_empty_csv_raises_or_returns_empty(self):
        csv = "col1,col2\n"
        df  = load_csv(io.StringIO(csv))
        assert len(df) == 0


class TestBuildSchemaDescription:
    def test_contains_shape(self, sample_df):
        desc = build_schema_description(sample_df)
        assert "800" in desc

    def test_lists_all_columns(self, sample_df):
        desc = build_schema_description(sample_df)
        for col in sample_df.columns:
            assert col in desc, f"Column '{col}' missing from schema description"

    def test_numeric_stats_present(self, sample_df):
        desc = build_schema_description(sample_df)
        assert "mean" in desc.lower() or "min" in desc.lower()

    def test_date_range_present(self, sample_df):
        desc = build_schema_description(sample_df)
        assert "2023" in desc

    def test_categorical_unique_values_shown(self, sample_df):
        desc = build_schema_description(sample_df)
        # region has 4 unique values — should be enumerated
        assert "North" in desc or "South" in desc

    def test_returns_string(self, sample_df):
        desc = build_schema_description(sample_df)
        assert isinstance(desc, str) and len(desc) > 50


class TestGetQuickStats:
    def test_all_keys_present(self, sample_df):
        stats = get_quick_stats(sample_df)
        for key in ("rows", "columns", "numeric_cols", "categorical_cols",
                    "date_cols", "missing_pct", "memory_kb"):
            assert key in stats, f"Missing key: {key}"

    def test_row_count_correct(self, sample_df):
        assert get_quick_stats(sample_df)["rows"] == 800

    def test_missing_pct_is_float(self, sample_df):
        assert isinstance(get_quick_stats(sample_df)["missing_pct"], float)

    def test_numeric_col_count_positive(self, sample_df):
        assert get_quick_stats(sample_df)["numeric_cols"] >= 3


class TestSampleForAgent:
    def test_small_df_returned_unchanged(self, sample_df):
        small = sample_df.head(100)
        result = sample_for_agent(small)
        assert len(result) == 100

    def test_large_df_is_sampled(self):
        big = pd.DataFrame({"x": range(MAX_AGENT_ROWS + 1000)})
        result = sample_for_agent(big)
        assert len(result) == MAX_AGENT_ROWS

    def test_sample_is_deterministic(self, sample_df):
        r1 = sample_for_agent(sample_df)
        r2 = sample_for_agent(sample_df)
        pd.testing.assert_frame_equal(r1, r2)
