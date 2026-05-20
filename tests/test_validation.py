from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab._validation import (
    align_inner,
    ensure_dataframe,
    ensure_series,
    validate_cov_type,
    validate_min_obs,
)

# ---------------------------------------------------------------------------
# ensure_series
# ---------------------------------------------------------------------------


class TestEnsureSeries:
    def test_series_passthrough_preserves_identity(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0], name="r")
        out = ensure_series(s)
        assert out is s
        pd.testing.assert_series_equal(out, s)

    def test_dataframe_single_column_is_coerced(self) -> None:
        df = pd.DataFrame({"r": [0.1, 0.2, 0.3]})
        out = ensure_series(df)
        assert isinstance(out, pd.Series)
        assert list(out.values) == [0.1, 0.2, 0.3]

    def test_dataframe_multiple_columns_raises_typeerror(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        with pytest.raises(TypeError, match="1-dimensional"):
            ensure_series(df, name="ret")

    def test_ndarray_1d_is_coerced(self) -> None:
        out = ensure_series(np.array([1.0, 2.0, 3.0]))
        assert isinstance(out, pd.Series)
        assert list(out.values) == [1.0, 2.0, 3.0]

    def test_ndarray_2d_raises_typeerror(self) -> None:
        with pytest.raises(TypeError, match="1-dimensional"):
            ensure_series(np.zeros((3, 2)), name="ret")

    def test_list_is_coerced(self) -> None:
        out = ensure_series([0.5, 0.6, 0.7])
        assert isinstance(out, pd.Series)
        assert list(out.values) == [0.5, 0.6, 0.7]

    def test_empty_series_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            ensure_series(pd.Series([], dtype=float), name="ret")

    def test_nan_is_preserved_not_rejected(self) -> None:
        # New policy (round-3 audit fix): NaN is preserved so callers can
        # pass prices.pct_change() directly; align_inner drops the rows.
        s = ensure_series(pd.Series([1.0, np.nan, 3.0]))
        assert s.isna().any()
        assert len(s) == 3

    def test_inf_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match=r"\+inf/-inf"):
            ensure_series(pd.Series([1.0, np.inf, 3.0]))

    def test_default_name_used_in_error(self) -> None:
        with pytest.raises(ValueError, match="returns is empty"):
            ensure_series(pd.Series([], dtype=float))


# ---------------------------------------------------------------------------
# ensure_dataframe
# ---------------------------------------------------------------------------


class TestEnsureDataframe:
    def test_dataframe_passthrough(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        out = ensure_dataframe(df)
        assert out is df

    def test_series_is_coerced_to_one_column_dataframe(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0], name="x")
        out = ensure_dataframe(s)
        assert isinstance(out, pd.DataFrame)
        assert out.shape == (3, 1)

    def test_ndarray_2d_is_coerced(self) -> None:
        arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = ensure_dataframe(arr)
        assert isinstance(out, pd.DataFrame)
        assert out.shape == (3, 2)

    def test_ndarray_1d_raises_typeerror(self) -> None:
        with pytest.raises(TypeError, match="2-dimensional"):
            ensure_dataframe(np.array([1.0, 2.0, 3.0]), name="X")

    def test_empty_dataframe_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            ensure_dataframe(pd.DataFrame({"a": []}), name="X")

    def test_zero_column_dataframe_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            ensure_dataframe(pd.DataFrame(index=[0, 1, 2]))

    def test_nan_is_preserved_not_rejected(self) -> None:
        # Mirrors ensure_series: NaN is allowed and dropped later by align_inner.
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [3.0, 4.0]})
        out = ensure_dataframe(df)
        assert out.isna().any().any()

    def test_inf_raises_valueerror(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.inf], "b": [3.0, 4.0]})
        with pytest.raises(ValueError, match=r"\+inf/-inf"):
            ensure_dataframe(df)


# ---------------------------------------------------------------------------
# align_inner
# ---------------------------------------------------------------------------


class TestAlignInner:
    def test_happy_path_returns_aligned_pair(self) -> None:
        idx = pd.date_range("2024-01-31", periods=5, freq="ME")
        y = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=idx)
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=idx)
        y_out, X_out = align_inner(y, X)
        assert len(y_out) == 5
        assert len(X_out) == 5
        pd.testing.assert_index_equal(y_out.index, X_out.index)

    def test_partial_overlap_intersection(self) -> None:
        idx_y = pd.date_range("2024-01-31", periods=5, freq="ME")
        idx_x = pd.date_range("2024-03-31", periods=5, freq="ME")
        y = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=idx_y)
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=idx_x)
        y_out, _X_out = align_inner(y, X)
        assert len(y_out) == 3

    def test_no_overlap_raises_valueerror(self) -> None:
        idx_y = pd.date_range("2020-01-31", periods=3, freq="ME")
        idx_x = pd.date_range("2024-01-31", periods=3, freq="ME")
        y = pd.Series([0.01, 0.02, 0.03], index=idx_y)
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3]}, index=idx_x)
        with pytest.raises(ValueError, match="no overlapping"):
            align_inner(y, X)

    def test_all_nan_after_intersection_raises_valueerror(self) -> None:
        idx = pd.date_range("2024-01-31", periods=3, freq="ME")
        y = pd.Series([np.nan, np.nan, np.nan], index=idx)
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3]}, index=idx)
        with pytest.raises(ValueError, match="no observations remain"):
            align_inner(y, X)

    def test_drops_nan_rows_but_keeps_others(self) -> None:
        idx = pd.date_range("2024-01-31", periods=4, freq="ME")
        y = pd.Series([0.01, np.nan, 0.03, 0.04], index=idx)
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4]}, index=idx)
        y_out, _X_out = align_inner(y, X)
        assert len(y_out) == 3
        assert not y_out.isna().any()


# ---------------------------------------------------------------------------
# validate_min_obs
# ---------------------------------------------------------------------------


class TestValidateMinObs:
    def test_happy_path_no_raise(self) -> None:
        validate_min_obs(pd.Series([1.0, 2.0, 3.0, 4.0]), min_obs=3)

    def test_exact_min_passes(self) -> None:
        validate_min_obs(pd.Series([1.0, 2.0, 3.0]), min_obs=3)

    def test_too_few_raises_with_metric_name(self) -> None:
        with pytest.raises(ValueError, match="sharpe"):
            validate_min_obs(pd.Series([1.0, 2.0]), min_obs=5, metric="sharpe")

    def test_default_metric_appears_in_message(self) -> None:
        with pytest.raises(ValueError, match="regression"):
            validate_min_obs(pd.Series([1.0]), min_obs=10)


# ---------------------------------------------------------------------------
# validate_cov_type
# ---------------------------------------------------------------------------


class TestValidateCovType:
    @pytest.mark.parametrize("name", ["HAC", "HC0", "HC1", "HC2", "HC3"])
    def test_uppercase_returns_uppercase(self, name: str) -> None:
        assert validate_cov_type(name) == name

    @pytest.mark.parametrize("name", ["hac", "hc0", "hc1", "hc2", "hc3"])
    def test_lowercase_returns_uppercase(self, name: str) -> None:
        assert validate_cov_type(name) == name.upper()

    def test_nonrobust_lowercase_returns_lowercase(self) -> None:
        assert validate_cov_type("nonrobust") == "nonrobust"

    def test_nonrobust_uppercase_returns_lowercase(self) -> None:
        assert validate_cov_type("NONROBUST") == "nonrobust"

    def test_nonrobust_mixed_case_returns_lowercase(self) -> None:
        assert validate_cov_type("NonRobust") == "nonrobust"

    def test_invalid_string_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="cov_type must be one of"):
            validate_cov_type("HC4")

    def test_non_string_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="must be a string"):
            validate_cov_type(123)  # type: ignore[arg-type]

    def test_none_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="must be a string"):
            validate_cov_type(None)  # type: ignore[arg-type]
