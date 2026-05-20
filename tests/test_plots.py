from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest

from factorlab.attribution import attribution
from factorlab.models import run_regression
from factorlab.plots import (
    COLOR_ASSET,
    COLOR_NEGATIVE,
    COLOR_POSITIVE,
    COLOR_TOTAL,
    apply_okabe_ito_defaults,
    plot_alpha_bars,
    plot_factor_heatmap,
    plot_residual_diagnostics,
    plot_rolling_exposures,
    plot_waterfall,
)
from factorlab.rolling import rolling_regression


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_result(synthetic_asset_returns, synthetic_factors_3):
    return run_regression(
        synthetic_asset_returns,
        synthetic_factors_3,
        cov_type="nonrobust",
        periods_per_year=12,
        model_name="Test",
    )


@pytest.fixture
def attribution_result(regression_result, synthetic_asset_returns, synthetic_factors_3):
    return attribution(
        regression_result,
        synthetic_asset_returns,
        synthetic_factors_3,
        periods_per_year=12,
    )


@pytest.fixture
def rolling_result(synthetic_asset_returns, synthetic_factors_3):
    return rolling_regression(
        synthetic_asset_returns,
        synthetic_factors_3,
        window=36,
    )


@pytest.fixture
def loadings_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mkt-RF": [1.10, 0.95, 1.20],
            "SMB": [0.30, -0.10, 0.50],
            "HML": [-0.20, 0.05, 0.40],
        },
        index=["AAA", "BBB", "CCC"],
    )


# ---------------------------------------------------------------------------
# plot_waterfall
# ---------------------------------------------------------------------------


class TestPlotWaterfall:
    def test_returns_figure(self, attribution_result):
        fig = plot_waterfall(attribution_result)
        assert isinstance(fig, go.Figure)

    def test_has_waterfall_trace(self, attribution_result):
        fig = plot_waterfall(attribution_result)
        assert len(fig.data) >= 1
        assert isinstance(fig.data[0], go.Waterfall)

    def test_okabe_ito_marker_colors(self, attribution_result):
        fig = plot_waterfall(attribution_result)
        tr = fig.data[0]
        assert tr.increasing.marker.color == COLOR_POSITIVE == "#009E73"
        assert tr.decreasing.marker.color == COLOR_NEGATIVE == "#D55E00"
        assert tr.totals.marker.color == COLOR_TOTAL == "#56B4E9"

    def test_layout_defaults(self, attribution_result):
        fig = plot_waterfall(attribution_result)
        assert fig.layout.template.layout.plot_bgcolor is not None
        assert fig.layout.showlegend is False
        assert fig.layout.title.text is None

    def test_title_propagates(self, attribution_result):
        fig = plot_waterfall(attribution_result, title="Hello")
        assert fig.layout.title.text == "Hello"

    def test_total_bar_present(self, attribution_result):
        fig = plot_waterfall(attribution_result)
        labels = list(fig.data[0].x)
        measures = list(fig.data[0].measure)
        assert "Total" in labels
        assert "total" in measures

    def test_alpha_stars_annotation_when_significant(
        self, attribution_result, monkeypatch
    ):
        # Force a highly significant alpha to trigger the star annotation path.
        object.__setattr__(attribution_result, "alpha_pvalue", 0.001)
        fig = plot_waterfall(attribution_result)
        ann_texts = [a.text for a in fig.layout.annotations]
        assert any("*" in (t or "") for t in ann_texts)

    def test_no_stars_when_pvalue_is_none(self, attribution_result):
        object.__setattr__(attribution_result, "alpha_pvalue", None)
        fig = plot_waterfall(attribution_result)
        # No stars annotation should be added (subplot titles may still exist
        # in other plots, but waterfall has none by default).
        star_anns = [
            a for a in fig.layout.annotations if a.text and set(a.text) <= {"*"}
        ]
        assert star_anns == []


# ---------------------------------------------------------------------------
# plot_rolling_exposures
# ---------------------------------------------------------------------------


class TestPlotRollingExposures:
    def test_returns_figure(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result)
        assert isinstance(fig, go.Figure)

    def test_factors_none_auto_derives_all_columns(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result)
        # ``params`` has K = len(factors) + 1 (intercept) columns.
        k = rolling_result.params.shape[1]
        # 3 traces per row (upper-edge, lower-edge band, line).
        assert len(fig.data) == 3 * k

    def test_three_traces_per_factor(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, factors=["Mkt-RF"])
        # Exactly one factor row -> 3 scatter traces.
        assert len(fig.data) == 3
        for tr in fig.data:
            assert isinstance(tr, go.Scatter)

    def test_line_uses_asset_color(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, factors=["Mkt-RF"])
        # Third trace is the rolling beta line.
        assert fig.data[2].line.color == COLOR_ASSET == "#0072B2"

    def test_band_fill_present(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, factors=["Mkt-RF"])
        assert fig.data[1].fill == "tonexty"
        assert "rgba" in fig.data[1].fillcolor

    def test_template_and_title(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, title="Rolling")
        assert fig.layout.title.text == "Rolling"
        # plotly_white template registers a non-empty layout template.
        assert fig.layout.template is not None

    def test_explicit_factor_subset(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, factors=["Mkt-RF", "SMB"])
        assert len(fig.data) == 6  # 2 factors * 3 traces

    def test_const_renamed_to_alpha(self, rolling_result):
        fig = plot_rolling_exposures(rolling_result, factors=["const"])
        subplot_titles = [a.text for a in fig.layout.annotations]
        assert "Alpha" in subplot_titles


# ---------------------------------------------------------------------------
# plot_factor_heatmap
# ---------------------------------------------------------------------------


class TestPlotFactorHeatmap:
    def test_returns_figure(self, loadings_frame):
        fig = plot_factor_heatmap(loadings_frame)
        assert isinstance(fig, go.Figure)

    def test_single_heatmap_trace(self, loadings_frame):
        fig = plot_factor_heatmap(loadings_frame)
        assert len(fig.data) == 1
        assert isinstance(fig.data[0], go.Heatmap)

    def test_zmid_centered_and_diverging(self, loadings_frame):
        fig = plot_factor_heatmap(loadings_frame)
        assert fig.data[0].zmid == 0.0
        # Colorscale stored as a tuple of (stop, color) pairs by Plotly.
        cs = fig.data[0].colorscale
        assert cs is not None and len(cs) > 0

    def test_axes_labels_and_template(self, loadings_frame):
        fig = plot_factor_heatmap(loadings_frame, title="Loadings")
        assert fig.layout.title.text == "Loadings"
        assert fig.layout.xaxis.title.text == "Factor"
        assert fig.layout.yaxis.title.text == "Asset"

    def test_axes_and_index_passed_through(self, loadings_frame):
        fig = plot_factor_heatmap(loadings_frame)
        assert list(fig.data[0].x) == list(loadings_frame.columns)
        assert list(fig.data[0].y) == list(loadings_frame.index)

    def test_non_dataframe_raises(self):
        with pytest.raises(TypeError):
            plot_factor_heatmap(np.array([[1.0, 2.0]]))
        with pytest.raises(TypeError):
            plot_factor_heatmap([[1.0, 2.0]])

    def test_nan_text_is_blank(self):
        df = pd.DataFrame({"F1": [1.0, np.nan], "F2": [-0.5, 0.25]}, index=["A", "B"])
        fig = plot_factor_heatmap(df)
        # Flatten the 2-D text array.
        flat = np.asarray(fig.data[0].text).ravel().tolist()
        assert "" in flat


# ---------------------------------------------------------------------------
# plot_alpha_bars
# ---------------------------------------------------------------------------


class TestPlotAlphaBars:
    def test_returns_figure(self):
        s = pd.Series([0.01, -0.02, 0.03], index=["A", "B", "C"])
        fig = plot_alpha_bars(s)
        assert isinstance(fig, go.Figure)

    def test_pvalues_none_branch(self):
        s = pd.Series([0.01, -0.02], index=["A", "B"])
        fig = plot_alpha_bars(s)
        texts = list(fig.data[0].text)
        # No significance stars when pvalues is None.
        for t in texts:
            assert "*" not in t

    def test_with_pvalues_adds_stars(self):
        s = pd.Series([0.02, -0.01], index=["A", "B"])
        p = pd.Series([0.001, 0.5], index=["A", "B"])
        fig = plot_alpha_bars(s, pvalues=p)
        texts = list(fig.data[0].text)
        assert texts[0].endswith("***")
        assert "*" not in texts[1]

    def test_color_by_sign(self):
        s = pd.Series([0.01, -0.02, 0.0], index=["A", "B", "C"])
        fig = plot_alpha_bars(s)
        colors = list(fig.data[0].marker.color)
        assert colors[0] == COLOR_POSITIVE
        assert colors[1] == COLOR_NEGATIVE
        # 0.0 takes the positive (>=) branch.
        assert colors[2] == COLOR_POSITIVE

    def test_template_and_layout(self):
        s = pd.Series([0.01], index=["A"])
        fig = plot_alpha_bars(s, title="Alphas")
        assert fig.layout.title.text == "Alphas"
        assert fig.layout.showlegend is False
        assert fig.layout.xaxis.tickformat == ".1%"

    def test_horizontal_orientation(self):
        s = pd.Series([0.01, 0.02], index=["A", "B"])
        fig = plot_alpha_bars(s)
        assert fig.data[0].orientation == "h"

    def test_non_series_raises(self):
        with pytest.raises(TypeError):
            plot_alpha_bars([0.01, -0.02])
        with pytest.raises(TypeError):
            plot_alpha_bars(np.array([0.01, -0.02]))


# ---------------------------------------------------------------------------
# plot_residual_diagnostics
# ---------------------------------------------------------------------------


class TestPlotResidualDiagnostics:
    def test_returns_figure(self, regression_result):
        fig = plot_residual_diagnostics(regression_result)
        assert isinstance(fig, go.Figure)

    def test_four_subplots_present(self, regression_result):
        fig = plot_residual_diagnostics(regression_result)
        # 2x2 grid -> axes x1..x4 and y1..y4 in the layout.
        for i in range(1, 5):
            assert hasattr(fig.layout, f"xaxis{i if i > 1 else ''}")
            assert hasattr(fig.layout, f"yaxis{i if i > 1 else ''}")
        # Subplot titles annotation array has 4 entries.
        titles = [a.text for a in fig.layout.annotations[:4]]
        assert "Residuals over time" in titles
        assert "Residual histogram" in titles
        assert "Q-Q plot vs Normal" in titles
        assert any("ACF" in t for t in titles)

    def test_has_histogram_trace(self, regression_result):
        fig = plot_residual_diagnostics(regression_result)
        kinds = {type(tr).__name__ for tr in fig.data}
        assert "Histogram" in kinds
        assert "Bar" in kinds  # ACF lags
        assert "Scatter" in kinds  # time series + Q-Q + normal overlay

    def test_title_and_template(self, regression_result):
        fig = plot_residual_diagnostics(regression_result, title="Diag")
        assert fig.layout.title.text == "Diag"
        assert fig.layout.showlegend is False

    def test_handles_short_series(self):
        # Two-point residuals: triggers n>1 Q-Q branch but skips ACF (n>2).
        class _Stub:
            residuals = pd.Series(
                [0.001, -0.002],
                index=pd.date_range("2024-01-31", periods=2, freq="ME"),
            )

        fig = plot_residual_diagnostics(_Stub())
        assert isinstance(fig, go.Figure)

    def test_handles_empty_residuals(self):
        class _Stub:
            residuals = pd.Series([], dtype=float)

        fig = plot_residual_diagnostics(_Stub())
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# apply_okabe_ito_defaults
# ---------------------------------------------------------------------------


class TestApplyOkabeItoDefaults:
    def test_sets_color_discrete_sequence(self):
        apply_okabe_ito_defaults()
        assert px.defaults.color_discrete_sequence[0] == "#0072B2"
        assert px.defaults.template == "plotly_white"

    def test_idempotent(self):
        apply_okabe_ito_defaults()
        apply_okabe_ito_defaults()
        assert px.defaults.color_discrete_sequence[0] == "#0072B2"
