"""Plotly visualizations.

Includes the return-attribution waterfall, rolling factor exposures with
confidence bands, and the factor-loading heatmap. Uses the Okabe-Ito
palette for colorblind-safe rendering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from factorlab._constants import OKABE_ITO_PALETTE

if TYPE_CHECKING:
    from factorlab.attribution import AttributionResult
    from factorlab.models import RegressionResult
    from factorlab.rolling import RollingResult


__all__ = [
    "COLOR_ASSET",
    "COLOR_NEGATIVE",
    "COLOR_POSITIVE",
    "COLOR_REFERENCE",
    "COLOR_TOTAL",
    "apply_okabe_ito_defaults",
    "plot_alpha_bars",
    "plot_factor_heatmap",
    "plot_residual_diagnostics",
    "plot_rolling_exposures",
    "plot_waterfall",
]


COLOR_POSITIVE: str = "#009E73"  # bluish-green
COLOR_NEGATIVE: str = "#D55E00"  # vermilion
COLOR_TOTAL: str = "#56B4E9"  # sky-blue
COLOR_ASSET: str = "#0072B2"  # blue
COLOR_REFERENCE: str = "#E69F00"  # orange

_BAND_FILL: str = "rgba(0,114,178,0.15)"
_GREY_DASH: str = "#999999"


def _significance_stars(pvalue: float | None) -> str:
    """Return conventional significance stars for a p-value."""
    if pvalue is None:
        return ""
    try:
        p = float(pvalue)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def apply_okabe_ito_defaults() -> None:
    """Set Plotly Express defaults to the Okabe-Ito palette and a white theme.

    Mutates ``plotly.express.defaults`` so that any subsequent Plotly Express
    figures use a colorblind-safe categorical sequence and the
    ``"plotly_white"`` template. Safe to call multiple times.

    Returns:
        None.
    """
    import plotly.express as px

    px.defaults.color_discrete_sequence = list(OKABE_ITO_PALETTE)
    px.defaults.template = "plotly_white"


def plot_waterfall(
    attribution_result: AttributionResult,
    title: str | None = None,
) -> go.Figure:
    """Build a Plotly waterfall chart from an :class:`AttributionResult`.

    The first bar (``RF``) is the absolute anchor, factor and ``Alpha`` bars
    are relative contributions, and ``Total`` is the closing arithmetic
    annualised total. Positive bars are bluish-green (``#009E73``), negative
    bars are vermilion (``#D55E00``), and the total bar is sky-blue
    (``#56B4E9``). Significance stars are appended to the ``Alpha`` bar text.

    Args:
        attribution_result: A fitted :class:`AttributionResult`.
        title: Optional figure title.

    Returns:
        Plotly :class:`~plotly.graph_objects.Figure` with one
        :class:`~plotly.graph_objects.Waterfall` trace, y-axis formatted as
        a one-decimal percentage and the legend hidden.
    """
    frame = attribution_result.waterfall_frame()

    labels = list(frame["label"])
    values = [float(v) for v in frame["value"]]
    measures = list(frame["measure"])
    texts = list(frame["text"])

    fig = go.Figure(
        go.Waterfall(
            name="attribution",
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            connector={"line": {"color": _GREY_DASH}},
            increasing={"marker": {"color": COLOR_POSITIVE}},
            decreasing={"marker": {"color": COLOR_NEGATIVE}},
            totals={"marker": {"color": COLOR_TOTAL}},
        )
    )

    # Annotate the alpha bar with significance stars (if any).
    stars = _significance_stars(attribution_result.alpha_pvalue)
    if stars and "Alpha" in labels:
        idx = labels.index("Alpha")
        fig.add_annotation(
            x=labels[idx],
            y=values[idx],
            text=stars,
            showarrow=False,
            yshift=18,
            font={"size": 14, "color": COLOR_NEGATIVE if values[idx] < 0 else COLOR_POSITIVE},
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        yaxis_tickformat=".1%",
        showlegend=False,
        margin={"l": 40, "r": 20, "t": 50 if title else 20, "b": 40},
    )
    return fig


def plot_rolling_exposures(
    rolling_result: RollingResult,
    factors: list[str] | None = None,
    title: str | None = None,
) -> go.Figure:
    """Plot rolling factor exposures as stacked subplots with confidence bands.

    Each row is a single factor. The rolling beta line is drawn in
    ``#0072B2`` with a shaded +/- 1.96 SE band, a horizontal zero in grey
    dashed, and the full-sample beta in ``#E69F00`` dashed for reference.
    When ``factors`` is ``None`` every regressor is plotted, with the
    intercept shown first under the label ``"Alpha"``.

    Args:
        rolling_result: A fitted :class:`RollingResult`.
        factors: Optional explicit list of factor column names from
            ``rolling_result.params`` to plot. ``None`` plots every
            regressor (intercept first, labelled ``"Alpha"``).
        title: Optional overall figure title.

    Returns:
        Plotly :class:`~plotly.graph_objects.Figure` of stacked subplots,
        one row per factor, sharing the x-axis and a ``"plotly_white"``
        template.
    """
    params = rolling_result.params
    bse = rolling_result.bse
    full_betas = rolling_result.full_sample_betas

    if factors is None:
        cols: list[str] = list(params.columns)
    else:
        cols = list(factors)

    titles: list[str] = ["Alpha" if c == "const" else c for c in cols]
    K = len(cols)
    fig = make_subplots(
        rows=K,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=titles,
    )

    z = 1.96
    for row, col in enumerate(cols, start=1):
        beta = params[col]
        se = bse[col]
        upper = beta + z * se
        lower = beta - z * se

        # Upper edge (transparent line) -- needed for the band fill below.
        fig.add_trace(
            go.Scatter(
                x=upper.index,
                y=upper.to_numpy(),
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
                name=f"{col} upper",
            ),
            row=row,
            col=1,
        )
        # Lower edge filled to the trace above to form the band.
        fig.add_trace(
            go.Scatter(
                x=lower.index,
                y=lower.to_numpy(),
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_BAND_FILL,
                hoverinfo="skip",
                showlegend=False,
                name=f"{col} lower",
            ),
            row=row,
            col=1,
        )
        # Rolling estimate line.
        fig.add_trace(
            go.Scatter(
                x=beta.index,
                y=beta.to_numpy(),
                mode="lines",
                line={"color": COLOR_ASSET, "width": 2},
                showlegend=False,
                name=col,
                hovertemplate=f"{col}: %{{y:.3f}}<extra></extra>",
            ),
            row=row,
            col=1,
        )

        x0 = beta.index.min()
        x1 = beta.index.max()

        # Zero reference line.
        fig.add_shape(
            type="line",
            x0=x0,
            x1=x1,
            y0=0.0,
            y1=0.0,
            line={"color": _GREY_DASH, "width": 1, "dash": "dash"},
            xref=f"x{row if row > 1 else ''}",
            yref=f"y{row if row > 1 else ''}",
        )

        # Full-sample reference beta.
        if col in full_betas.index:
            ref = float(full_betas[col])
            fig.add_shape(
                type="line",
                x0=x0,
                x1=x1,
                y0=ref,
                y1=ref,
                line={"color": COLOR_REFERENCE, "width": 1.5, "dash": "dash"},
                xref=f"x{row if row > 1 else ''}",
                yref=f"y{row if row > 1 else ''}",
            )

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=180 * K,
        showlegend=False,
        hovermode="x unified",
        margin={"l": 50, "r": 20, "t": 60 if title else 30, "b": 40},
    )
    return fig


def plot_factor_heatmap(
    loadings: pd.DataFrame,
    title: str | None = None,
) -> go.Figure:
    """Render a factor-loading heatmap.

    Args:
        loadings: DataFrame whose index lists asset names and whose columns
            list factor names. Cells are betas (or any signed loading).
        title: Optional figure title.

    Returns:
        Plotly :class:`~plotly.graph_objects.Figure` containing a single
        diverging :class:`~plotly.graph_objects.Heatmap` (``RdBu_r``,
        centred at zero) with cell text formatted as ``+0.00`` / ``-0.00``.
    """
    if not isinstance(loadings, pd.DataFrame):
        raise TypeError("`loadings` must be a pandas DataFrame.")

    values = loadings.to_numpy(dtype=float)
    text = np.vectorize(lambda v: "" if not np.isfinite(v) else f"{v:+.2f}")(values)

    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=list(loadings.columns),
            y=list(loadings.index),
            colorscale="RdBu_r",
            zmid=0.0,
            text=text,
            texttemplate="%{text}",
            hovertemplate="%{y} - %{x}: %{z:+.3f}<extra></extra>",
            colorbar={"title": "Loading"},
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis={"title": "Factor"},
        yaxis={"title": "Asset", "autorange": "reversed"},
        margin={"l": 60, "r": 20, "t": 50 if title else 20, "b": 40},
    )
    return fig


def plot_alpha_bars(
    alphas: pd.Series,
    pvalues: pd.Series | None = None,
    title: str | None = None,
) -> go.Figure:
    """Horizontal bar chart of annualized alphas with significance stars.

    Positive bars are bluish-green (``#009E73``), negative bars are
    vermilion (``#D55E00``). When ``pvalues`` is supplied, conventional
    significance stars (``*``, ``**``, ``***``) are appended to each bar
    label.

    Args:
        alphas: Series of annualized alphas indexed by asset name.
        pvalues: Optional Series of p-values aligned with ``alphas``. When
            provided, bars are annotated with significance stars.
        title: Optional figure title.

    Returns:
        Plotly :class:`~plotly.graph_objects.Figure` with one horizontal
        :class:`~plotly.graph_objects.Bar` trace, x-axis formatted as a
        one-decimal percentage and the legend hidden.
    """
    if not isinstance(alphas, pd.Series):
        raise TypeError("`alphas` must be a pandas Series indexed by asset name.")

    labels = [str(idx) for idx in alphas.index]
    values = [float(v) for v in alphas.to_numpy()]
    colors = [COLOR_POSITIVE if v >= 0.0 else COLOR_NEGATIVE for v in values]

    texts: list[str] = []
    for i, v in enumerate(values):
        stars = ""
        if pvalues is not None:
            try:
                stars = _significance_stars(
                    pvalues.iloc[i] if hasattr(pvalues, "iloc") else pvalues[i]
                )
            except (KeyError, IndexError):
                stars = ""
        texts.append(f"{v:+.2%}{stars}")

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors},
            text=texts,
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis={"tickformat": ".1%", "title": "Annualized alpha"},
        yaxis={"autorange": "reversed"},
        showlegend=False,
        margin={"l": 80, "r": 40, "t": 50 if title else 20, "b": 40},
    )
    return fig


def plot_residual_diagnostics(
    result: RegressionResult,
    title: str | None = None,
) -> go.Figure:
    """Four-panel residual diagnostics figure.

    Panels are arranged in a 2x2 grid:

    1. Residuals over time (line).
    2. Residual histogram with an overlaid normal density.
    3. Q-Q plot of residuals against the standard normal (via
       :func:`scipy.stats.probplot`).
    4. Autocorrelation bar chart of residuals at lags 1..20.

    Args:
        result: Fitted regression result exposing a ``residuals`` pandas
            Series attribute (e.g. :class:`RegressionResult`).
        title: Optional figure title.

    Returns:
        Plotly :class:`~plotly.graph_objects.Figure` of four subplots
        sharing the ``"plotly_white"`` template.
    """
    import scipy.stats as _stats

    residuals = pd.Series(result.residuals).dropna().astype(float)
    n = len(residuals)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Residuals over time",
            "Residual histogram",
            "Q-Q plot vs Normal",
            "Residual ACF (lags 1-20)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    # (1) Residuals over time.
    fig.add_trace(
        go.Scatter(
            x=residuals.index,
            y=residuals.to_numpy(),
            mode="lines",
            line={"color": COLOR_ASSET, "width": 1.2},
            name="residual",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=residuals.index.min() if n else 0,
        x1=residuals.index.max() if n else 1,
        y0=0.0,
        y1=0.0,
        line={"color": _GREY_DASH, "width": 1, "dash": "dash"},
        xref="x1",
        yref="y1",
    )

    # (2) Histogram with normal overlay.
    if n > 0:
        mean = float(residuals.mean())
        std = float(residuals.std(ddof=1)) if n > 1 else 0.0
        fig.add_trace(
            go.Histogram(
                x=residuals.to_numpy(),
                histnorm="probability density",
                marker={"color": COLOR_ASSET, "opacity": 0.65},
                name="residuals",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        if std > 0.0:
            lo = mean - 4.0 * std
            hi = mean + 4.0 * std
            grid = np.linspace(lo, hi, 200)
            pdf = (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((grid - mean) / std) ** 2)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=pdf,
                    mode="lines",
                    line={"color": COLOR_REFERENCE, "width": 2},
                    name="Normal",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

    # (3) Q-Q plot via scipy.stats.probplot.
    if n > 1:
        (osm, osr), (slope, intercept, _r) = _stats.probplot(residuals.to_numpy(), dist="norm")
        fig.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                marker={"color": COLOR_ASSET, "size": 5},
                name="residuals",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        line_x = np.array([float(osm.min()), float(osm.max())])
        line_y = slope * line_x + intercept
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line={"color": COLOR_REFERENCE, "width": 2, "dash": "dash"},
                name="reference",
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # (4) ACF bars at lags 1..20.
    max_lag = 20
    if n > 2:
        r = residuals.to_numpy() - float(residuals.mean())
        denom = float(np.dot(r, r))
        lags = list(range(1, min(max_lag, n - 1) + 1))
        acf_vals: list[float] = []
        for k in lags:
            if denom <= 0.0:
                acf_vals.append(0.0)
            else:
                acf_vals.append(float(np.dot(r[:-k], r[k:]) / denom))
        ci = 1.96 / np.sqrt(n)
        fig.add_trace(
            go.Bar(
                x=lags,
                y=acf_vals,
                marker={"color": COLOR_ASSET},
                name="acf",
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        # +/- Bartlett bands.
        fig.add_shape(
            type="line",
            x0=lags[0] - 0.5,
            x1=lags[-1] + 0.5,
            y0=ci,
            y1=ci,
            line={"color": _GREY_DASH, "width": 1, "dash": "dash"},
            xref="x4",
            yref="y4",
        )
        fig.add_shape(
            type="line",
            x0=lags[0] - 0.5,
            x1=lags[-1] + 0.5,
            y0=-ci,
            y1=-ci,
            line={"color": _GREY_DASH, "width": 1, "dash": "dash"},
            xref="x4",
            yref="y4",
        )

    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=1, col=1)
    fig.update_xaxes(title_text="Residual", row=1, col=2)
    fig.update_yaxes(title_text="Density", row=1, col=2)
    fig.update_xaxes(title_text="Theoretical quantile", row=2, col=1)
    fig.update_yaxes(title_text="Sample quantile", row=2, col=1)
    fig.update_xaxes(title_text="Lag", row=2, col=2)
    fig.update_yaxes(title_text="Autocorrelation", row=2, col=2)

    fig.update_layout(
        title=title,
        template="plotly_white",
        showlegend=False,
        height=620,
        margin={"l": 50, "r": 20, "t": 70 if title else 50, "b": 40},
    )
    return fig
