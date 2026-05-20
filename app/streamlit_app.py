"""Factor regression dashboard. Three tabs: Single asset analysis, Multi-asset comparison, Return attribution."""

from __future__ import annotations

from datetime import date
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from factorlab import __version__
from factorlab.data import build_factor_set, load_returns
from factorlab.models import (
    run_regression,
    ff3,
    ff5,
    ff6,
    capm,
    carhart4,
    compare_models,
)
from factorlab.diagnostics import diagnose
from factorlab.rolling import rolling_regression
from factorlab.attribution import attribution
from factorlab.grs import grs_test
from factorlab.interpret import interpret, interpret_attribution
from factorlab.plots import (
    apply_okabe_ito_defaults,
    plot_waterfall,
    plot_rolling_exposures,
    plot_factor_heatmap,
    plot_alpha_bars,
    plot_residual_diagnostics,
)


# ---------------------------------------------------------------------------
# Page configuration and palette
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="factorlab — Factor regression dashboard",
    layout="wide",
)
apply_okabe_ito_defaults()

st.title("factorlab")
st.caption(f"Factor regression and attribution dashboard · v{__version__}")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODEL_DISPATCH = {
    "CAPM": capm,
    "FF3": ff3,
    "Carhart4": carhart4,
    "FF5": ff5,
    "FF6": ff6,
}

_PERIODS_PER_YEAR = {"monthly": 12, "daily": 252}


# ---------------------------------------------------------------------------
# Cached data accessors
# ---------------------------------------------------------------------------


@st.cache_data(ttl=24 * 3600, show_spinner="Fetching factors...")
def _cached_factors(
    model: str,
    frequency: str,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Fetch and cache a factor model preset for the chosen date range."""
    return build_factor_set(
        model=model,
        frequency=frequency,
        start=start.isoformat(),
        end=end.isoformat(),
    )


@st.cache_data(ttl=3600, show_spinner="Fetching prices...")
def _cached_prices(
    ticker: str,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Fetch and cache adjusted-close returns for a single ticker."""
    return load_returns(
        tickers=ticker,
        start=start.isoformat(),
        end=end.isoformat(),
    )


@st.cache_data(ttl=3600, show_spinner="Fetching prices...")
def _cached_prices_many(
    tickers: tuple[str, ...],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Fetch and cache returns for several tickers in one call."""
    return load_returns(
        tickers=list(tickers),
        start=start.isoformat(),
        end=end.isoformat(),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resample_returns(returns: pd.Series | pd.DataFrame, frequency: str) -> pd.Series | pd.DataFrame:
    """Resample daily returns to the dashboard's chosen frequency."""
    if frequency == "monthly":
        return (1.0 + returns).resample("ME").prod() - 1.0
    return returns


def _significance_stars(p: float | None) -> str:
    """Conventional significance stars used by table renderers."""
    if p is None:
        return ""
    try:
        v = float(p)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v):
        return ""
    if v < 0.01:
        return "***"
    if v < 0.05:
        return "**"
    if v < 0.10:
        return "*"
    return ""


def regression_table(result) -> pd.DataFrame:
    """Build a coefficient table with sig stars for the single-asset view."""
    rows: list[dict[str, object]] = []
    rows.append(
        {
            "Variable": "Alpha",
            "Estimate": float(result.alpha),
            "Std error": float(result.alpha_se),
            "t-stat": float(result.alpha_tstat),
            "p-value": float(result.alpha_pvalue),
            "Sig": _significance_stars(result.alpha_pvalue),
        }
    )
    for name in result.factor_names:
        rows.append(
            {
                "Variable": name,
                "Estimate": float(result.betas[name]),
                "Std error": float(result.betas_se[name]),
                "t-stat": float(result.betas_tstat[name]),
                "p-value": float(result.betas_pvalue[name]),
                "Sig": _significance_stars(result.betas_pvalue[name]),
            }
        )
    return pd.DataFrame(rows)


def _style_regression_table(table: pd.DataFrame):
    """Conditional formatting: tint significant p-value cells."""

    def _tint(value: object) -> str:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return ""
        if not np.isfinite(v):
            return ""
        if v < 0.05:
            return "background-color: rgba(213, 94, 0, 0.18)"
        if v < 0.10:
            return "background-color: rgba(230, 159, 0, 0.18)"
        return ""

    return table.style.format(
        {
            "Estimate": "{:+.4f}",
            "Std error": "{:.4f}",
            "t-stat": "{:+.2f}",
            "p-value": "{:.4f}",
        }
    ).applymap(_tint, subset=["p-value"])


def coefficient_grid(results: dict[str, object]) -> pd.DataFrame:
    """Stack per-asset betas into a (factor x asset) DataFrame."""
    series: dict[str, pd.Series] = {}
    for ticker, res in results.items():
        coefs = pd.Series(
            {"Alpha": float(res.alpha), **{n: float(res.betas[n]) for n in res.factor_names}}
        )
        series[ticker] = coefs
    grid = pd.DataFrame(series)
    return grid  # rows = factor (incl. Alpha), columns = asset


def _factor_columns(factors: pd.DataFrame, model: str) -> list[str]:
    """Return the regressor columns for a model (drops RF if present)."""
    return [c for c in factors.columns if c != "RF"]


def _excess(asset_returns: pd.Series, rf: pd.Series | None) -> pd.Series:
    """Convert asset returns to excess returns when a risk-free series exists."""
    if rf is None:
        return asset_returns
    common = asset_returns.index.intersection(rf.index)
    return asset_returns.loc[common] - rf.reindex(common)


# ---------------------------------------------------------------------------
# Sidebar (shared across tabs)
# ---------------------------------------------------------------------------

st.sidebar.header("Settings")
model = st.sidebar.selectbox(
    "Factor model",
    ["CAPM", "FF3", "Carhart4", "FF5", "FF6"],
    index=4,
)
frequency = st.sidebar.selectbox(
    "Frequency",
    ["monthly", "daily"],
    index=0,
)
start = st.sidebar.date_input("Start date", value=date(2015, 1, 1))
end = st.sidebar.date_input("End date", value=date(2024, 12, 31))


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_single, tab_multi, tab_attr = st.tabs(
    ["Single asset analysis", "Multi-asset comparison", "Return attribution"]
)


# --- Tab 1: Single asset analysis ------------------------------------------

with tab_single:
    st.subheader("Single asset analysis")
    ticker = st.text_input("Ticker", value="AAPL", key="single_ticker")
    run_single = st.button("Run analysis", key="single_run")

    if run_single:
        try:
            factors = _cached_factors(model, frequency, start, end)
            prices = _cached_prices(ticker, start, end)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Data fetch failed: {exc}")
        else:
            if prices.empty or ticker not in prices.columns:
                st.error(f"No price data returned for {ticker!r}.")
            else:
                asset_returns_daily = prices[ticker].dropna()
                asset_returns = _resample_returns(asset_returns_daily, frequency)

                rf_series = factors["RF"] if "RF" in factors.columns else None
                factor_cols = _factor_columns(factors, model)
                factor_returns = factors[factor_cols]

                excess = _excess(asset_returns, rf_series)
                common = excess.index.intersection(factor_returns.index)
                if len(common) < len(factor_cols) + 3:
                    st.error("Insufficient overlapping observations after alignment.")
                else:
                    excess = excess.loc[common]
                    factor_returns = factor_returns.loc[common]

                    ppy = _PERIODS_PER_YEAR[frequency]
                    result = run_regression(
                        excess,
                        factor_returns,
                        periods_per_year=ppy,
                        model_name=model,
                    )

                    # Hero metrics.
                    ann_ret = float((1.0 + asset_returns.loc[common]).prod()) ** (
                        ppy / max(len(common), 1)
                    ) - 1.0
                    alpha_text = f"{result.alpha_annualized:+.2%}{_significance_stars(result.alpha_pvalue)}"

                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Annualized return", f"{ann_ret:+.2%}")
                    c2.metric("Alpha (ann.)", alpha_text)
                    c3.metric("Adj R-squared", f"{result.r_squared_adj:.3f}")
                    c4.metric("Observations", f"{result.n_obs}")
                    c5.metric("Model", result.model_name)

                    # Coefficient table.
                    st.markdown("**Coefficient estimates**")
                    table = regression_table(result)
                    st.dataframe(
                        _style_regression_table(table),
                        use_container_width=True,
                        hide_index=True,
                    )

                    # Plain-English interpretation.
                    st.info(interpret(result, ticker=ticker))

                    # Rolling exposures.
                    rolling_window = 36 if frequency == "monthly" else 252
                    try:
                        rolling_result = rolling_regression(
                            excess,
                            factor_returns,
                            window=rolling_window,
                        )
                        st.plotly_chart(
                            plot_rolling_exposures(
                                rolling_result,
                                title=f"Rolling exposures ({rolling_window}-period window)",
                            ),
                            use_container_width=True,
                        )
                    except ValueError as exc:
                        st.warning(f"Rolling regression skipped: {exc}")

                    # Diagnostics expander.
                    with st.expander("Model diagnostics"):
                        try:
                            report = diagnose(result)
                            text = report.report() if hasattr(report, "report") else str(report)
                            st.code(text)
                        except Exception as exc:  # noqa: BLE001
                            st.warning(f"Diagnostics unavailable: {exc}")

                        st.plotly_chart(
                            plot_residual_diagnostics(result, title="Residual diagnostics"),
                            use_container_width=True,
                        )


# --- Tab 2: Multi-asset comparison -----------------------------------------

with tab_multi:
    st.subheader("Multi-asset comparison")
    tickers_text = st.text_area(
        "Tickers (one per line)",
        value="AAPL\nMSFT\nXOM\nJNJ",
        key="multi_tickers",
    )
    run_multi = st.button("Run analysis", key="multi_run")

    if run_multi:
        tickers = tuple(
            t.strip().upper() for t in tickers_text.splitlines() if t.strip()
        )
        if not tickers:
            st.error("Please enter at least one ticker.")
        else:
            try:
                factors = _cached_factors(model, frequency, start, end)
                prices = _cached_prices_many(tickers, start, end)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Data fetch failed: {exc}")
            else:
                rf_series = factors["RF"] if "RF" in factors.columns else None
                factor_cols = _factor_columns(factors, model)
                factor_returns = factors[factor_cols]
                ppy = _PERIODS_PER_YEAR[frequency]

                results: dict[str, object] = {}
                alphas_ann: dict[str, float] = {}
                alpha_pvals: dict[str, float] = {}
                excess_by_ticker: dict[str, pd.Series] = {}

                for ticker in tickers:
                    if ticker not in prices.columns:
                        st.warning(f"Skipping {ticker}: no price data.")
                        continue
                    asset_returns = _resample_returns(prices[ticker].dropna(), frequency)
                    excess = _excess(asset_returns, rf_series)
                    common = excess.index.intersection(factor_returns.index)
                    if len(common) < len(factor_cols) + 3:
                        st.warning(f"Skipping {ticker}: insufficient overlap.")
                        continue
                    excess = excess.loc[common]
                    try:
                        res = run_regression(
                            excess,
                            factor_returns.loc[common],
                            periods_per_year=ppy,
                            model_name=model,
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f"Skipping {ticker}: {exc}")
                        continue
                    results[ticker] = res
                    alphas_ann[ticker] = float(res.alpha_annualized)
                    alpha_pvals[ticker] = float(res.alpha_pvalue)
                    excess_by_ticker[ticker] = excess

                if not results:
                    st.error("No tickers produced a usable regression.")
                else:
                    # Coefficient grid: rows = factor, columns = asset.
                    grid = coefficient_grid(results)
                    st.markdown("**Coefficient grid**")
                    st.dataframe(
                        grid.style.format("{:+.3f}"),
                        use_container_width=True,
                    )

                    # Heatmap with assets as rows.
                    st.plotly_chart(
                        plot_factor_heatmap(
                            grid.T,
                            title=f"Factor loadings ({model})",
                        ),
                        use_container_width=True,
                    )

                    # Alpha bars.
                    alphas_series = pd.Series(alphas_ann, name="alpha")
                    pvalue_series = pd.Series(alpha_pvals, name="p-value")
                    st.plotly_chart(
                        plot_alpha_bars(
                            alphas_series,
                            pvalues=pvalue_series,
                            title="Annualized alphas",
                        ),
                        use_container_width=True,
                    )

                    # GRS joint test on the basket.
                    if len(excess_by_ticker) >= 2:
                        try:
                            asset_panel = pd.concat(
                                excess_by_ticker.values(), axis=1
                            )
                            asset_panel.columns = list(excess_by_ticker.keys())
                            grs = grs_test(
                                asset_panel.dropna(how="all"),
                                factor_returns.loc[asset_panel.index],
                            )
                            gc1, gc2, gc3 = st.columns(3)
                            gc1.metric("GRS F-stat", f"{grs.statistic:.3f}")
                            gc2.metric("p-value", f"{grs.pvalue:.4f}")
                            gc3.metric(
                                "df",
                                f"({grs.df_numerator}, {grs.df_denominator})",
                            )

                            if grs.pvalue < 0.05:
                                st.warning(
                                    "Joint test rejects the model at the 5% level. "
                                    "Alphas are jointly nonzero across these assets."
                                )
                            else:
                                st.success(
                                    "Joint test does not reject the model. Alphas are "
                                    "consistent with zero under this factor set."
                                )

                            with st.expander("GRS summary"):
                                st.code(grs.summary())
                        except Exception as exc:  # noqa: BLE001
                            st.warning(f"GRS test unavailable: {exc}")


# --- Tab 3: Return attribution ---------------------------------------------

with tab_attr:
    st.subheader("Return attribution")
    attr_ticker = st.text_input("Ticker", value="AAPL", key="attr_ticker")
    run_attr = st.button("Run attribution", key="attr_run")

    if run_attr:
        try:
            factors = _cached_factors(model, frequency, start, end)
            prices = _cached_prices(attr_ticker, start, end)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Data fetch failed: {exc}")
        else:
            if prices.empty or attr_ticker not in prices.columns:
                st.error(f"No price data returned for {attr_ticker!r}.")
            else:
                asset_returns_daily = prices[attr_ticker].dropna()
                asset_returns = _resample_returns(asset_returns_daily, frequency)

                rf_series = factors["RF"] if "RF" in factors.columns else None
                factor_cols = _factor_columns(factors, model)
                factor_returns = factors[factor_cols]

                excess = _excess(asset_returns, rf_series)
                common = excess.index.intersection(factor_returns.index)
                if len(common) < len(factor_cols) + 3:
                    st.error("Insufficient overlapping observations after alignment.")
                else:
                    excess = excess.loc[common]
                    factor_returns_a = factor_returns.loc[common]
                    rf_a = rf_series.loc[common] if rf_series is not None else None

                    ppy = _PERIODS_PER_YEAR[frequency]
                    result = run_regression(
                        excess,
                        factor_returns_a,
                        periods_per_year=ppy,
                        model_name=model,
                    )

                    attr_result = attribution(
                        result,
                        asset_returns.loc[common],
                        factor_returns_a,
                        rf=rf_a,
                    )

                    st.info(interpret_attribution(attr_result, ticker=attr_ticker))

                    st.plotly_chart(
                        plot_waterfall(
                            attr_result,
                            title=f"Return attribution — {attr_ticker} ({model})",
                        ),
                        use_container_width=True,
                    )

                    st.markdown("**Attribution table**")
                    st.dataframe(
                        attr_result.as_table().style.format(
                            {
                                "Loading": "{:+.3f}",
                                "Factor avg (ann)": "{:+.2%}",
                                "Contribution": "{:+.2%}",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                    meta1, meta2, meta3 = st.columns(3)
                    meta1.metric(
                        "Total return (ann., geometric)",
                        f"{attr_result.total_return:+.2%}",
                    )
                    meta2.metric(
                        "Total return (ann., arithmetic)",
                        f"{attr_result.total_arithmetic:+.2%}",
                    )
                    meta3.metric(
                        "Closure gap",
                        f"{attr_result.closure_gap_bps:+.2f} bps",
                    )
