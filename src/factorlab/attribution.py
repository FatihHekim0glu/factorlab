"""Return attribution.

Decomposes realised returns into factor-explained contributions plus
residual alpha and produces waterfall-ready DataFrames.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from factorlab._typing import ReturnsLike
from factorlab._validation import align_inner, ensure_dataframe, ensure_series

if TYPE_CHECKING:
    from factorlab.models import RegressionResult


# Okabe-Ito colour-blind safe palette entries used in the waterfall.
_COLOR_POSITIVE: str = "#009E73"
_COLOR_NEGATIVE: str = "#D55E00"
_COLOR_TOTAL: str = "#56B4E9"

# Annualised closure-gap threshold (basis points) above which we warn.
_CLOSURE_GAP_WARN_BPS: float = 5.0


def _align_attribution_inputs(
    asset: pd.Series,
    factors: pd.DataFrame,
    rf: ReturnsLike | None,
    factor_names: tuple[str, ...],
) -> tuple[pd.Series, pd.DataFrame, pd.Series | None]:
    """Inner-align an asset Series, factor DataFrame, and optional rf Series.

    Replaces a buggy ``align_inner(asset, factors, rf_series)`` call that only
    supports the two-argument shape. Returns ``(asset_a, factors_a, rf_a)``
    where ``rf_a`` is ``None`` when ``rf`` was not supplied.
    """
    if rf is not None:
        rf_series = ensure_series(rf, name="rf")
        combined = pd.concat(
            [asset.rename("__asset"), factors, rf_series.rename("__rf")],
            axis=1,
            join="inner",
        ).dropna()
        if combined.empty:
            return (
                pd.Series(dtype=float, name=asset.name),
                pd.DataFrame(columns=list(factor_names)),
                pd.Series(dtype=float, name="rf"),
            )
        asset_a = combined["__asset"].rename(
            cast(Any, asset.name) if asset.name is not None else "__asset"
        )
        factors_a = combined[list(factor_names)]
        rf_a: pd.Series | None = combined["__rf"].rename("rf")
    else:
        asset_a, factors_a = align_inner(asset, factors)
        rf_a = None
    return asset_a, factors_a, rf_a


def _significance_stars(pvalue: float | None) -> str:
    """Return conventional significance stars for a p-value.

    ``***`` for ``p < 0.01``, ``**`` for ``p < 0.05``, ``*`` for ``p < 0.10``,
    empty string otherwise (or when ``pvalue`` is ``None`` / ``NaN``).
    """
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


def _pick_color(value: float, *, is_total: bool = False) -> str:
    """Map a contribution value to the Okabe-Ito palette."""
    if is_total:
        return _COLOR_TOTAL
    return _COLOR_POSITIVE if value >= 0.0 else _COLOR_NEGATIVE


@dataclass(frozen=True)
class AttributionResult:
    """Container for an annualised return attribution.

    Attributes:
        total_return: Geometric annualised total return over the sample.
        total_arithmetic: Arithmetic mean return times ``periods_per_year``.
        contributions: Series indexed by ``['RF', *factor_names, 'Alpha']``
            holding annualised contribution to ``total_arithmetic``.
        closure_gap_bps: ``total_arithmetic - contributions.sum()`` in bps.
        alpha_pvalue: P-value of the regression intercept, if available.
        alpha_tstat: T-statistic of the regression intercept, if available.
        period_start: First timestamp in the aligned sample.
        period_end: Last timestamp in the aligned sample.
        n_obs: Number of observations used to compute the attribution.
        periods_per_year: Annualisation factor used for the attribution.
    """

    total_return: float
    total_arithmetic: float
    contributions: pd.Series
    closure_gap_bps: float
    alpha_pvalue: float | None
    alpha_tstat: float | None
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    n_obs: int
    periods_per_year: int

    def waterfall_frame(self) -> pd.DataFrame:
        """Return a waterfall-ready DataFrame for ``plot_waterfall``.

        Bars are ordered ``['RF', *factor_names, 'Alpha', 'Total']``.  ``RF``
        is the starting absolute bar, the factor and alpha bars are relative
        contributions, and ``Total`` is a closing ``'total'`` measure equal to
        the arithmetic annualised total return.

        Returns:
            DataFrame with columns ``['label', 'value', 'measure', 'text',
            'color']``.  ``value`` is in decimal units (e.g. ``0.0125`` ==
            ``+1.25%``); the ``text`` column renders each value with a sign
            and two decimal places, plus significance stars on the alpha bar.

        Example:
            >>> wf = ar.waterfall_frame()
            >>> wf.columns.tolist()
            ['label', 'value', 'measure', 'text', 'color']
        """
        contributions = self.contributions
        labels: list[str] = [*contributions.index, "Total"]
        values: list[float] = [float(v) for v in contributions.to_numpy()]
        total_value = float(self.total_arithmetic)
        values.append(total_value)

        measures: list[str] = []
        colors: list[str] = []
        texts: list[str] = []
        stars = _significance_stars(self.alpha_pvalue)

        for i, label in enumerate(labels):
            v = values[i]
            if label == "Total":
                measures.append("total")
                colors.append(_COLOR_TOTAL)
                texts.append(f"{v:+.2%}")
            elif i == 0:
                # The first bar (``RF``) anchors the waterfall.
                measures.append("absolute")
                colors.append(_pick_color(v))
                texts.append(f"{v:+.2%}")
            else:
                measures.append("relative")
                colors.append(_pick_color(v))
                if label == "Alpha":
                    texts.append(f"{v:+.2%}{stars}")
                else:
                    texts.append(f"{v:+.2%}")

        return pd.DataFrame(
            {
                "label": labels,
                "value": values,
                "measure": measures,
                "text": texts,
                "color": colors,
            }
        )

    def as_table(self) -> pd.DataFrame:
        """Return a tidy attribution table for reporting.

        Returns:
            DataFrame with columns ``['Component', 'Loading', 'Factor avg
            (ann)', 'Contribution']``.  ``Loading`` is the regression beta
            for factor rows, ``NaN`` for ``RF`` / ``Alpha``.  ``Factor avg
            (ann)`` is the annualised mean of the regressor (the risk-free
            mean for ``RF``); blank for ``Alpha``.  ``Contribution`` matches
            the entries of :attr:`contributions`.

        Example:
            >>> ar.as_table().columns.tolist()
            ['Component', 'Loading', 'Factor avg (ann)', 'Contribution']
        """
        contributions = self.contributions
        loadings = contributions.attrs.get("loadings", {})
        factor_means = contributions.attrs.get("factor_avg_ann", {})

        rows: list[dict[str, object]] = []
        for component, contribution in contributions.items():
            rows.append(
                {
                    "Component": component,
                    "Loading": loadings.get(component, np.nan),
                    "Factor avg (ann)": factor_means.get(component, np.nan),
                    "Contribution": float(contribution),
                }
            )
        return pd.DataFrame(
            rows, columns=["Component", "Loading", "Factor avg (ann)", "Contribution"]
        )


def attribution(
    result: RegressionResult,
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    rf: pd.Series | None = None,
    periods_per_year: int | None = None,
) -> AttributionResult:
    """Decompose realised asset returns into factor and alpha contributions.

    The asset, factor, and (optional) risk-free series are inner-aligned to a
    common index.  Annualised contributions are then computed as
    ``beta_f * mean(factor_f) * periods_per_year`` for each factor, plus an
    ``Alpha`` contribution equal to ``result.alpha * periods_per_year`` and an
    ``RF`` contribution equal to ``mean(rf) * periods_per_year`` (zero if
    ``rf`` is ``None``).  The arithmetic identity closes exactly when the
    residual mean is zero, which holds for OLS with an intercept.

    Args:
        result: Fitted :class:`factorlab.models.RegressionResult` whose betas
            and alpha drive the attribution.
        asset_returns: Asset total returns indexed by date.
        factor_returns: Factor returns whose columns include every name in
            ``result.factor_names``.
        rf: Optional risk-free rate series.  If supplied, its annualised mean
            is reported as the ``RF`` bar; if ``None``, ``RF`` is zero.
        periods_per_year: Optional override of the annualisation factor
            (defaults to ``result.periods_per_year``).

    Returns:
        :class:`AttributionResult` holding the geometric headline total, the
        annualised contributions, and the closure-gap diagnostic.

    Raises:
        ValueError: If the inner-aligned sample is empty or any factor named
            in ``result.factor_names`` is missing from ``factor_returns``.

    Warns:
        UserWarning: If ``abs(closure_gap_bps)`` exceeds 5 bps, indicating
            the supplied betas, factors, and asset returns do not reconcile
            (typically a residual-mean issue or wrong sample).

    Example:
        >>> ar = attribution(res, asset, factors)
        >>> ar.contributions.sum() + ar.closure_gap_bps / 1e4
        ...  # equals ar.total_arithmetic up to float precision
    """
    asset = ensure_series(asset_returns, name="asset_returns")
    factors = ensure_dataframe(factor_returns, name="factor_returns")

    factor_names: tuple[str, ...] = tuple(result.factor_names)
    missing = [f for f in factor_names if f not in factors.columns]
    if missing:
        raise ValueError(
            f"factor_returns is missing columns required by the regression: {missing!r}"
        )
    factors = factors.loc[:, list(factor_names)]

    asset_a, factors_a, rf_a = _align_attribution_inputs(asset, factors, rf, factor_names)
    n_obs = len(asset_a)
    if n_obs == 0:
        raise ValueError("attribution: inner-aligned sample is empty after dropping NaN rows.")

    ppy: int = int(periods_per_year if periods_per_year is not None else result.periods_per_year)

    # Geometric annualised total return (the headline figure). If gross
    # wealth went non-positive (a -100% bar somewhere), the geometric
    # annualisation is undefined; report NaN rather than complex/NaN noise.
    gross = float(np.asarray((1.0 + asset_a).prod()).item())
    total_return = float("nan") if gross <= 0.0 else gross ** (ppy / n_obs) - 1.0

    # Arithmetic annualised total return (the waterfall closes against this).
    total_arithmetic = float(asset_a.mean() * ppy)

    contributions: dict[str, float] = {}
    loadings: dict[str, float] = {}
    factor_avg_ann: dict[str, float] = {}

    # Risk-free bar.
    if rf_a is not None:
        rf_contrib = float(rf_a.mean() * ppy)
        factor_avg_ann["RF"] = rf_contrib
    else:
        rf_contrib = 0.0
        factor_avg_ann["RF"] = 0.0
    contributions["RF"] = rf_contrib
    loadings["RF"] = float("nan")

    # Factor bars.
    betas: pd.Series = result.betas
    for name in factor_names:
        beta = float(betas[name])
        factor_mean_ann = float(factors_a[name].mean() * ppy)
        contributions[name] = beta * factor_mean_ann
        loadings[name] = beta
        factor_avg_ann[name] = factor_mean_ann

    # Alpha bar.
    alpha_contrib = float(result.alpha * ppy)
    contributions["Alpha"] = alpha_contrib
    loadings["Alpha"] = float("nan")
    factor_avg_ann["Alpha"] = float("nan")

    contributions_series = pd.Series(
        contributions, index=["RF", *factor_names, "Alpha"], dtype=float, name="contribution"
    )
    # Attach metadata used by ``AttributionResult.as_table``.
    contributions_series.attrs["loadings"] = loadings
    contributions_series.attrs["factor_avg_ann"] = factor_avg_ann

    closure_gap = total_arithmetic - float(contributions_series.sum())
    closure_gap_bps = closure_gap * 1e4

    if abs(closure_gap_bps) > _CLOSURE_GAP_WARN_BPS:
        warnings.warn(
            f"Attribution closure gap is {closure_gap_bps:+.2f} bps annualised "
            f"(threshold {_CLOSURE_GAP_WARN_BPS:.1f} bps). Check that the "
            "supplied betas and factor sample match the regression.",
            UserWarning,
            stacklevel=2,
        )

    period_start = pd.Timestamp(asset_a.index[0])
    period_end = pd.Timestamp(asset_a.index[-1])

    alpha_pvalue = getattr(result, "alpha_pvalue", None)
    alpha_tstat = getattr(result, "alpha_tstat", None)

    return AttributionResult(
        total_return=float(total_return),
        total_arithmetic=float(total_arithmetic),
        contributions=contributions_series,
        closure_gap_bps=float(closure_gap_bps),
        alpha_pvalue=None if alpha_pvalue is None else float(alpha_pvalue),
        alpha_tstat=None if alpha_tstat is None else float(alpha_tstat),
        period_start=period_start,
        period_end=period_end,
        n_obs=n_obs,
        periods_per_year=ppy,
    )


def waterfall_frame(
    result: RegressionResult,
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    rf: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute the attribution and return its waterfall DataFrame directly.

    Args:
        result: Fitted :class:`factorlab.models.RegressionResult`.
        asset_returns: Asset total returns indexed by date.
        factor_returns: Factor returns covering ``result.factor_names``.
        rf: Optional risk-free rate series (defaults to a zero ``RF`` bar).

    Returns:
        DataFrame with columns ``['label', 'value', 'measure', 'text',
        'color']`` suitable for direct consumption by ``plot_waterfall``.

    Raises:
        ValueError: Propagated from :func:`attribution` when factors are
            missing or the aligned sample is empty.

    Example:
        >>> wf = waterfall_frame(res, asset, factors)
        >>> wf.loc[wf['measure'] == 'total', 'label'].iloc[0]
        'Total'
    """
    ar = attribution(result, asset_returns, factor_returns, rf=rf)
    return ar.waterfall_frame()


def attribution_by_period(
    result: RegressionResult,
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    rf: pd.Series | None = None,
    freq: str = "YE",
) -> pd.DataFrame:
    """Decompose attribution by calendar period using full-sample betas.

    For each period defined by ``freq`` (default year-end), the full-sample
    regression betas are applied to that period's factor realisations to
    produce factor contributions, an ``RF`` contribution, and an ``Alpha``
    contribution.  Both an arithmetic period total (sum of contributions)
    and a geometric period total (compounded asset returns) are reported.

    Args:
        result: Fitted :class:`factorlab.models.RegressionResult`.
        asset_returns: Asset total returns indexed by date.
        factor_returns: Factor returns covering ``result.factor_names``.
        rf: Optional risk-free rate series (defaults to a zero ``RF``
            column).
        freq: Pandas offset alias defining the period boundary.  Defaults
            to ``"YE"`` (year-end); accepts e.g. ``"QE"`` for quarter-end
            or ``"ME"`` for month-end.

    Returns:
        DataFrame indexed by period-end timestamps with columns
        ``['RF', *factor_names, 'Alpha', 'Total_geometric',
        'Total_arithmetic']``.  Each entry is expressed in the same units
        as the period (not annualised).

    Raises:
        ValueError: If the aligned sample is empty or factor columns are
            missing.

    Example:
        >>> by_year = attribution_by_period(res, asset, factors, freq='YE')
        >>> by_year.columns.tolist()[-2:]
        ['Total_geometric', 'Total_arithmetic']
    """
    asset = ensure_series(asset_returns, name="asset_returns")
    factors = ensure_dataframe(factor_returns, name="factor_returns")

    factor_names: tuple[str, ...] = tuple(result.factor_names)
    missing = [f for f in factor_names if f not in factors.columns]
    if missing:
        raise ValueError(
            f"factor_returns is missing columns required by the regression: {missing!r}"
        )
    factors = factors.loc[:, list(factor_names)]

    asset_a, factors_a, rf_a_opt = _align_attribution_inputs(asset, factors, rf, factor_names)
    rf_a = rf_a_opt if rf_a_opt is not None else pd.Series(0.0, index=asset_a.index, name="rf")

    if len(asset_a) == 0:
        raise ValueError("Inner-aligned sample is empty; cannot compute attribution.")

    betas: pd.Series = result.betas
    alpha: float = float(result.alpha)

    # Per-observation contributions, then resample by ``freq``.
    per_obs: dict[str, pd.Series] = {"RF": rf_a.astype(float)}
    for name in factor_names:
        per_obs[name] = factors_a[name].astype(float) * float(betas[name])
    per_obs["Alpha"] = pd.Series(alpha, index=asset_a.index, dtype=float)

    contrib_df = pd.DataFrame(per_obs)
    grouper = contrib_df.resample(freq)
    by_period = grouper.sum()

    # Geometric and arithmetic period totals on the asset itself.
    asset_grouper = asset_a.resample(freq)
    total_geometric = asset_grouper.apply(lambda x: float((1.0 + x).prod() - 1.0))
    total_arithmetic = by_period.sum(axis=1)

    by_period["Total_geometric"] = total_geometric
    by_period["Total_arithmetic"] = total_arithmetic

    column_order = ["RF", *factor_names, "Alpha", "Total_geometric", "Total_arithmetic"]
    return by_period.loc[:, column_order]
