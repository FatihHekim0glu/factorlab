"""Core factor-regression engine with HAC-by-default standard errors. Provides
``run_regression`` plus preset wrappers ``capm``, ``ff3``, ``ff5``, ``carhart4``,
``ff6``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from factorlab._constants import (
    CARHART4_FACTORS,
    FF3_FACTORS,
    FF5_FACTORS,
    FF6_FACTORS,
    PERIODS_PER_YEAR_MONTHLY,
)
from factorlab._typing import FactorsLike, ReturnsLike
from factorlab._validation import (
    align_inner,
    ensure_dataframe,
    ensure_series,
    validate_cov_type,
    validate_min_obs,
)

__all__ = [
    "RegressionResult",
    "capm",
    "carhart4",
    "compare_models",
    "ff3",
    "ff5",
    "ff6",
    "run_regression",
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionResult:
    """Container for factor-regression output.

    All scalar statistics (alpha, t-stats, R-squared, etc.) are stored
    alongside Series/DataFrame views of factor loadings and a reference to the
    underlying statsmodels result for advanced use.
    """

    alpha: float
    alpha_annualized: float
    alpha_se: float
    alpha_tstat: float
    alpha_pvalue: float
    alpha_ci_lower: float
    alpha_ci_upper: float
    betas: pd.Series
    betas_se: pd.Series
    betas_tstat: pd.Series
    betas_pvalue: pd.Series
    betas_ci: pd.DataFrame
    r_squared: float
    r_squared_adj: float
    f_statistic: float
    f_pvalue: float
    n_obs: int
    df_resid: int
    aic: float
    bic: float
    log_likelihood: float
    cov_type: str
    periods_per_year: int
    factor_names: tuple[str, ...]
    model_name: str
    sample_start: pd.Timestamp
    sample_end: pd.Timestamp
    residuals: pd.Series
    fitted: pd.Series
    raw_result: Any = field(repr=False)

    # ---- methods ----------------------------------------------------------

    def summary(self) -> str:
        """Return a publication-style ASCII summary.

        The body of the summary delegates to ``statsmodels`` and is prefixed
        with a custom header that records the model name, sample range,
        covariance type, and HAC lag (when applicable).

        Returns
        -------
        str
            Multi-line ASCII summary suitable for printing.
        """
        hac_lag_line = ""
        if self.cov_type == "HAC":
            cov_kwds = getattr(self.raw_result, "cov_kwds", None) or {}
            maxlags = cov_kwds.get("maxlags")
            if maxlags is not None:
                hac_lag_line = f"HAC lags         : {maxlags}\n"

        header_lines = [
            "=" * 78,
            f"Factor Regression: {self.model_name}",
            "=" * 78,
            f"Sample           : {self.sample_start.date()} to {self.sample_end.date()}",
            f"Observations     : {self.n_obs}",
            f"Factors          : {', '.join(self.factor_names)}",
            f"Covariance type  : {self.cov_type}",
        ]
        header = "\n".join(header_lines) + "\n" + hac_lag_line
        return header + "\n" + str(self.raw_result.summary())

    def to_dict(self) -> dict[str, Any]:
        """Serialize key fields to a plain dictionary.

        The ``raw_result`` attribute is intentionally excluded so the dict can
        be JSON-serialized after a final pass through ``pandas`` helpers.

        Returns
        -------
        dict
            Mapping with scalar statistics plus list/dict views of Series
            and DataFrame fields.
        """
        return {
            "model_name": self.model_name,
            "alpha": self.alpha,
            "alpha_annualized": self.alpha_annualized,
            "alpha_se": self.alpha_se,
            "alpha_tstat": self.alpha_tstat,
            "alpha_pvalue": self.alpha_pvalue,
            "alpha_ci_lower": self.alpha_ci_lower,
            "alpha_ci_upper": self.alpha_ci_upper,
            "betas": self.betas.to_dict(),
            "betas_se": self.betas_se.to_dict(),
            "betas_tstat": self.betas_tstat.to_dict(),
            "betas_pvalue": self.betas_pvalue.to_dict(),
            "betas_ci": self.betas_ci.to_dict(orient="index"),
            "r_squared": self.r_squared,
            "r_squared_adj": self.r_squared_adj,
            "f_statistic": self.f_statistic,
            "f_pvalue": self.f_pvalue,
            "n_obs": self.n_obs,
            "df_resid": self.df_resid,
            "aic": self.aic,
            "bic": self.bic,
            "log_likelihood": self.log_likelihood,
            "cov_type": self.cov_type,
            "periods_per_year": self.periods_per_year,
            "factor_names": list(self.factor_names),
            "sample_start": self.sample_start.isoformat(),
            "sample_end": self.sample_end.isoformat(),
        }

    def coef_table(self) -> pd.DataFrame:
        """Return a coefficient table with alpha first, then factor betas.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by parameter name with columns
            ``['Coefficient', 'SE', 't-stat', 'p-value', 'lower', 'upper']``.
        """
        rows = [
            {
                "Coefficient": self.alpha,
                "SE": self.alpha_se,
                "t-stat": self.alpha_tstat,
                "p-value": self.alpha_pvalue,
                "lower": self.alpha_ci_lower,
                "upper": self.alpha_ci_upper,
            }
        ]
        index = ["alpha"]
        for name in self.factor_names:
            rows.append(
                {
                    "Coefficient": float(self.betas[name]),
                    "SE": float(self.betas_se[name]),
                    "t-stat": float(self.betas_tstat[name]),
                    "p-value": float(self.betas_pvalue[name]),
                    "lower": float(np.asarray(self.betas_ci.loc[name, "lower"]).item()),
                    "upper": float(np.asarray(self.betas_ci.loc[name, "upper"]).item()),
                }
            )
            index.append(name)
        return pd.DataFrame(
            rows,
            index=index,
            columns=["Coefficient", "SE", "t-stat", "p-value", "lower", "upper"],
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _newey_west_lags(n_obs: int) -> int:
    """Newey-West automatic lag selection.

    Uses the rule ``int(floor(4 * (T/100) ** (2/9)))`` with a floor of 1.
    """
    return max(int(np.floor(4 * (n_obs / 100.0) ** (2.0 / 9.0))), 1)


def _significance_stars(pvalue: float) -> str:
    """Return ``***``/``**``/``*`` significance markers."""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return ""


def _select_factor_subset(
    factors: FactorsLike, required: tuple[str, ...], model_name: str
) -> pd.DataFrame:
    """Validate ``factors`` contains ``required`` columns and slice them.

    Raises
    ------
    ValueError
        If any required column is missing.
    """
    factors_df = ensure_dataframe(factors)
    missing = [c for c in required if c not in factors_df.columns]
    if missing:
        raise ValueError(
            f"{model_name} requires factor columns {list(required)}; "
            f"missing: {missing}. Provided columns: {list(factors_df.columns)}"
        )
    return factors_df.loc[:, list(required)]


# ---------------------------------------------------------------------------
# Core regression
# ---------------------------------------------------------------------------


def run_regression(
    returns: ReturnsLike,
    factors: FactorsLike,
    cov_type: str = "HAC",
    hac_lags: int | None = None,
    periods_per_year: int = PERIODS_PER_YEAR_MONTHLY,
    model_name: str = "Custom",
) -> RegressionResult:
    """Fit a factor regression with HAC-by-default standard errors.

    The function always adds an intercept (the ``alpha``), inner-aligns
    ``returns`` and ``factors`` on their index, and validates the resulting
    sample is large enough to identify all parameters.

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset/portfolio.
    factors : FactorsLike
        Factor exposures (one column per factor). Must be indexed
        consistently with ``returns``.
    cov_type : str, default ``"HAC"``
        Covariance estimator. Accepts the same values as
        ``statsmodels.regression.linear_model.OLSResults.get_robustcov_results``
        (e.g. ``"nonrobust"``, ``"HC0"``-``"HC3"``, ``"HAC"``).
    hac_lags : int or None, default ``None``
        Number of Newey-West lags. When ``None`` and ``cov_type == "HAC"``,
        the auto-lag rule ``floor(4 * (T/100) ** (2/9))`` is used with a
        minimum of 1.
    periods_per_year : int, default ``PERIODS_PER_YEAR_MONTHLY``
        Used to annualize the intercept.
    model_name : str, default ``"Custom"``
        Free-form label stored on the result.

    Returns
    -------
    RegressionResult
        Frozen dataclass with alpha, betas, diagnostics, residuals, fitted
        values and the underlying statsmodels result.

    Raises
    ------
    ValueError
        If alignment yields too few observations or ``cov_type`` is invalid.

    Example
    -------
    >>> result = run_regression(returns, factors, cov_type="HAC")
    >>> result.alpha_annualized
    0.0312
    """
    y = ensure_series(returns)
    X = ensure_dataframe(factors)
    y, X = align_inner(y, X)
    validate_min_obs(y, min_obs=len(X.columns) + 2, metric=model_name)

    cov_type = validate_cov_type(cov_type)

    if cov_type == "HAC" and hac_lags is None:
        hac_lags = _newey_west_lags(len(y))

    X_with_const = sm.add_constant(X, has_constant="add")

    fit_kwargs: dict[str, Any] = {"cov_type": cov_type}
    if cov_type == "HAC":
        fit_kwargs["cov_kwds"] = {"maxlags": hac_lags}

    res = sm.OLS(y, X_with_const).fit(**fit_kwargs)

    factor_names = tuple(X.columns)

    params = res.params
    bse = res.bse
    tvalues = res.tvalues
    pvalues = res.pvalues
    conf_int = res.conf_int()
    conf_int.columns = ["lower", "upper"]

    alpha = float(params["const"])
    alpha_se = float(bse["const"])
    alpha_tstat = float(tvalues["const"])
    alpha_pvalue = float(pvalues["const"])
    alpha_ci_lower = float(conf_int.loc["const", "lower"])
    alpha_ci_upper = float(conf_int.loc["const", "upper"])
    alpha_annualized = alpha * periods_per_year

    betas = params.loc[list(factor_names)].astype(float)
    betas.name = "beta"
    betas_se = bse.loc[list(factor_names)].astype(float)
    betas_se.name = "se"
    betas_tstat = tvalues.loc[list(factor_names)].astype(float)
    betas_tstat.name = "t-stat"
    betas_pvalue = pvalues.loc[list(factor_names)].astype(float)
    betas_pvalue.name = "p-value"
    betas_ci = conf_int.loc[list(factor_names), ["lower", "upper"]].astype(float)

    residuals = pd.Series(np.asarray(res.resid), index=y.index, name="residuals")
    fitted = pd.Series(np.asarray(res.fittedvalues), index=y.index, name="fitted")

    f_stat = float(res.fvalue) if res.fvalue is not None else float("nan")
    f_pvalue = float(res.f_pvalue) if res.f_pvalue is not None else float("nan")

    return RegressionResult(
        alpha=alpha,
        alpha_annualized=alpha_annualized,
        alpha_se=alpha_se,
        alpha_tstat=alpha_tstat,
        alpha_pvalue=alpha_pvalue,
        alpha_ci_lower=alpha_ci_lower,
        alpha_ci_upper=alpha_ci_upper,
        betas=betas,
        betas_se=betas_se,
        betas_tstat=betas_tstat,
        betas_pvalue=betas_pvalue,
        betas_ci=betas_ci,
        r_squared=float(res.rsquared),
        r_squared_adj=float(res.rsquared_adj),
        f_statistic=f_stat,
        f_pvalue=f_pvalue,
        n_obs=int(res.nobs),
        df_resid=int(res.df_resid),
        aic=float(res.aic),
        bic=float(res.bic),
        log_likelihood=float(res.llf),
        cov_type=cov_type,
        periods_per_year=int(periods_per_year),
        factor_names=factor_names,
        model_name=model_name,
        sample_start=pd.Timestamp(y.index.min()),
        sample_end=pd.Timestamp(y.index.max()),
        residuals=residuals,
        fitted=fitted,
        raw_result=res,
    )


# ---------------------------------------------------------------------------
# Preset wrappers
# ---------------------------------------------------------------------------


def capm(returns: ReturnsLike, factors: FactorsLike, **kwargs: Any) -> RegressionResult:
    """Run a CAPM regression: r_i = alpha + beta * (Mkt-RF) + e.

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset.
    factors : FactorsLike
        DataFrame that contains a ``"Mkt-RF"`` column.
    **kwargs
        Forwarded to :func:`run_regression` (e.g. ``cov_type``,
        ``hac_lags``, ``periods_per_year``).

    Returns
    -------
    RegressionResult
        Fitted CAPM regression.

    Raises
    ------
    ValueError
        If the ``"Mkt-RF"`` column is missing from ``factors``.

    Example
    -------
    >>> capm(returns, ff_factors).alpha_annualized
    0.0214
    """
    kwargs.pop("model_name", None)
    subset = _select_factor_subset(factors, ("Mkt-RF",), "CAPM")
    return run_regression(returns, subset, model_name="CAPM", **kwargs)


def ff3(returns: ReturnsLike, factors: FactorsLike, **kwargs: Any) -> RegressionResult:
    """Run the Fama-French 3-factor regression (Mkt-RF, SMB, HML).

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset.
    factors : FactorsLike
        DataFrame containing the FF3 factor columns.
    **kwargs
        Forwarded to :func:`run_regression`.

    Returns
    -------
    RegressionResult
        Fitted FF3 regression.

    Raises
    ------
    ValueError
        If any FF3 factor column is missing.

    Example
    -------
    >>> ff3(returns, ff_factors).betas
    Mkt-RF    1.02
    SMB       0.31
    HML      -0.18
    Name: beta, dtype: float64
    """
    kwargs.pop("model_name", None)
    subset = _select_factor_subset(factors, tuple(FF3_FACTORS), "FF3")
    return run_regression(returns, subset, model_name="FF3", **kwargs)


def ff5(returns: ReturnsLike, factors: FactorsLike, **kwargs: Any) -> RegressionResult:
    """Run the Fama-French 5-factor regression (Mkt-RF, SMB, HML, RMW, CMA).

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset.
    factors : FactorsLike
        DataFrame containing the FF5 factor columns.
    **kwargs
        Forwarded to :func:`run_regression`.

    Returns
    -------
    RegressionResult
        Fitted FF5 regression.

    Raises
    ------
    ValueError
        If any FF5 factor column is missing.

    Example
    -------
    >>> ff5(returns, ff_factors).r_squared
    0.91
    """
    kwargs.pop("model_name", None)
    subset = _select_factor_subset(factors, tuple(FF5_FACTORS), "FF5")
    return run_regression(returns, subset, model_name="FF5", **kwargs)


def carhart4(returns: ReturnsLike, factors: FactorsLike, **kwargs: Any) -> RegressionResult:
    """Run the Carhart 4-factor regression (FF3 + Momentum).

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset.
    factors : FactorsLike
        DataFrame containing the Carhart-4 factor columns.
    **kwargs
        Forwarded to :func:`run_regression`.

    Returns
    -------
    RegressionResult
        Fitted Carhart-4 regression.

    Raises
    ------
    ValueError
        If any required factor column is missing.

    Example
    -------
    >>> carhart4(returns, factors).betas["Mom"]
    0.42
    """
    kwargs.pop("model_name", None)
    subset = _select_factor_subset(factors, tuple(CARHART4_FACTORS), "Carhart4")
    return run_regression(returns, subset, model_name="Carhart4", **kwargs)


def ff6(returns: ReturnsLike, factors: FactorsLike, **kwargs: Any) -> RegressionResult:
    """Run the Fama-French 6-factor regression (FF5 + Momentum).

    Args
    ----
    returns : ReturnsLike
        Excess-return series of the test asset.
    factors : FactorsLike
        DataFrame containing the FF6 factor columns.
    **kwargs
        Forwarded to :func:`run_regression`.

    Returns
    -------
    RegressionResult
        Fitted FF6 regression.

    Raises
    ------
    ValueError
        If any FF6 factor column is missing.

    Example
    -------
    >>> ff6(returns, factors).alpha_annualized
    0.018
    """
    kwargs.pop("model_name", None)
    subset = _select_factor_subset(factors, tuple(FF6_FACTORS), "FF6")
    return run_regression(returns, subset, model_name="FF6", **kwargs)


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def compare_models(results: dict[str, RegressionResult]) -> pd.DataFrame:
    """Build a side-by-side comparison table of fitted regressions.

    The table mirrors academic style: each coefficient row shows the point
    estimate with significance stars; the row immediately below shows the
    standard error in parentheses. Diagnostic rows (R-squared, AIC, BIC, N)
    appear at the bottom.

    Args
    ----
    results : dict[str, RegressionResult]
        Mapping from model label (column header) to fitted result.

    Returns
    -------
    pandas.DataFrame
        Comparison table with the union of factor names across models.

    Raises
    ------
    ValueError
        If ``results`` is empty.

    Example
    -------
    >>> compare_models({"CAPM": capm_res, "FF3": ff3_res})
                    CAPM         FF3
    alpha          0.21**     0.18*
                  (0.09)     (0.10)
    alpha_t          2.33       1.80
    Mkt-RF         1.02***    1.01***
                  (0.04)     (0.04)
    ...
    """
    if not results:
        raise ValueError("`results` must contain at least one RegressionResult.")

    # Preserve factor order across the union.
    factor_order: list[str] = []
    seen: set[str] = set()
    for res in results.values():
        for name in res.factor_names:
            if name not in seen:
                factor_order.append(name)
                seen.add(name)

    columns = list(results.keys())
    rows: dict[str, dict[str, str]] = {}
    row_order: list[str] = []

    def _add_row(label: str, values: dict[str, str]) -> None:
        rows[label] = values
        row_order.append(label)

    # Alpha and alpha t-stat.
    _add_row(
        "alpha",
        {
            name: f"{res.alpha:.4f}{_significance_stars(res.alpha_pvalue)}"
            for name, res in results.items()
        },
    )
    _add_row(
        "alpha_se",
        {name: f"({res.alpha_se:.4f})" for name, res in results.items()},
    )
    _add_row(
        "alpha_t",
        {name: f"{res.alpha_tstat:.2f}" for name, res in results.items()},
    )

    # Factor coefficients.
    for factor in factor_order:
        coef_row: dict[str, str] = {}
        se_row: dict[str, str] = {}
        for name, res in results.items():
            if factor in res.factor_names:
                coef = float(res.betas[factor])
                pval = float(res.betas_pvalue[factor])
                se = float(res.betas_se[factor])
                coef_row[name] = f"{coef:.4f}{_significance_stars(pval)}"
                se_row[name] = f"({se:.4f})"
            else:
                coef_row[name] = ""
                se_row[name] = ""
        _add_row(factor, coef_row)
        _add_row(f"{factor}_se", se_row)

    # Diagnostics.
    _add_row(
        "R^2",
        {name: f"{res.r_squared:.4f}" for name, res in results.items()},
    )
    _add_row(
        "Adj R^2",
        {name: f"{res.r_squared_adj:.4f}" for name, res in results.items()},
    )
    _add_row(
        "AIC",
        {name: f"{res.aic:.2f}" for name, res in results.items()},
    )
    _add_row(
        "BIC",
        {name: f"{res.bic:.2f}" for name, res in results.items()},
    )
    _add_row(
        "N",
        {name: f"{res.n_obs}" for name, res in results.items()},
    )

    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return table.loc[row_order]
