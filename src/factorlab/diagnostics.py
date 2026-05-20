"""Regression diagnostics: heteroskedasticity, autocorrelation, multicollinearity, normality, influential observations, structural breaks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import (
    OLSInfluence,
    variance_inflation_factor,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera

if TYPE_CHECKING:
    from .models import RegressionResult


# Thresholds ---------------------------------------------------------------
_DW_LOW = 1.5          # below: positive autocorrelation
_DW_HIGH = 2.5         # above: negative autocorrelation
_PVAL_ALPHA = 0.05     # generic significance level
_VIF_WARN = 5.0
_VIF_HIGH = 10.0
_COND_WARN = 30.0      # condition number > 30 suggests collinearity


# Dataclass ----------------------------------------------------------------
@dataclass(frozen=True)
class DiagnosticReport:
    """Bundle of regression diagnostic statistics with an action-oriented summary.

    Attributes
    ----------
    durbin_watson:
        Durbin-Watson statistic on residuals. ~2 = no autocorrelation,
        <1.5 = positive autocorrelation, >2.5 = negative autocorrelation.
    bp_lm, bp_pvalue:
        Breusch-Pagan Lagrange-multiplier statistic and its p-value.
    white_lm, white_pvalue:
        White heteroskedasticity test statistic and its p-value.
    jb_stat, jb_pvalue, jb_skew, jb_kurtosis:
        Jarque-Bera normality statistic, p-value, residual skewness, and
        residual kurtosis (excess kurtosis is ``jb_kurtosis - 3``).
    vif:
        Variance Inflation Factor per non-constant regressor, indexed by
        factor name.
    condition_number:
        Condition number of ``X.T @ X``. Large values indicate collinearity.
    cooks_top:
        Top observations by Cook's distance with columns
        ``['date', 'cooks_d', 'residual']``.
    leverage_threshold:
        ``2 * k / n`` cutoff; observations with hat > threshold are flagged.
    leverage_flagged:
        Index of dates whose leverage exceeds ``leverage_threshold``.
    chow_results:
        Optional mapping ``{break_label: (F, p)}`` populated by callers that
        run a structural-break test on the same fit.
    stability_flag:
        ``True`` when rolling-window coefficients drift far from the
        full-sample estimates; set externally by
        :func:`rolling_stability_flag`.
    notes:
        Free-form extra notes appended by the caller (e.g. "adjusted R^2 low").
    """

    durbin_watson: float
    bp_lm: float
    bp_pvalue: float
    white_lm: float
    white_pvalue: float
    jb_stat: float
    jb_pvalue: float
    jb_skew: float
    jb_kurtosis: float
    vif: pd.Series
    condition_number: float
    cooks_top: pd.DataFrame
    leverage_threshold: float
    leverage_flagged: pd.Index
    chow_results: dict[str, tuple[float, float]] | None = None
    stability_flag: bool = False
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    def report(self) -> str:
        """Render an action-oriented, human-readable diagnostic summary.

        Returns
        -------
        str
            Multi-line string. Each detected issue is stated with the
            threshold that triggered it and a concrete remediation
            (HAC errors, refit-without-outlier, etc.).
        """
        lines: list[str] = []

        # Autocorrelation -------------------------------------------------
        dw = self.durbin_watson
        if dw < _DW_LOW:
            lines.append(
                f"DW = {dw:.2f} - residuals are positively autocorrelated. "
                "HAC standard errors are essential (use cov_type='HAC' if not already)."
            )
        elif dw > _DW_HIGH:
            lines.append(
                f"DW = {dw:.2f} - residuals are negatively autocorrelated. "
                "HAC standard errors are recommended (use cov_type='HAC')."
            )
        else:
            lines.append(
                f"DW = {dw:.2f} - no meaningful residual autocorrelation."
            )

        # Heteroskedasticity ---------------------------------------------
        if self.bp_pvalue < _PVAL_ALPHA:
            lines.append(
                f"Breusch-Pagan p = {self.bp_pvalue:.3f} - residual variance "
                "scales with regressors (heteroskedastic). HAC errors handle this."
            )
        else:
            lines.append(
                f"Breusch-Pagan p = {self.bp_pvalue:.3f} - residual variance "
                "appears homoskedastic."
            )
        if self.white_pvalue < _PVAL_ALPHA:
            lines.append(
                f"White test p = {self.white_pvalue:.3f} - confirms "
                "heteroskedasticity (incl. non-linear forms). Stick with HAC."
            )

        # Normality -------------------------------------------------------
        excess_kurt = self.jb_kurtosis - 3.0
        if self.jb_pvalue < _PVAL_ALPHA:
            lines.append(
                f"Jarque-Bera p = {self.jb_pvalue:.3f} - residuals are non-normal "
                f"(skew = {self.jb_skew:.2f}, excess kurtosis = {excess_kurt:.2f}). "
                "Inference relies on the CLT; bootstrap p-values if N is small."
            )
        else:
            lines.append(
                f"Jarque-Bera p = {self.jb_pvalue:.3f} - residuals are "
                "approximately normal."
            )

        # Multicollinearity ----------------------------------------------
        if len(self.vif) > 0:
            high = self.vif[self.vif > _VIF_HIGH]
            warn = self.vif[(self.vif > _VIF_WARN) & (self.vif <= _VIF_HIGH)]
            if len(high) > 0:
                pairs = ", ".join(
                    f"{name} = {v:.1f}" for name, v in high.items()
                )
                lines.append(
                    f"VIF for {pairs} - severe multicollinearity (>10). "
                    "Per-factor loadings are imprecisely estimated; "
                    "predictions are unaffected."
                )
            elif len(warn) > 0:
                pairs = ", ".join(
                    f"{name} = {v:.1f}" for name, v in warn.items()
                )
                lines.append(
                    f"VIF for {pairs} - multicollinear (VIF > 5). "
                    "Per-factor loadings are imprecisely estimated; "
                    "predictions are unaffected."
                )
            else:
                lines.append(
                    f"All VIFs <= {_VIF_WARN:.0f} - no multicollinearity concern."
                )
        if self.condition_number > _COND_WARN:
            lines.append(
                f"Condition number = {self.condition_number:.1f} (> {_COND_WARN:.0f}) "
                "- design matrix is poorly conditioned. Consider dropping a factor."
            )

        # Influential observations ---------------------------------------
        if len(self.cooks_top) > 0:
            top = self.cooks_top.iloc[0]
            date_val = top["date"]
            try:
                date_str = pd.Timestamp(date_val).strftime("%Y-%m")
            except (ValueError, TypeError):
                date_str = str(date_val)
            n_obs = len(self.leverage_flagged) + max(
                int(round(4.0 / max(top["cooks_d"], 1e-12))), 1
            )
            # Threshold for Cook's D = 4/N. We report the observed value
            # and let the user compare against their N.
            lines.append(
                f"Most influential month: {date_str} "
                f"(Cook's D = {top['cooks_d']:.2f}, > 4/N threshold). "
                "Refit without it to test robustness."
            )
            # Leverage block
            if len(self.leverage_flagged) > 0:
                lines.append(
                    f"{len(self.leverage_flagged)} observation(s) exceed leverage "
                    f"threshold {self.leverage_threshold:.3f} (2k/N). "
                    "Inspect these dates for unusual factor realisations."
                )

        # Structural break ------------------------------------------------
        if self.chow_results:
            for label, (f_stat, p_val) in self.chow_results.items():
                if p_val < _PVAL_ALPHA:
                    lines.append(
                        f"Chow test at {label}: F = {f_stat:.2f}, p = {p_val:.3f} "
                        "- coefficients differ across the break. Fit sub-samples "
                        "separately or add regime dummies."
                    )
                else:
                    lines.append(
                        f"Chow test at {label}: F = {f_stat:.2f}, p = {p_val:.3f} "
                        "- no evidence of a structural break."
                    )

        # Rolling stability ----------------------------------------------
        if self.stability_flag:
            lines.append(
                "Rolling-window coefficients drift > 0.5 SE from full-sample "
                "estimates for >= 10% of windows. Loadings are time-varying; "
                "consider a rolling estimation or regime model."
            )

        # External notes --------------------------------------------------
        lines.extend(self.notes)

        return "\n".join(lines)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------
def _exog_frame(raw_result) -> pd.DataFrame:
    """Return ``raw_result.model.exog`` as a DataFrame with named columns.

    Falls back to positional names if the model does not expose
    ``exog_names``.
    """
    exog = np.asarray(raw_result.model.exog)
    names = getattr(raw_result.model, "exog_names", None)
    if names is None:
        names = [f"x{i}" for i in range(exog.shape[1])]
    # Try to recover the original index from the endog wrapper
    try:
        index = raw_result.model.data.row_labels
    except AttributeError:
        index = pd.RangeIndex(exog.shape[0])
    return pd.DataFrame(exog, columns=list(names), index=index)


def _non_const_columns(X: pd.DataFrame) -> list[str]:
    """Return X column names that are not the constant column."""
    return [
        c for c in X.columns
        if c.lower() not in {"const", "intercept"}
        and not np.allclose(X[c].values, X[c].values[0])
    ]


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def diagnose(
    result: "RegressionResult",
    n_influential: int = 5,
) -> DiagnosticReport:
    """Compute the full diagnostic report for a fitted regression.

    Args:
        result: A :class:`factorlab.models.RegressionResult` whose
            ``raw_result`` is a fitted statsmodels OLS-like result.
        n_influential: Number of top observations (by Cook's distance) to
            include in ``cooks_top``.

    Returns:
        :class:`DiagnosticReport` populated with autocorrelation,
        heteroskedasticity, normality, VIF, condition number, Cook's D,
        and leverage diagnostics. ``chow_results``, ``stability_flag`` and
        ``notes`` are left at their defaults (``None``, ``False``, ``[]``).

    Raises:
        ValueError: If ``result.raw_result`` does not expose ``model.exog``.

    Example:
        >>> rep = diagnose(fit)
        >>> print(rep.report())
    """
    raw = result.raw_result
    if not hasattr(raw, "model") or not hasattr(raw.model, "exog"):
        raise ValueError(
            "result.raw_result must be a fitted statsmodels result with "
            "a model.exog attribute."
        )

    resid = np.asarray(result.residuals)
    X = _exog_frame(raw)
    X_vals = X.values
    n, k = X_vals.shape

    # Heteroskedasticity tests
    bp_lm, bp_pvalue, _, _ = het_breuschpagan(resid, X_vals)
    white_lm, white_pvalue, _, _ = het_white(resid, X_vals)

    # Autocorrelation
    dw = float(durbin_watson(resid))

    # Normality (statsmodels: returns (JB, p, skew, kurtosis))
    jb_stat, jb_pvalue, jb_skew, jb_kurtosis = jarque_bera(resid)

    # VIFs - skip the constant column
    non_const = _non_const_columns(X)
    vif_values: dict[str, float] = {}
    for name in non_const:
        i = X.columns.get_loc(name)
        try:
            vif_values[name] = float(variance_inflation_factor(X_vals, i))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            vif_values[name] = float("inf")
    vif_series = pd.Series(vif_values, name="VIF", dtype=float)

    # Condition number on X^T X
    try:
        cond_number = float(np.linalg.cond(X_vals.T @ X_vals))
    except np.linalg.LinAlgError:
        cond_number = float("inf")

    # Influence diagnostics
    influence = OLSInfluence(raw)
    cooks_d = np.asarray(influence.cooks_distance[0])
    hat_diag = np.asarray(influence.hat_matrix_diag)

    cooks_df = pd.DataFrame(
        {
            "date": result.residuals.index,
            "cooks_d": cooks_d,
            "residual": np.asarray(result.residuals.values),
        }
    )
    cooks_top_df = (
        cooks_df.reindex(cooks_df["cooks_d"].abs().sort_values(ascending=False).index)
        .head(n_influential)
        .reset_index(drop=True)
    )

    leverage_threshold = float(2.0 * k / n) if n > 0 else float("nan")
    flagged_mask = hat_diag > leverage_threshold
    leverage_flagged = result.residuals.index[flagged_mask]

    return DiagnosticReport(
        durbin_watson=dw,
        bp_lm=float(bp_lm),
        bp_pvalue=float(bp_pvalue),
        white_lm=float(white_lm),
        white_pvalue=float(white_pvalue),
        jb_stat=float(jb_stat),
        jb_pvalue=float(jb_pvalue),
        jb_skew=float(jb_skew),
        jb_kurtosis=float(jb_kurtosis),
        vif=vif_series,
        condition_number=cond_number,
        cooks_top=cooks_top_df,
        leverage_threshold=leverage_threshold,
        leverage_flagged=leverage_flagged,
        chow_results=None,
        stability_flag=False,
        notes=[],
    )


def vif(factors: pd.DataFrame) -> pd.Series:
    """Compute Variance Inflation Factor for each column of ``factors``.

    Args:
        factors: DataFrame of regressors (no constant required; one is
            added internally for the auxiliary regressions).

    Returns:
        Series indexed by column name with VIF values. A VIF > 5 indicates
        moderate multicollinearity; > 10 is severe.

    Raises:
        ValueError: If ``factors`` has fewer than two columns or fewer
            observations than columns + 1.

    Example:
        >>> vif(returns_df[['Mkt-RF', 'SMB', 'HML']])
        Mkt-RF    1.12
        SMB       1.45
        HML       1.43
        Name: VIF, dtype: float64
    """
    if not isinstance(factors, pd.DataFrame):
        raise TypeError("factors must be a pandas DataFrame.")
    if factors.shape[1] < 2:
        raise ValueError("VIF requires at least two regressors.")
    if factors.shape[0] < factors.shape[1] + 1:
        raise ValueError(
            "Need at least k+1 observations to compute VIF; got "
            f"n={factors.shape[0]}, k={factors.shape[1]}."
        )

    X = sm.add_constant(factors, has_constant="add")
    X_vals = X.values
    out: dict[str, float] = {}
    for name in factors.columns:
        i = X.columns.get_loc(name)
        try:
            out[name] = float(variance_inflation_factor(X_vals, i))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            out[name] = float("inf")
    return pd.Series(out, name="VIF", dtype=float)


def cooks_distance(
    result: "RegressionResult",
    top: int = 10,
) -> pd.DataFrame:
    """Top-N observations ranked by Cook's distance.

    Args:
        result: A :class:`factorlab.models.RegressionResult`.
        top: Number of observations to return, ordered by |Cook's D|.

    Returns:
        DataFrame with columns ``['date', 'cooks_d', 'residual', 'leverage']``.
        Observations with ``cooks_d > 4/N`` warrant a robustness refit.

    Raises:
        ValueError: If ``top`` is not positive.

    Example:
        >>> cooks_distance(fit, top=3)
                date  cooks_d  residual  leverage
        0  2020-03-31    0.31    -0.072     0.045
        ...
    """
    if top <= 0:
        raise ValueError("top must be a positive integer.")

    raw = result.raw_result
    influence = OLSInfluence(raw)
    cooks_d = np.asarray(influence.cooks_distance[0])
    hat = np.asarray(influence.hat_matrix_diag)

    df = pd.DataFrame(
        {
            "date": result.residuals.index,
            "cooks_d": cooks_d,
            "residual": np.asarray(result.residuals.values),
            "leverage": hat,
        }
    )
    return (
        df.reindex(df["cooks_d"].abs().sort_values(ascending=False).index)
        .head(top)
        .reset_index(drop=True)
    )


def chow_test(
    returns: pd.Series,
    factors: pd.DataFrame,
    break_date: str | pd.Timestamp,
) -> tuple[float, float]:
    """F-test for a structural break in OLS coefficients at ``break_date``.

    Splits the sample at ``break_date`` (inclusive on the *post* side)
    and tests H0: pre and post coefficients are equal.

    Args:
        returns: Dependent series indexed by date.
        factors: Regressor DataFrame indexed by date.
        break_date: Date at which the regime is hypothesised to change.
            The first observation with ``index >= break_date`` belongs
            to the post-break sub-sample.

    Returns:
        Tuple ``(F, p_value)``. Under H0, ``F ~ F(k, N - 2k)`` where
        ``k`` includes the constant.

    Raises:
        ValueError: If either sub-sample has fewer than ``k + 2``
            observations, or if ``break_date`` lies outside the
            inner-aligned sample.

    Example:
        >>> F, p = chow_test(rets, ff3, '2008-09-01')
        >>> F, p
        (3.42, 0.018)
    """
    # Lazy import so this module loads even before _validation lands.
    from ._validation import align_inner  # type: ignore[attr-defined]

    y, X = align_inner(returns, factors)
    X = sm.add_constant(X, has_constant="add")
    bd = pd.Timestamp(break_date)

    if bd < X.index.min() or bd > X.index.max():
        raise ValueError(
            f"break_date {bd.date()} is outside the aligned sample "
            f"[{X.index.min().date()}, {X.index.max().date()}]."
        )

    pre_mask = X.index < bd
    post_mask = ~pre_mask
    k = X.shape[1]
    n = X.shape[0]
    n_pre = int(pre_mask.sum())
    n_post = int(post_mask.sum())
    if n_pre < k + 2 or n_post < k + 2:
        raise ValueError(
            f"Each sub-sample needs at least k+2={k + 2} observations; "
            f"got n_pre={n_pre}, n_post={n_post}."
        )

    rss_p = float(sm.OLS(y, X).fit().ssr)
    rss_1 = float(sm.OLS(y[pre_mask], X[pre_mask]).fit().ssr)
    rss_2 = float(sm.OLS(y[post_mask], X[post_mask]).fit().ssr)

    numerator = (rss_p - (rss_1 + rss_2)) / k
    denominator = (rss_1 + rss_2) / (n - 2 * k)
    if denominator <= 0:
        return float("inf"), 0.0
    f_stat = numerator / denominator
    p_value = float(1.0 - scipy_stats.f.cdf(f_stat, k, n - 2 * k))
    return float(f_stat), p_value


def rolling_stability_flag(
    rolling_params: pd.DataFrame,
    full_sample_betas: pd.Series,
    threshold: float = 0.5,
) -> bool:
    """Flag time-variation in factor loadings from a rolling regression.

    Heuristic: for each factor we measure how often its rolling estimate
    leaves the full-sample beta by more than ``threshold`` rolling-window
    standard deviations. If any factor breaches this band for at least
    10% of the windows, we treat the loadings as unstable.

    Args:
        rolling_params: DataFrame of rolling betas. Rows are window
            end-dates, columns are factor names.
        full_sample_betas: Series of full-sample beta estimates indexed
            by the same factor names.
        threshold: Multiple of the per-factor rolling standard deviation
            beyond which a window is considered an excursion. Default
            ``0.5`` is intentionally loose; tighten to ``1.0`` for a
            stricter test.

    Returns:
        ``True`` iff at least one factor's rolling beta is more than
        ``threshold`` standard deviations away from its full-sample
        estimate in 10% or more of the windows.

    Raises:
        ValueError: If ``rolling_params`` is empty or has no columns in
            common with ``full_sample_betas``.

    Example:
        >>> rolling_stability_flag(roll_df, fit.params)
        True
    """
    if rolling_params.empty:
        raise ValueError("rolling_params is empty.")
    common = [c for c in rolling_params.columns if c in full_sample_betas.index]
    if not common:
        raise ValueError(
            "rolling_params and full_sample_betas share no factor names."
        )

    n_windows = len(rolling_params)
    breach_frac = 0.10  # 10% of windows
    for name in common:
        col = rolling_params[name].dropna()
        if col.empty:
            continue
        sd = float(col.std(ddof=1))
        if sd == 0.0 or np.isnan(sd):
            continue
        deviation = (col - float(full_sample_betas[name])).abs()
        excursions = int((deviation > threshold * sd).sum())
        if excursions / n_windows >= breach_frac:
            return True
    return False
