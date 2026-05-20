"""Rolling factor regressions using statsmodels RollingOLS.

Returns time-varying alpha, betas, R squared, and confidence bands.
Values are as-of T (inclusive); call .shift(1) before using as tradable
signals to avoid lookahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence  # noqa: F401  (kept for downstream type hints)

import numpy as np
import pandas as pd
import scipy.stats
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from factorlab._typing import ReturnsLike, FactorsLike
from factorlab._validation import ensure_series, ensure_dataframe, align_inner


@dataclass(frozen=True)
class RollingResult:
    """Container for rolling-regression output.

    Attributes:
        params: Rolling coefficient estimates. Index is the date axis;
            columns are ``['const'] + factor_names``.
        bse: Rolling vanilla-OLS standard errors, same shape as ``params``.
        tvalues: Rolling t-statistics, same shape as ``params``.
        pvalues: Rolling two-sided p-values, same shape as ``params``.
        r_squared: Rolling R squared indexed by date.
        window: Window length (in observations) used to fit each regression.
        min_nobs: Minimum number of observations required to emit an
            estimate at a given timestamp.
        confidence: Two-sided confidence level used by :meth:`ci_band`
            (e.g. ``0.95``).
        factor_names: Tuple of factor column names in regressor order
            (excluding the intercept).
        full_sample_betas: Coefficients from a single full-sample OLS fit
            over the aligned input. Useful as plotting reference lines.

    Notes:
        Values at timestamp T use observations in ``[T - window + 1, T]``
        inclusive. For tradable signals call ``.shift(1)`` on
        :attr:`params` to remove lookahead.
    """

    params: pd.DataFrame
    bse: pd.DataFrame
    tvalues: pd.DataFrame
    pvalues: pd.DataFrame
    r_squared: pd.Series
    window: int
    min_nobs: int
    confidence: float
    factor_names: tuple[str, ...]
    full_sample_betas: pd.Series

    def ci_band(self, factor: str) -> pd.DataFrame:
        """Two-sided normal confidence band for one coefficient.

        Args:
            factor: Column name in :attr:`params` to band. Use ``'const'``
                for the rolling intercept (alpha).

        Returns:
            DataFrame indexed by date with columns ``['lower', 'upper']``
            representing ``beta_t +/- z * se_t`` where ``z`` is the
            standard-normal quantile implied by :attr:`confidence`.

        Raises:
            KeyError: If ``factor`` is not in :attr:`params` columns.

        Example:
            >>> band = result.ci_band("Mkt-RF")
            >>> band[["lower", "upper"]].tail()
        """
        z = scipy.stats.norm.ppf(0.5 + self.confidence / 2)
        beta = self.params[factor]
        se = self.bse[factor]
        return pd.DataFrame({"lower": beta - z * se, "upper": beta + z * se})

    def annualized_alpha(self, periods_per_year: int = 12) -> pd.Series:
        """Rolling intercept (alpha) annualized by simple scaling.

        Args:
            periods_per_year: Observations per year (12 for monthly,
                252 for daily, 52 for weekly).

        Returns:
            Series of ``const * periods_per_year`` indexed by date.
        """
        return self.params["const"] * periods_per_year

    def annualized_alpha_se(self, periods_per_year: int = 12) -> pd.Series:
        """Standard error of the annualized rolling alpha.

        Args:
            periods_per_year: Observations per year (12 for monthly,
                252 for daily, 52 for weekly).

        Returns:
            Series of ``bse_const * periods_per_year`` indexed by date.
        """
        return self.bse["const"] * periods_per_year


def rolling_regression(
    returns: ReturnsLike,
    factors: FactorsLike,
    window: int = 36,
    min_nobs: int | None = None,
    confidence: float = 0.95,
) -> RollingResult:
    """Fit a rolling-window OLS factor regression.

    The dependent series is regressed on the factor matrix over a moving
    window of ``window`` observations. At each timestamp ``T`` the fit uses
    observations in ``[T - window + 1, T]`` inclusive; for tradable use
    call ``.shift(1)`` on the returned :attr:`RollingResult.params` to
    remove lookahead.

    Args:
        returns: Dependent return series (e.g. an excess-return Series).
        factors: Factor matrix; one column per regressor.
        window: Rolling-window length in observations. Defaults to ``36``
            (monthly convention used by Morningstar and much of the
            academic literature).
        min_nobs: Minimum non-null observations required to produce an
            estimate at a given timestamp. ``None`` (the default) sets
            ``min_nobs = window`` so every emitted estimate uses a full,
            consistent window with no expanding warm-up phase.
        confidence: Two-sided confidence level stored on the result and
            used by :meth:`RollingResult.ci_band`. Defaults to ``0.95``.

    Returns:
        RollingResult with rolling ``params``, ``bse``, ``tvalues``,
        ``pvalues``, and ``r_squared``, plus a full-sample beta vector
        for reference lines.

    Raises:
        ValueError: If ``window`` is not strictly greater than the number
            of regressors plus one (insufficient degrees of freedom).

    Notes:
        ``cov_type='HAC'`` (Newey-West) is **not** supported by
        :class:`statsmodels.regression.rolling.RollingOLS` in statsmodels
        0.14; the returned standard errors are vanilla OLS. For
        HAC-adjusted inference, refit static OLS on chosen sub-samples
        with ``cov_type='HAC'`` separately.

    Example:
        >>> from factorlab.rolling import rolling_regression
        >>> result = rolling_regression(excess_ret, ff3, window=60)
        >>> tradable_betas = result.params.shift(1)
    """
    y = ensure_series(returns)
    X = ensure_dataframe(factors)
    y, X = align_inner(y, X)

    if window < X.shape[1] + 2:
        raise ValueError("window must exceed number of regressors + 1")

    min_nobs = min_nobs if min_nobs is not None else window

    X_const = sm.add_constant(X, has_constant="add")
    rres = RollingOLS(y, X_const, window=window, min_nobs=min_nobs).fit()

    params = pd.DataFrame(
        np.asarray(rres.params), index=X_const.index, columns=X_const.columns
    )
    bse = pd.DataFrame(
        np.asarray(rres.bse), index=X_const.index, columns=X_const.columns
    )
    tvalues = pd.DataFrame(
        np.asarray(rres.tvalues), index=X_const.index, columns=X_const.columns
    )
    pvalues = pd.DataFrame(
        np.asarray(rres.pvalues), index=X_const.index, columns=X_const.columns
    )
    r_squared = pd.Series(
        np.asarray(rres.rsquared), index=X_const.index, name="r_squared"
    )

    full_sample_betas = sm.OLS(y, X_const, missing="drop").fit().params

    return RollingResult(
        params=params,
        bse=bse,
        tvalues=tvalues,
        pvalues=pvalues,
        r_squared=r_squared,
        window=window,
        min_nobs=min_nobs,
        confidence=confidence,
        factor_names=tuple(X.columns),
        full_sample_betas=full_sample_betas,
    )


def rolling_alpha(
    returns: ReturnsLike,
    factors: FactorsLike,
    window: int = 36,
    min_nobs: int | None = None,
    periods_per_year: int = 12,
) -> pd.Series:
    """Convenience wrapper returning the annualized rolling intercept.

    Args:
        returns: Dependent return series.
        factors: Factor matrix.
        window: Rolling-window length. Defaults to ``36``.
        min_nobs: Minimum observations per fit. ``None`` defaults to
            ``window``.
        periods_per_year: Annualization factor (12 monthly, 252 daily,
            52 weekly).

    Returns:
        Series of annualized rolling alpha indexed by date. Values are
        as-of T inclusive; ``.shift(1)`` for tradable use.

    Raises:
        ValueError: Propagated from :func:`rolling_regression` if
            ``window`` is too small.

    Example:
        >>> alpha = rolling_alpha(excess_ret, ff3, window=36)
    """
    result = rolling_regression(
        returns, factors, window=window, min_nobs=min_nobs
    )
    return result.annualized_alpha(periods_per_year=periods_per_year)


def rolling_beta(
    returns: ReturnsLike,
    factors: FactorsLike,
    factor_name: str = "Mkt-RF",
    window: int = 36,
    min_nobs: int | None = None,
) -> pd.Series:
    """Convenience wrapper returning one factor's rolling beta.

    Args:
        returns: Dependent return series.
        factors: Factor matrix; must contain a column named
            ``factor_name``.
        factor_name: Column in ``factors`` to extract. Defaults to
            ``'Mkt-RF'`` (market excess return).
        window: Rolling-window length. Defaults to ``36``.
        min_nobs: Minimum observations per fit. ``None`` defaults to
            ``window``.

    Returns:
        Series of rolling betas on ``factor_name`` indexed by date.
        Values are as-of T inclusive; ``.shift(1)`` for tradable use.

    Raises:
        KeyError: If ``factor_name`` is not a column of ``factors``.
        ValueError: Propagated from :func:`rolling_regression` if
            ``window`` is too small.

    Example:
        >>> beta_mkt = rolling_beta(excess_ret, ff3, "Mkt-RF", window=36)
    """
    X = ensure_dataframe(factors)
    if factor_name not in X.columns:
        raise KeyError(
            f"factor_name {factor_name!r} not in factors columns: "
            f"{list(X.columns)!r}"
        )
    result = rolling_regression(returns, X, window=window, min_nobs=min_nobs)
    return result.params[factor_name].rename(factor_name)


def rolling_r_squared(
    returns: ReturnsLike,
    factors: FactorsLike,
    window: int = 36,
    min_nobs: int | None = None,
) -> pd.Series:
    """Convenience wrapper returning rolling R squared.

    Args:
        returns: Dependent return series.
        factors: Factor matrix.
        window: Rolling-window length. Defaults to ``36``.
        min_nobs: Minimum observations per fit. ``None`` defaults to
            ``window``.

    Returns:
        Series of rolling R squared indexed by date. Values are as-of T
        inclusive; ``.shift(1)`` for tradable use.

    Raises:
        ValueError: Propagated from :func:`rolling_regression` if
            ``window`` is too small.

    Example:
        >>> r2 = rolling_r_squared(excess_ret, ff3, window=36)
    """
    result = rolling_regression(returns, factors, window=window, min_nobs=min_nobs)
    return result.r_squared
