"""Publication-quality regression tables. Side-by-side model comparison via
summary_col-style formatting."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from factorlab.models import RegressionResult  # type: ignore[import-untyped]


__all__ = [
    "regression_table",
    "compare_table",
    "coefficient_grid",
    "ascii_table",
    "latex_table",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _stars(pvalue: float) -> str:
    """Return ``***``/``**``/``*`` significance markers."""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return ""


def _hac_lag(result: RegressionResult) -> int | None:
    """Extract HAC lag from a fitted result, or ``None`` if not HAC."""
    if result.cov_type != "HAC":
        return None
    cov_kwds = getattr(result.raw_result, "cov_kwds", None) or {}
    lags = cov_kwds.get("maxlags")
    return int(lags) if lags is not None else None


def _factor_union(results: dict[str, RegressionResult]) -> list[str]:
    """Union of factor names across results, preserving first-seen order."""
    seen: set[str] = set()
    order: list[str] = []
    for res in results.values():
        for name in res.factor_names:
            if name not in seen:
                seen.add(name)
                order.append(name)
    return order


# ---------------------------------------------------------------------------
# Single-model table
# ---------------------------------------------------------------------------


def regression_table(
    result: RegressionResult, decimals: int = 4
) -> pd.DataFrame:
    """Build a one-model coefficient table with significance stars.

    The table includes one row per parameter: the per-period intercept, the
    annualized intercept, then every factor in ``result.factor_names``. The
    annualized-alpha row has no inference fields (only the point estimate).

    Args
    ----
    result : RegressionResult
        Fitted factor regression.
    decimals : int, default ``4``
        Number of decimals for all numeric columns.

    Returns
    -------
    pandas.DataFrame
        Table indexed by parameter name with columns ``['Coefficient',
        'SE', 't-stat', 'p-value', '95% CI lower', '95% CI upper',
        'Stars']``.

    Example
    -------
    >>> regression_table(ff3_result)
                          Coefficient      SE  t-stat  p-value  ...  Stars
    Alpha (per-period)        0.0021  0.0009    2.33    0.020  ...     **
    Alpha (annualized)        0.0252     NaN     NaN      NaN  ...
    Mkt-RF                    1.0200  0.0400   25.50    0.000  ...    ***
    ...
    """
    columns = [
        "Coefficient",
        "SE",
        "t-stat",
        "p-value",
        "95% CI lower",
        "95% CI upper",
        "Stars",
    ]

    rows: list[dict[str, object]] = []
    index: list[str] = []

    # Per-period alpha
    rows.append(
        {
            "Coefficient": round(result.alpha, decimals),
            "SE": round(result.alpha_se, decimals),
            "t-stat": round(result.alpha_tstat, decimals),
            "p-value": round(result.alpha_pvalue, decimals),
            "95% CI lower": round(result.alpha_ci_lower, decimals),
            "95% CI upper": round(result.alpha_ci_upper, decimals),
            "Stars": _stars(result.alpha_pvalue),
        }
    )
    index.append("Alpha (per-period)")

    # Annualized alpha (no inference - same significance as per-period)
    rows.append(
        {
            "Coefficient": round(result.alpha_annualized, decimals),
            "SE": float("nan"),
            "t-stat": float("nan"),
            "p-value": float("nan"),
            "95% CI lower": float("nan"),
            "95% CI upper": float("nan"),
            "Stars": _stars(result.alpha_pvalue),
        }
    )
    index.append("Alpha (annualized)")

    # Factor rows
    for factor in result.factor_names:
        coef = float(result.betas[factor])
        se = float(result.betas_se[factor])
        tstat = float(result.betas_tstat[factor])
        pval = float(result.betas_pvalue[factor])
        ci_lo = float(result.betas_ci.loc[factor, "lower"])
        ci_hi = float(result.betas_ci.loc[factor, "upper"])
        rows.append(
            {
                "Coefficient": round(coef, decimals),
                "SE": round(se, decimals),
                "t-stat": round(tstat, decimals),
                "p-value": round(pval, decimals),
                "95% CI lower": round(ci_lo, decimals),
                "95% CI upper": round(ci_hi, decimals),
                "Stars": _stars(pval),
            }
        )
        index.append(factor)

    return pd.DataFrame(rows, index=index, columns=columns)


# ---------------------------------------------------------------------------
# Side-by-side comparison
# ---------------------------------------------------------------------------


def compare_table(
    results: dict[str, RegressionResult], decimals: int = 4
) -> pd.DataFrame:
    """Build a side-by-side comparison table in academic-paper style.

    Each coefficient row shows the point estimate with a leading sign and
    significance stars; the row immediately below shows the standard error
    in parentheses. Diagnostic rows (R-squared, Adj R-squared, F, AIC, BIC,
    N) appear at the bottom.

    Args
    ----
    results : dict[str, RegressionResult]
        Mapping from model label (column header) to fitted result.
    decimals : int, default ``4``
        Number of decimals for all numeric values.

    Returns
    -------
    pandas.DataFrame
        Side-by-side comparison table. Missing factor/model combinations
        appear as empty strings.

    Raises
    ------
    ValueError
        If ``results`` is empty.

    Example
    -------
    >>> compare_table({"CAPM": capm_res, "FF3": ff3_res})
                       CAPM         FF3
    Alpha          +0.0021**   +0.0018*
    (Alpha SE)      (0.0009)    (0.0010)
    Mkt-RF         +1.0200***  +1.0100***
    ...
    """
    if not results:
        raise ValueError("`results` must contain at least one RegressionResult.")

    factor_order = _factor_union(results)
    columns = list(results.keys())

    rows: dict[str, dict[str, str]] = {}
    row_order: list[str] = []

    def _add(label: str, values: dict[str, str]) -> None:
        rows[label] = values
        row_order.append(label)

    # Alpha block
    _add(
        "Alpha",
        {
            name: f"{res.alpha:+.{decimals}f}{_stars(res.alpha_pvalue)}"
            for name, res in results.items()
        },
    )
    _add(
        "(Alpha SE)",
        {name: f"({res.alpha_se:.{decimals}f})" for name, res in results.items()},
    )

    # Factor blocks
    for factor in factor_order:
        coef_row: dict[str, str] = {}
        se_row: dict[str, str] = {}
        for name, res in results.items():
            if factor in res.factor_names:
                coef = float(res.betas[factor])
                se = float(res.betas_se[factor])
                pval = float(res.betas_pvalue[factor])
                coef_row[name] = f"{coef:+.{decimals}f}{_stars(pval)}"
                se_row[name] = f"({se:.{decimals}f})"
            else:
                coef_row[name] = ""
                se_row[name] = ""
        _add(factor, coef_row)
        _add(f"({factor} SE)", se_row)

    # Diagnostics
    _add(
        "R²",
        {name: f"{res.r_squared:.{decimals}f}" for name, res in results.items()},
    )
    _add(
        "Adj R²",
        {
            name: f"{res.r_squared_adj:.{decimals}f}"
            for name, res in results.items()
        },
    )
    _add(
        "F",
        {name: f"{res.f_statistic:.{decimals}f}" for name, res in results.items()},
    )
    _add(
        "AIC",
        {name: f"{res.aic:.{decimals}f}" for name, res in results.items()},
    )
    _add(
        "BIC",
        {name: f"{res.bic:.{decimals}f}" for name, res in results.items()},
    )
    _add("N", {name: f"{res.n_obs}" for name, res in results.items()})

    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return table.loc[row_order]


# ---------------------------------------------------------------------------
# Numeric coefficient grid (for heatmaps)
# ---------------------------------------------------------------------------


def coefficient_grid(
    results: dict[str, RegressionResult],
) -> pd.DataFrame:
    """Return raw coefficient values as a pure-numeric DataFrame.

    Useful for heatmap plotting or downstream numerical processing. Rows are
    factor names (union across models, preserving first-seen order); columns
    are model labels. Missing combinations are ``NaN``.

    Args
    ----
    results : dict[str, RegressionResult]
        Mapping from model label to fitted result.

    Returns
    -------
    pandas.DataFrame
        Numeric grid of factor loadings.

    Raises
    ------
    ValueError
        If ``results`` is empty.

    Example
    -------
    >>> coefficient_grid({"CAPM": capm_res, "FF3": ff3_res})
              CAPM    FF3
    Mkt-RF    1.02   1.01
    SMB        NaN   0.31
    HML        NaN  -0.18
    """
    if not results:
        raise ValueError("`results` must contain at least one RegressionResult.")

    factor_order = _factor_union(results)
    columns = list(results.keys())

    data: dict[str, list[float]] = {}
    for name, res in results.items():
        column_values: list[float] = []
        for factor in factor_order:
            if factor in res.factor_names:
                column_values.append(float(res.betas[factor]))
            else:
                column_values.append(float("nan"))
        data[name] = column_values

    return pd.DataFrame(data, index=factor_order, columns=columns)


# ---------------------------------------------------------------------------
# ASCII rendering
# ---------------------------------------------------------------------------


def ascii_table(result: RegressionResult, width: int = 80) -> str:
    """Render a single regression result as a plain-text ASCII table.

    The output uses only ASCII characters (``-``, ``=``, ``|``) for portability
    across terminals and notebooks. Header records the model name, sample
    dates, observation count, and HAC lag (when applicable). Footer carries
    the significance-star legend.

    Args
    ----
    result : RegressionResult
        Fitted factor regression.
    width : int, default ``80``
        Total width of the rendered table in characters.

    Returns
    -------
    str
        Multi-line ASCII string.

    Example
    -------
    >>> print(ascii_table(ff3_result))
    ================================================================================
    Factor Regression: FF3
    ...
    """
    sep_double = "=" * width
    sep_single = "-" * width

    header_lines = [
        sep_double,
        f"Factor Regression: {result.model_name}",
        sep_double,
        f"Sample        : {result.sample_start.date()} to {result.sample_end.date()}",
        f"Observations  : {result.n_obs}",
        f"Factors       : {', '.join(result.factor_names)}",
        f"Cov type      : {result.cov_type}",
    ]
    hac_lag = _hac_lag(result)
    if hac_lag is not None:
        header_lines.append(f"HAC lags      : {hac_lag}")
    header_lines.append(sep_single)

    # Column layout for the coefficient block.
    name_w = 22
    num_w = 10
    star_w = 5
    col_header = (
        f"{'Parameter':<{name_w}}"
        f"{'Coef':>{num_w}}"
        f"{'SE':>{num_w}}"
        f"{'t-stat':>{num_w}}"
        f"{'p-value':>{num_w}}"
        f"{'Sig':>{star_w}}"
    )

    body_lines: list[str] = [col_header, sep_single]

    def _fmt_row(
        name: str, coef: float, se: float, tstat: float, pval: float
    ) -> str:
        return (
            f"{name:<{name_w}}"
            f"{coef:>{num_w}.4f}"
            f"{se:>{num_w}.4f}"
            f"{tstat:>{num_w}.4f}"
            f"{pval:>{num_w}.4f}"
            f"{_stars(pval):>{star_w}}"
        )

    body_lines.append(
        _fmt_row(
            "Alpha (per-period)",
            result.alpha,
            result.alpha_se,
            result.alpha_tstat,
            result.alpha_pvalue,
        )
    )
    body_lines.append(
        f"{'Alpha (annualized)':<{name_w}}"
        f"{result.alpha_annualized:>{num_w}.4f}"
        f"{'':>{num_w}}"
        f"{'':>{num_w}}"
        f"{'':>{num_w}}"
        f"{'':>{star_w}}"
    )

    for factor in result.factor_names:
        body_lines.append(
            _fmt_row(
                factor,
                float(result.betas[factor]),
                float(result.betas_se[factor]),
                float(result.betas_tstat[factor]),
                float(result.betas_pvalue[factor]),
            )
        )

    body_lines.append(sep_single)
    body_lines.append(
        f"R-squared       : {result.r_squared:.4f}     "
        f"Adj R-squared : {result.r_squared_adj:.4f}"
    )
    body_lines.append(
        f"F-statistic     : {result.f_statistic:.4f}     "
        f"F p-value     : {result.f_pvalue:.4f}"
    )
    body_lines.append(
        f"AIC             : {result.aic:.4f}     "
        f"BIC           : {result.bic:.4f}"
    )

    footer = [
        sep_single,
        "Significance: *** p<0.01, ** p<0.05, * p<0.10",
        sep_double,
    ]

    return "\n".join(header_lines + body_lines + footer)


# ---------------------------------------------------------------------------
# LaTeX rendering
# ---------------------------------------------------------------------------


def latex_table(
    result: RegressionResult,
    label: str | None = None,
    caption: str | None = None,
) -> str:
    """Render a single regression result as a LaTeX ``tabular`` environment.

    The output is wrapped in a ``table`` environment when either ``label`` or
    ``caption`` is supplied; otherwise just a bare ``tabular`` block is
    returned. Significance stars follow the standard 1%/5%/10% convention.

    Args
    ----
    result : RegressionResult
        Fitted factor regression.
    label : str or None, default ``None``
        Optional LaTeX label for cross-referencing.
    caption : str or None, default ``None``
        Optional caption rendered above the tabular block.

    Returns
    -------
    str
        LaTeX source string.

    Example
    -------
    >>> print(latex_table(ff3_result, label="tab:ff3", caption="FF3 fit"))
    \\begin{table}[ht]
      \\centering
      \\caption{FF3 fit}
      \\label{tab:ff3}
      \\begin{tabular}{lrrrr}
      ...
    """
    lines: list[str] = []
    wrap_in_table = label is not None or caption is not None

    if wrap_in_table:
        lines.append("\\begin{table}[ht]")
        lines.append("  \\centering")
        if caption is not None:
            lines.append(f"  \\caption{{{caption}}}")
        if label is not None:
            lines.append(f"  \\label{{{label}}}")

    lines.append("  \\begin{tabular}{lrrrr}")
    lines.append("  \\hline")
    lines.append("  Parameter & Coef & SE & $t$ & $p$ \\\\")
    lines.append("  \\hline")

    def _row(name: str, coef: float, se: float, tstat: float, pval: float) -> str:
        stars = _stars(pval)
        return (
            f"  {name} & {coef:.4f}{stars} & {se:.4f} & "
            f"{tstat:.4f} & {pval:.4f} \\\\"
        )

    lines.append(
        _row(
            "Alpha (per-period)",
            result.alpha,
            result.alpha_se,
            result.alpha_tstat,
            result.alpha_pvalue,
        )
    )
    lines.append(
        f"  Alpha (annualized) & {result.alpha_annualized:.4f} & & & \\\\"
    )

    for factor in result.factor_names:
        # Escape LaTeX special characters in the factor name.
        safe_name = factor.replace("_", "\\_")
        lines.append(
            _row(
                safe_name,
                float(result.betas[factor]),
                float(result.betas_se[factor]),
                float(result.betas_tstat[factor]),
                float(result.betas_pvalue[factor]),
            )
        )

    lines.append("  \\hline")
    lines.append(f"  $R^2$ & {result.r_squared:.4f} & & & \\\\")
    lines.append(f"  Adj $R^2$ & {result.r_squared_adj:.4f} & & & \\\\")
    lines.append(f"  $F$ & {result.f_statistic:.4f} & & & \\\\")
    lines.append(f"  AIC & {result.aic:.4f} & & & \\\\")
    lines.append(f"  BIC & {result.bic:.4f} & & & \\\\")
    lines.append(f"  $N$ & {result.n_obs} & & & \\\\")
    lines.append("  \\hline")
    lines.append(
        "  \\multicolumn{5}{l}{\\footnotesize Significance: "
        "*** $p<0.01$, ** $p<0.05$, * $p<0.10$.} \\\\"
    )
    lines.append("  \\end{tabular}")

    if wrap_in_table:
        lines.append("\\end{table}")

    return "\n".join(lines)
