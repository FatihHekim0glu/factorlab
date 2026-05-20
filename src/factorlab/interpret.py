"""Plain-English interpretation of factor-regression results. Auto-generates
paragraphs explaining loadings, significance, and overall fit."""

from __future__ import annotations

from factorlab.models import RegressionResult  # type: ignore[import-untyped]

__all__ = [
    "interpret",
    "interpret_attribution",
    "interpret_short",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _magnitude_word(beta: float) -> str:
    """Categorize the absolute beta magnitude into a human-readable word."""
    abs_b = abs(beta)
    if abs_b < 0.5:
        return "weak"
    if abs_b < 1.0:
        return "moderate"
    if abs_b < 1.3:
        return "strong"
    return "very strong"


def _sign_word(beta: float) -> str:
    """Return ``positive`` or ``negative`` based on the sign of ``beta``."""
    return "positive" if beta >= 0 else "negative"


def _sig_word(pvalue: float) -> str:
    """Long-form significance phrase used in body sentences."""
    if pvalue < 0.01:
        return "significant at the 1% level"
    if pvalue < 0.05:
        return "significant at the 5% level"
    if pvalue < 0.10:
        return "marginal at the 10% level"
    return "not statistically significant"


def _sig_phrase_alpha(pvalue: float) -> str:
    """Long-form significance phrase for the alpha sentence."""
    if pvalue < 0.01:
        return "statistically significant at the 1% level"
    if pvalue < 0.05:
        return "significant at the 5% level"
    if pvalue < 0.10:
        return "marginal at the 10% level"
    return "not statistically significant"


def _sig_short(pvalue: float) -> str:
    """Short-form significance code used in one-line summaries."""
    if pvalue < 0.01:
        return "p<0.01"
    if pvalue < 0.05:
        return "p<0.05"
    if pvalue < 0.10:
        return "p<0.10"
    return "n.s."


def _style_summary(
    smb: float | None, hml: float | None, smb_pval: float | None, hml_pval: float | None
) -> str:
    """Combine SMB and HML loadings into a single style descriptor."""
    if smb is None and hml is None:
        return "no style tilt available"

    # Determine size tilt: positive SMB -> small-cap, negative -> large-cap.
    if smb is None or smb_pval is None or smb_pval >= 0.10 or abs(smb) < 0.05:
        size = "neutral-size"
    elif smb > 0:
        size = "small-cap"
    else:
        size = "large-cap"

    # Determine value tilt: positive HML -> value, negative -> growth.
    if hml is None or hml_pval is None or hml_pval >= 0.10 or abs(hml) < 0.05:
        value = "neutral-style"
    elif hml > 0:
        value = "value"
    else:
        value = "growth"

    if size == "neutral-size" and value == "neutral-style":
        return "neutral style"
    if size == "neutral-size":
        return f"{value} tilt"
    if value == "neutral-style":
        return f"{size} tilt"
    return f"{size}-{value} tilt"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def interpret(
    result: RegressionResult,
    ticker: str | None = None,
    language: str = "en",
) -> str:
    """Compose a plain-English paragraph summarizing a factor regression.

    The paragraph walks through market exposure, style tilts (size, value,
    profitability, investment, momentum) for whichever factors are present
    in ``result.factor_names``, the annualized alpha with its significance,
    and the model's R-squared.

    Args
    ----
    result : RegressionResult
        Fitted factor regression.
    ticker : str or None, default ``None``
        Asset label. When ``None``, generic phrasing ("This asset") is used.
    language : str, default ``"en"``
        Reserved for future translations. Only ``"en"`` is currently
        supported; other values still return the English text.

    Returns
    -------
    str
        Multi-sentence paragraph as a single string.

    Example
    -------
    >>> interpret(ff3_result, ticker="AAPL")
    "AAPL has strong positive exposure to the market factor (beta=1.20,
    t=12.5). It tilts toward large-cap stocks (SMB=-0.30, significant at the
    5% level). It tilts toward growth stocks (HML=-0.45, significant at the
    1% level). After accounting for factor exposures, AAPL earned +3.2%
    annualized alpha (p=0.040, significant at the 5% level). The FF3 model
    explains 78% of the asset's return variance."
    """
    subject = ticker if ticker else "This asset"
    sentences: list[str] = []
    factor_names = result.factor_names

    # Locate market factor (case-insensitive). The default convention is
    # ``Mkt-RF`` but accept common variants for robustness.
    mkt_key: str | None = None
    for candidate in ("Mkt-RF", "MKT-RF", "Mkt_RF", "MKT"):
        if candidate in factor_names:
            mkt_key = candidate
            break

    # Opening market sentence.
    if mkt_key is not None:
        mkt_beta = float(result.betas[mkt_key])
        mkt_t = float(result.betas_tstat[mkt_key])
        sentences.append(
            f"{subject} has {_magnitude_word(mkt_beta)} {_sign_word(mkt_beta)} "
            f"exposure to the market factor "
            f"(beta={mkt_beta:.2f}, t={mkt_t:.1f})."
        )

    # Size tilt (SMB) — only assert a direction when the loading is
    # statistically distinguishable from zero (p < 0.10). Otherwise we
    # would claim a tilt the data cannot support.
    if "SMB" in factor_names:
        smb_beta = float(result.betas["SMB"])
        smb_pval = float(result.betas_pvalue["SMB"])
        if smb_pval < 0.10 and abs(smb_beta) >= 0.05:
            tilt = "small-cap" if smb_beta >= 0 else "large-cap"
            sentences.append(
                f"It tilts toward {tilt} stocks (SMB={smb_beta:+.2f}, {_sig_word(smb_pval)})."
            )
        else:
            sentences.append(
                f"Size loading is not statistically distinguishable from zero "
                f"(SMB={smb_beta:+.2f}, p={smb_pval:.2f})."
            )

    # Value tilt (HML) — same significance gate.
    if "HML" in factor_names:
        hml_beta = float(result.betas["HML"])
        hml_pval = float(result.betas_pvalue["HML"])
        if hml_pval < 0.10 and abs(hml_beta) >= 0.05:
            tilt = "value" if hml_beta >= 0 else "growth"
            sentences.append(
                f"It tilts toward {tilt} stocks (HML={hml_beta:+.2f}, {_sig_word(hml_pval)})."
            )
        else:
            sentences.append(
                f"Value loading is not statistically distinguishable from zero "
                f"(HML={hml_beta:+.2f}, p={hml_pval:.2f})."
            )

    # Profitability (RMW).
    if "RMW" in factor_names:
        rmw_beta = float(result.betas["RMW"])
        rmw_pval = float(result.betas_pvalue["RMW"])
        direction = "positively" if rmw_beta >= 0 else "negatively"
        sentences.append(
            f"It loads {direction} on the profitability factor "
            f"(RMW={rmw_beta:+.2f}, {_sig_word(rmw_pval)})."
        )

    # Investment (CMA = conservative minus aggressive). State the factor
    # interpretation rather than the awkward "conservative-investment firms"
    # phrasing flagged by the UX audit.
    if "CMA" in factor_names:
        cma_beta = float(result.betas["CMA"])
        cma_pval = float(result.betas_pvalue["CMA"])
        direction = "positively" if cma_beta >= 0 else "negatively"
        sentences.append(
            f"It loads {direction} on the investment factor "
            f"(CMA={cma_beta:+.2f}, {_sig_word(cma_pval)})."
        )

    # Momentum (Mom or MOM).
    mom_key: str | None = None
    for candidate in ("Mom", "MOM"):
        if candidate in factor_names:
            mom_key = candidate
            break
    if mom_key is not None:
        mom_beta = float(result.betas[mom_key])
        mom_pval = float(result.betas_pvalue[mom_key])
        sentences.append(
            f"It has {_sign_word(mom_beta)} momentum exposure "
            f"({mom_key}={mom_beta:+.2f}, {_sig_word(mom_pval)})."
        )

    # Alpha sentence.
    sentences.append(
        f"After accounting for factor exposures, {subject.lower() if ticker is None else subject} "
        f"earned {result.alpha_annualized:+.1%} annualized alpha "
        f"(p={result.alpha_pvalue:.3f}, {_sig_phrase_alpha(result.alpha_pvalue)})."
    )

    # Fit sentence.
    sentences.append(
        f"The {result.model_name} model explains {result.r_squared:.0%} "
        f"of the asset's return variance."
    )

    return " ".join(sentences)


def interpret_short(result: RegressionResult, ticker: str | None = None) -> str:
    """Compose a one-sentence summary of a factor regression.

    Args
    ----
    result : RegressionResult
        Fitted factor regression.
    ticker : str or None, default ``None``
        Asset label. When ``None``, ``"This asset"`` is used.

    Returns
    -------
    str
        Single-sentence string covering market beta, style tilt, alpha, and
        alpha significance.

    Example
    -------
    >>> interpret_short(ff3_result, ticker="AAPL")
    "AAPL has beta_MKT=1.20, large-growth tilt, alpha +3.2% (p<0.05)."
    """
    subject = ticker if ticker else "This asset"
    factor_names = result.factor_names

    mkt_key: str | None = None
    for candidate in ("Mkt-RF", "MKT-RF", "Mkt_RF", "MKT"):
        if candidate in factor_names:
            mkt_key = candidate
            break
    mkt_beta = float(result.betas[mkt_key]) if mkt_key is not None else float("nan")

    smb_beta = float(result.betas["SMB"]) if "SMB" in factor_names else None
    smb_pval = float(result.betas_pvalue["SMB"]) if "SMB" in factor_names else None
    hml_beta = float(result.betas["HML"]) if "HML" in factor_names else None
    hml_pval = float(result.betas_pvalue["HML"]) if "HML" in factor_names else None

    style = _style_summary(smb_beta, hml_beta, smb_pval, hml_pval)

    return (
        f"{subject} has beta_MKT={mkt_beta:.2f}, {style}, "
        f"alpha {result.alpha_annualized:+.1%} "
        f"({_sig_short(result.alpha_pvalue)})."
    )


def interpret_attribution(attribution_result: object, ticker: str | None = None) -> str:
    """Plain-English summary of an attribution decomposition.

    Duck-types the input rather than importing ``AttributionResult`` so the
    module remains free of circular dependencies. The function looks for the
    attributes ``total_return``, ``factor_contributions`` (a mapping or
    Series), ``residual_alpha`` (or ``alpha``), and ``alpha_pvalue``.

    Args
    ----
    attribution_result : object
        Any object exposing the expected attribution attributes.
    ticker : str or None, default ``None``
        Asset label. When ``None``, ``"This asset"`` is used.

    Returns
    -------
    str
        Multi-sentence paragraph describing total return, factor-explained
        portion, residual alpha with significance, and the largest factor
        contributor.

    Example
    -------
    >>> interpret_attribution(attr_result, ticker="AAPL")
    "AAPL delivered a total return of +12.3% over the period. Factor
    exposures account for +9.1% of that return, leaving a residual alpha of
    +3.2% (significant at the 5% level). The largest factor contributor was
    Mkt-RF, contributing +8.4%."
    """
    subject = ticker if ticker else "This asset"

    total_return = getattr(attribution_result, "total_return", None)
    # Prefer the canonical ``contributions`` attribute that AttributionResult
    # exposes; fall back to the legacy ``factor_contributions`` name only if
    # something custom is passed in.
    contributions = getattr(attribution_result, "contributions", None)
    if contributions is None:
        contributions = getattr(attribution_result, "factor_contributions", None)
    residual = getattr(attribution_result, "residual_alpha", None)
    if residual is None:
        residual = getattr(attribution_result, "alpha", None)
    alpha_pvalue = getattr(attribution_result, "alpha_pvalue", None)

    # Compute factor-explained portion and find the largest contributor.
    # The ``contributions`` Series carries one row per factor plus 'RF' and
    # 'Alpha'; we exclude those bookkeeping entries when picking the largest
    # *factor* contributor.
    explained: float | None = None
    largest_name: str | None = None
    largest_value: float | None = None

    if contributions is not None:
        try:
            items = (
                contributions.items()
                if hasattr(contributions, "items")
                else dict(contributions).items()
            )
            items_list = [(str(k), float(v)) for k, v in items if str(k) not in {"Alpha", "RF"}]
        except Exception:
            items_list = []

        if items_list:
            explained = sum(v for _, v in items_list)
            largest_name, largest_value = max(items_list, key=lambda kv: abs(kv[1]))

    sentences: list[str] = []

    if total_return is not None:
        sentences.append(
            f"{subject} delivered a total return of {float(total_return):+.1%} over the period."
        )
    else:
        sentences.append(f"{subject} attribution summary:")

    if explained is not None and residual is not None:
        residual_phrase = ""
        if alpha_pvalue is not None:
            residual_phrase = f" ({_sig_phrase_alpha(float(alpha_pvalue))})"
        sentences.append(
            f"Factor exposures account for {explained:+.1%} of that return, "
            f"leaving a residual alpha of {float(residual):+.1%}"
            f"{residual_phrase}."
        )
    elif residual is not None:
        residual_phrase = ""
        if alpha_pvalue is not None:
            residual_phrase = f" ({_sig_phrase_alpha(float(alpha_pvalue))})"
        sentences.append(f"Residual alpha is {float(residual):+.1%}{residual_phrase}.")

    if largest_name is not None and largest_value is not None:
        sentences.append(
            f"The largest factor contributor was {largest_name}, contributing {largest_value:+.1%}."
        )

    return " ".join(sentences)
