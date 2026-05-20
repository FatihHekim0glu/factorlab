from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factorlab
from factorlab.models import RegressionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(
    *,
    factor_names: tuple[str, ...],
    betas: dict[str, float],
    pvalues: dict[str, float],
    tstats: dict[str, float] | None = None,
    alpha: float = 0.002,
    alpha_pvalue: float = 0.04,
    r_squared: float = 0.78,
    model_name: str = "Custom",
    periods_per_year: int = 12,
) -> RegressionResult:
    """Construct a minimal but complete ``RegressionResult`` for prose tests."""
    if tstats is None:
        tstats = {name: betas[name] / 0.1 for name in factor_names}
    idx = list(factor_names)
    betas_series = pd.Series({n: betas[n] for n in idx}, name="beta")
    betas_se = pd.Series({n: 0.1 for n in idx}, name="se")
    betas_tstat = pd.Series({n: tstats[n] for n in idx}, name="t-stat")
    betas_pvalue = pd.Series({n: pvalues[n] for n in idx}, name="p-value")
    betas_ci = pd.DataFrame(
        {"lower": [betas[n] - 0.2 for n in idx], "upper": [betas[n] + 0.2 for n in idx]},
        index=idx,
    )
    dates = pd.date_range("2010-01-31", periods=60, freq="ME")
    residuals = pd.Series(np.zeros(60), index=dates, name="residuals")
    fitted = pd.Series(np.zeros(60), index=dates, name="fitted")
    return RegressionResult(
        alpha=alpha,
        alpha_annualized=alpha * periods_per_year,
        alpha_se=0.001,
        alpha_tstat=alpha / 0.001,
        alpha_pvalue=alpha_pvalue,
        alpha_ci_lower=alpha - 0.001,
        alpha_ci_upper=alpha + 0.001,
        betas=betas_series,
        betas_se=betas_se,
        betas_tstat=betas_tstat,
        betas_pvalue=betas_pvalue,
        betas_ci=betas_ci,
        r_squared=r_squared,
        r_squared_adj=r_squared - 0.02,
        f_statistic=12.3,
        f_pvalue=0.0,
        n_obs=60,
        df_resid=60 - len(idx) - 1,
        aic=-100.0,
        bic=-90.0,
        log_likelihood=55.0,
        cov_type="HAC",
        periods_per_year=periods_per_year,
        factor_names=tuple(factor_names),
        model_name=model_name,
        sample_start=dates[0],
        sample_end=dates[-1],
        residuals=residuals,
        fitted=fitted,
        raw_result=object(),
    )


# ---------------------------------------------------------------------------
# Existing smoke tests
# ---------------------------------------------------------------------------


def test_interpret_returns_string(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    out = factorlab.interpret(result)
    assert isinstance(out, str)
    assert len(out.strip()) > 0


def test_interpret_mentions_alpha(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    out = factorlab.interpret(result, ticker="ASSET").lower()
    assert "alpha" in out or "α" in out


def test_interpret_mentions_significance(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    out = factorlab.interpret(result).lower()
    keywords = ("significant", "insignificant", "p-value", "p value", "reject", "fail to reject")
    assert any(k in out for k in keywords)


# ---------------------------------------------------------------------------
# Magnitude buckets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "beta,word",
    [
        (0.3, "weak"),
        (-0.4, "weak"),
        (0.7, "moderate"),
        (-0.9, "moderate"),
        (1.0, "strong"),
        (1.2, "strong"),
        (1.3, "very strong"),
        (-1.8, "very strong"),
    ],
)
def test_magnitude_buckets(beta: float, word: str) -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": beta},
        pvalues={"Mkt-RF": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert word in out
    # very strong contains "strong" so check exact phrase form
    expected = f"{word} {'positive' if beta >= 0 else 'negative'} exposure"
    assert expected in out


def test_sign_word_positive_and_negative() -> None:
    pos = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": 0.8}, pvalues={"Mkt-RF": 0.01}
    )
    neg = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": -0.8}, pvalues={"Mkt-RF": 0.01}
    )
    assert "positive" in factorlab.interpret(pos)
    assert "negative" in factorlab.interpret(neg)


# ---------------------------------------------------------------------------
# Significance buckets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pval,phrase",
    [
        (0.001, "significant at the 1% level"),
        (0.03, "significant at the 5% level"),
        (0.08, "marginal at the 10% level"),
    ],
)
def test_sig_word_buckets_via_smb(pval: float, phrase: str) -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4},
        pvalues={"Mkt-RF": 0.001, "SMB": pval},
        model_name="FF3",
    )
    out = factorlab.interpret(result, ticker="A")
    assert phrase in out


def test_sig_word_not_significant_path_via_smb() -> None:
    # p >= 0.10 and |beta| >= 0.05 -> hits the "not statistically distinguishable" branch
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4},
        pvalues={"Mkt-RF": 0.001, "SMB": 0.50},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "Size loading is not statistically distinguishable from zero" in out


# ---------------------------------------------------------------------------
# Per-factor sentences across CAPM/FF3/FF5/FF6
# ---------------------------------------------------------------------------


def test_capm_only_mentions_market() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.05},
        pvalues={"Mkt-RF": 0.001},
        model_name="CAPM",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "market factor" in out
    assert "SMB" not in out
    assert "HML" not in out
    assert "RMW" not in out
    assert "CMA" not in out
    assert "momentum" not in out
    assert "CAPM" in out


def test_ff3_mentions_smb_hml_not_rmw() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML"),
        betas={"Mkt-RF": 1.0, "SMB": 0.3, "HML": -0.4},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.02, "HML": 0.01},
        model_name="FF3",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "SMB" in out
    assert "HML" in out
    assert "RMW" not in out
    assert "CMA" not in out
    assert "momentum" not in out
    assert "FF3" in out


def test_ff5_mentions_rmw_and_cma() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
        betas={"Mkt-RF": 1.0, "SMB": 0.3, "HML": 0.4, "RMW": 0.2, "CMA": -0.15},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.02, "HML": 0.01, "RMW": 0.03, "CMA": 0.04},
        model_name="FF5",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "RMW=" in out
    assert "CMA=" in out
    assert "profitability factor" in out
    assert "investment factor" in out
    assert "loads positively" in out  # RMW > 0
    assert "loads negatively" in out  # CMA < 0
    assert "momentum" not in out


def test_ff6_mentions_momentum() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"),
        betas={
            "Mkt-RF": 1.0,
            "SMB": 0.3,
            "HML": 0.4,
            "RMW": 0.2,
            "CMA": 0.15,
            "Mom": 0.25,
        },
        pvalues={
            "Mkt-RF": 0.0,
            "SMB": 0.02,
            "HML": 0.01,
            "RMW": 0.03,
            "CMA": 0.04,
            "Mom": 0.005,
        },
        model_name="FF6",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "momentum exposure" in out
    assert "Mom=+0.25" in out


def test_carhart_uppercase_mom_token_recognized() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML", "MOM"),
        betas={"Mkt-RF": 1.0, "SMB": 0.2, "HML": 0.1, "MOM": -0.3},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.2, "HML": 0.2, "MOM": 0.001},
        model_name="Carhart4",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "MOM=-0.30" in out
    assert "negative momentum exposure" in out


def test_market_factor_uppercase_variant() -> None:
    result = _make_result(
        factor_names=("MKT-RF",),
        betas={"MKT-RF": 0.9},
        pvalues={"MKT-RF": 0.01},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "market factor" in out


# ---------------------------------------------------------------------------
# Significance-gated tilt
# ---------------------------------------------------------------------------


def test_smb_insignificant_prose_says_not_distinguishable() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4},
        pvalues={"Mkt-RF": 0.001, "SMB": 0.30},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "Size loading is not statistically distinguishable from zero" in out
    assert "small-cap" not in out
    assert "large-cap" not in out


def test_hml_insignificant_prose_says_not_distinguishable() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "HML"),
        betas={"Mkt-RF": 1.0, "HML": -0.5},
        pvalues={"Mkt-RF": 0.001, "HML": 0.40},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "Value loading is not statistically distinguishable from zero" in out
    assert "value stocks" not in out
    assert "growth stocks" not in out


def test_smb_tiny_beta_treated_as_indistinguishable() -> None:
    # |beta| < 0.05 also pushes into the non-direction branch.
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.01},
        pvalues={"Mkt-RF": 0.001, "SMB": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "Size loading is not statistically distinguishable from zero" in out


def test_smb_positive_significant_says_small_cap() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "tilts toward small-cap stocks" in out


def test_smb_negative_significant_says_large_cap() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": -0.4},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "tilts toward large-cap stocks" in out


def test_hml_positive_significant_says_value() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "HML"),
        betas={"Mkt-RF": 1.0, "HML": 0.5},
        pvalues={"Mkt-RF": 0.0, "HML": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "tilts toward value stocks" in out


def test_hml_negative_significant_says_growth() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "HML"),
        betas={"Mkt-RF": 1.0, "HML": -0.5},
        pvalues={"Mkt-RF": 0.0, "HML": 0.001},
    )
    out = factorlab.interpret(result, ticker="A")
    assert "tilts toward growth stocks" in out


# ---------------------------------------------------------------------------
# Alpha + R^2 sentences
# ---------------------------------------------------------------------------


def test_alpha_sentence_includes_annualized_and_pvalue() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
        alpha=0.003,  # 3.6% annualized at ppy=12
        alpha_pvalue=0.012,
    )
    out = factorlab.interpret(result, ticker="A")
    assert "+3.6% annualized alpha" in out
    assert "p=0.012" in out
    assert "significant at the 5% level" in out


def test_alpha_insignificant_prose() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
        alpha=0.001,
        alpha_pvalue=0.55,
    )
    out = factorlab.interpret(result, ticker="A")
    assert "not statistically significant" in out


def test_alpha_marginal_at_10pct() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
        alpha=0.002,
        alpha_pvalue=0.07,
    )
    out = factorlab.interpret(result, ticker="A")
    assert "marginal at the 10% level" in out


def test_alpha_strongly_significant_1pct() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
        alpha=0.005,
        alpha_pvalue=0.005,
    )
    out = factorlab.interpret(result, ticker="A")
    assert "statistically significant at the 1% level" in out


def test_r_squared_sentence_includes_percentage() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
        r_squared=0.83,
        model_name="CAPM",
    )
    out = factorlab.interpret(result, ticker="A")
    assert "83%" in out
    assert "return variance" in out
    assert "CAPM model" in out


# ---------------------------------------------------------------------------
# Edge cases: ticker = None, language argument
# ---------------------------------------------------------------------------


def test_interpret_uses_this_asset_when_ticker_none() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
    )
    out = factorlab.interpret(result)
    assert "This asset" in out
    # the alpha sentence lowercases the subject when ticker is None
    assert "this asset earned" in out


def test_interpret_default_language_works() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
    )
    out = factorlab.interpret(result, ticker="A", language="en")
    assert isinstance(out, str) and len(out) > 0


def test_interpret_unknown_language_does_not_raise() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 1.0},
        pvalues={"Mkt-RF": 0.0},
    )
    out = factorlab.interpret(result, ticker="A", language="fr")
    assert isinstance(out, str) and len(out) > 0


# ---------------------------------------------------------------------------
# interpret_short
# ---------------------------------------------------------------------------


def test_interpret_short_format_with_ticker() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML"),
        betas={"Mkt-RF": 1.20, "SMB": -0.30, "HML": -0.45},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.04, "HML": 0.008},
        alpha=0.003,
        alpha_pvalue=0.04,
        model_name="FF3",
    )
    out = factorlab.interpret_short(result, ticker="AAPL")
    assert out.startswith("AAPL has beta_MKT=1.20")
    assert "large-cap-growth tilt" in out
    assert "alpha +3.6%" in out
    assert "(p<0.05)" in out


def test_interpret_short_no_ticker_uses_default_subject() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",),
        betas={"Mkt-RF": 0.9},
        pvalues={"Mkt-RF": 0.0},
    )
    out = factorlab.interpret_short(result)
    assert out.startswith("This asset has beta_MKT=0.90")


def test_interpret_short_sig_codes() -> None:
    # p<0.01
    r1 = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": 1.0}, pvalues={"Mkt-RF": 0.0},
        alpha=0.004, alpha_pvalue=0.005,
    )
    assert "(p<0.01)" in factorlab.interpret_short(r1)
    # p<0.10
    r2 = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": 1.0}, pvalues={"Mkt-RF": 0.0},
        alpha=0.001, alpha_pvalue=0.08,
    )
    assert "(p<0.10)" in factorlab.interpret_short(r2)
    # n.s.
    r3 = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": 1.0}, pvalues={"Mkt-RF": 0.0},
        alpha=0.001, alpha_pvalue=0.5,
    )
    assert "(n.s.)" in factorlab.interpret_short(r3)


def test_interpret_short_style_summary_neutral_when_no_smb_hml() -> None:
    result = _make_result(
        factor_names=("Mkt-RF",), betas={"Mkt-RF": 1.0}, pvalues={"Mkt-RF": 0.0}
    )
    out = factorlab.interpret_short(result, ticker="X")
    assert "no style tilt available" in out


def test_interpret_short_style_value_only() -> None:
    # Only HML present and significant -> "value tilt" (no size component)
    result = _make_result(
        factor_names=("Mkt-RF", "HML"),
        betas={"Mkt-RF": 1.0, "HML": 0.4},
        pvalues={"Mkt-RF": 0.0, "HML": 0.001},
    )
    out = factorlab.interpret_short(result, ticker="X")
    assert "value tilt" in out


def test_interpret_short_style_size_only() -> None:
    # Only SMB present and significant -> "small-cap tilt"
    result = _make_result(
        factor_names=("Mkt-RF", "SMB"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.001},
    )
    out = factorlab.interpret_short(result, ticker="X")
    assert "small-cap tilt" in out


def test_interpret_short_style_fully_neutral_when_insignificant() -> None:
    result = _make_result(
        factor_names=("Mkt-RF", "SMB", "HML"),
        betas={"Mkt-RF": 1.0, "SMB": 0.4, "HML": -0.4},
        pvalues={"Mkt-RF": 0.0, "SMB": 0.5, "HML": 0.6},
    )
    out = factorlab.interpret_short(result, ticker="X")
    assert "neutral style" in out


# ---------------------------------------------------------------------------
# interpret_attribution
# ---------------------------------------------------------------------------


def _build_attribution(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> object:
    res = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, model_name="FF3"
    )
    return factorlab.attribution(res, synthetic_asset_returns, synthetic_factors_3)


def test_interpret_attribution_mentions_ticker_and_components(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    attr = _build_attribution(synthetic_asset_returns, synthetic_factors_3)
    out = factorlab.interpret_attribution(attr, ticker="AAPL")
    # ``AttributionResult`` exposes total_return, contributions, and
    # alpha_pvalue, but no ``residual_alpha`` / ``alpha`` attribute -- so the
    # interpreter emits the total-return + largest-contributor sentences only.
    assert "AAPL" in out
    assert "total return of" in out
    assert "largest factor contributor" in out
    # The largest contributor by absolute value is Mkt-RF for this fixture.
    assert "Mkt-RF" in out


def test_interpret_attribution_default_subject(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    attr = _build_attribution(synthetic_asset_returns, synthetic_factors_3)
    out = factorlab.interpret_attribution(attr)
    assert "This asset" in out


def test_interpret_attribution_picks_largest_by_absolute(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    attr = _build_attribution(synthetic_asset_returns, synthetic_factors_3)
    # Build a synthetic contributions Series where HML clearly dominates by |value|.
    contributions = pd.Series(
        {"RF": 0.0, "Mkt-RF": 0.02, "SMB": 0.005, "HML": -0.09, "Alpha": 0.004},
        name="contribution",
    )

    class _Stub:
        pass

    stub = _Stub()
    stub.total_return = 0.07
    stub.contributions = contributions
    stub.residual_alpha = 0.004
    stub.alpha_pvalue = 0.03

    out = factorlab.interpret_attribution(stub, ticker="XYZ")
    assert "XYZ" in out
    assert "largest factor contributor was HML" in out
    assert "-9.0%" in out
    # Sums of Mkt-RF + SMB + HML = +0.02 + 0.005 + (-0.09) = -0.065 -> -6.5%
    assert "-6.5% of that return" in out
    assert "residual alpha of +0.4%" in out
    assert "significant at the 5% level" in out


def test_interpret_attribution_with_legacy_factor_contributions_attr() -> None:
    contributions = {"Mkt-RF": 0.05, "SMB": -0.01, "Alpha": 0.002}

    class _Stub:
        pass

    stub = _Stub()
    stub.total_return = 0.06
    stub.factor_contributions = contributions
    stub.alpha = 0.002
    stub.alpha_pvalue = 0.20

    out = factorlab.interpret_attribution(stub, ticker="Z")
    assert "Z delivered a total return of +6.0%" in out
    assert "largest factor contributor was Mkt-RF" in out
    assert "not statistically significant" in out


def test_interpret_attribution_handles_missing_total_return() -> None:
    contributions = pd.Series({"Mkt-RF": 0.04, "Alpha": 0.0})

    class _Stub:
        pass

    stub = _Stub()
    stub.contributions = contributions
    stub.residual_alpha = 0.0
    stub.alpha_pvalue = None

    out = factorlab.interpret_attribution(stub, ticker="Q")
    assert "Q attribution summary:" in out
    assert "largest factor contributor was Mkt-RF" in out


def test_interpret_attribution_handles_no_contributions() -> None:
    class _Stub:
        pass

    stub = _Stub()
    stub.total_return = 0.04
    stub.contributions = None
    stub.residual_alpha = 0.01
    stub.alpha_pvalue = 0.04

    out = factorlab.interpret_attribution(stub, ticker="R")
    assert "R delivered a total return of +4.0%" in out
    assert "Residual alpha is +1.0%" in out
    assert "significant at the 5% level" in out
    assert "largest factor contributor" not in out


def test_interpret_attribution_handles_broken_contributions_iterable() -> None:
    """Non-iterable / broken ``contributions`` should be swallowed gracefully."""

    class _Broken:
        def items(self):
            raise RuntimeError("boom")

    class _Stub:
        pass

    stub = _Stub()
    stub.total_return = 0.05
    stub.contributions = _Broken()
    stub.residual_alpha = 0.0
    stub.alpha_pvalue = None

    out = factorlab.interpret_attribution(stub, ticker="S")
    assert "S delivered a total return of +5.0%" in out
    assert "largest factor contributor" not in out


def test_interpret_attribution_handles_dict_without_items_method() -> None:
    """Mapping without ``items`` but ``dict()``-able takes the fallback path."""

    class _MappingLike:
        # No ``items`` attribute, but can be converted via ``dict(...)``.
        def keys(self):
            return ["Mkt-RF", "Alpha"]

        def __getitem__(self, key: str) -> float:
            return {"Mkt-RF": 0.03, "Alpha": 0.001}[key]

    class _Stub:
        pass

    stub = _Stub()
    stub.total_return = 0.04
    stub.contributions = _MappingLike()
    stub.residual_alpha = 0.001
    stub.alpha_pvalue = 0.001

    out = factorlab.interpret_attribution(stub, ticker="T")
    assert "T delivered" in out
    assert "largest factor contributor was Mkt-RF" in out
    assert "significant at the 1% level" in out


def test_interpret_attribution_no_residual_no_total_skips_sentences() -> None:
    class _Stub:
        pass

    stub = _Stub()
    # Nothing meaningful set; everything is None.
    out = factorlab.interpret_attribution(stub)
    assert "This asset attribution summary:" in out
