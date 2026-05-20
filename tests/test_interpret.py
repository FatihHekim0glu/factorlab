from __future__ import annotations

import pandas as pd

import factorlab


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
