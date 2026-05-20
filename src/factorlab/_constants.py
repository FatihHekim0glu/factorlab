"""Internal constants: factor model presets, dataset registry, and palette."""

from __future__ import annotations

PERIODS_PER_YEAR_MONTHLY: int = 12
PERIODS_PER_YEAR_DAILY: int = 252

FF3_FACTORS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML")
FF5_FACTORS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
CARHART4_FACTORS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "Mom")
FF6_FACTORS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")

MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "CAPM": ("Mkt-RF",),
    "FF3": FF3_FACTORS,
    "FF5": FF5_FACTORS,
    "Carhart4": CARHART4_FACTORS,
    "FF6": FF6_FACTORS,
}

# Colour-blind safe categorical palette (Okabe-Ito) used by the dashboard
# and any plotting helpers that ship with the library.
OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#F0E442",
    "#CC79A7",
    "#000000",
)

# Whitelist of Ken French data library dataset codes supported by
# :func:`factorlab.data.load_ff_factors`.
FF_DATASETS: frozenset[str] = frozenset(
    {
        # Core US factors
        "F-F_Research_Data_Factors",
        "F-F_Research_Data_Factors_daily",
        "F-F_Research_Data_5_Factors_2x3",
        "F-F_Research_Data_5_Factors_2x3_daily",
        "F-F_Momentum_Factor",
        "F-F_Momentum_Factor_daily",
        # Portfolio sorts
        "25_Portfolios_5x5",
        "6_Portfolios_2x3",
        "12_Industry_Portfolios",
        "48_Industry_Portfolios",
        # International
        "Developed_5_Factors",
        "Europe_5_Factors",
        "Japan_5_Factors",
        "Asia_Pacific_ex_Japan_5_Factors",
        "Emerging_5_Factors",
        "Global_5_Factors",
    }
)
