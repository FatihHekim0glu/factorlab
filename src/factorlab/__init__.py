"""Factor regression and asset-pricing diagnostics."""

from __future__ import annotations

__version__ = "0.1.0"

import contextlib as _contextlib

from factorlab.attribution import (
    AttributionResult,
    attribution,
    attribution_by_period,
    waterfall_frame,
)
from factorlab.data import (
    build_factor_set,
    compute_excess_returns,
    load_ff_factors,
    load_momentum_factor,
    load_returns,
    resample_to_monthly,
)
from factorlab.diagnostics import (
    DiagnosticReport,
    chow_test,
    cooks_distance,
    diagnose,
    rolling_stability_flag,
    vif,
)
from factorlab.grs import (
    GRSResult,
    alpha_vector,
    grs_test,
    max_sharpe_squared,
)
from factorlab.interpret import (
    interpret,
    interpret_attribution,
    interpret_short,
)
from factorlab.models import (
    RegressionResult,
    capm,
    carhart4,
    compare_models,
    ff3,
    ff5,
    ff6,
    run_regression,
)
from factorlab.rolling import (
    RollingResult,
    rolling_alpha,
    rolling_beta,
    rolling_r_squared,
    rolling_regression,
)
from factorlab.tables import (
    ascii_table,
    coefficient_grid,
    compare_table,
    latex_table,
    regression_table,
)

with _contextlib.suppress(ImportError):  # plotly is an optional dashboard dep
    from factorlab.plots import (
        apply_okabe_ito_defaults,
        plot_alpha_bars,
        plot_factor_heatmap,
        plot_residual_diagnostics,
        plot_rolling_exposures,
        plot_waterfall,
    )

__all__ = [
    "AttributionResult",
    "DiagnosticReport",
    "GRSResult",
    "RegressionResult",
    "RollingResult",
    "__version__",
    "alpha_vector",
    "apply_okabe_ito_defaults",
    "ascii_table",
    "attribution",
    "attribution_by_period",
    "build_factor_set",
    "capm",
    "carhart4",
    "chow_test",
    "coefficient_grid",
    "compare_models",
    "compare_table",
    "compute_excess_returns",
    "cooks_distance",
    "diagnose",
    "ff3",
    "ff5",
    "ff6",
    "grs_test",
    "interpret",
    "interpret_attribution",
    "interpret_short",
    "latex_table",
    "load_ff_factors",
    "load_momentum_factor",
    "load_returns",
    "max_sharpe_squared",
    "plot_alpha_bars",
    "plot_factor_heatmap",
    "plot_residual_diagnostics",
    "plot_rolling_exposures",
    "plot_waterfall",
    "regression_table",
    "resample_to_monthly",
    "rolling_alpha",
    "rolling_beta",
    "rolling_r_squared",
    "rolling_regression",
    "rolling_stability_flag",
    "run_regression",
    "vif",
    "waterfall_frame",
]
