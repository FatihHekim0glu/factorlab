# factorlab

Factor regression and asset-pricing diagnostics for Python. CAPM, Fama-French 3/5/6, Carhart 4, GRS, rolling exposures, return attribution, and plain-English interpretation.

[![CI](https://github.com/FatihHekim0glu/factorlab/actions/workflows/ci.yml/badge.svg)](https://github.com/FatihHekim0glu/factorlab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/FatihHekim0glu/factorlab/blob/main/LICENSE)
[![codecov](https://codecov.io/gh/FatihHekim0glu/factorlab/branch/main/graph/badge.svg)](https://codecov.io/gh/FatihHekim0glu/factorlab)

## Install

```bash
pip install git+https://github.com/FatihHekim0glu/factorlab.git@v0.1.0
```

## Quick start

```python
import factorlab as fl

factors = fl.load_ff_factors("F-F_Research_Data_5_Factors_2x3")
ret = fl.load_returns("AAPL")
res = fl.ff5(ret, factors)
print(fl.interpret(res))
```

## What's included

- Data loaders for Kenneth French factor library and equity returns
- Regression engine with HAC (Newey-West) standard errors as the default
- Rolling factor exposures with configurable window and step
- Return attribution waterfall decomposing performance into factor contributions
- Diagnostics suite covering residual autocorrelation, heteroskedasticity, and normality
- GRS test for joint significance of pricing errors across a panel of assets
- Streamlit dashboard for interactive exploration of factor exposures

## Why this library

- HAC errors are the default, not an opt-in flag tucked away in a parameter
- `interpret()` turns a regression into a paragraph of plain English you can paste into a report
- The GRS test ships natively and works without requiring `linearmodels`

## Development

```bash
git clone https://github.com/FatihHekim0glu/factorlab.git
cd factorlab
uv sync --all-extras
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE) for the full text.
