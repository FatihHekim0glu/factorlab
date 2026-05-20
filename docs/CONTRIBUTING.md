# Contributing to factorlab

Thanks for considering a contribution. This document captures the conventions the
project follows so that pull requests are reviewed and merged quickly.

## Local setup

```bash
git clone https://github.com/FatihHekim0glu/factorlab.git
cd factorlab
uv sync --all-extras
```

`uv sync --all-extras` installs the library, its dev tooling (ruff, mypy, pytest,
hypothesis), and the optional `linearmodels` extra used by the cross-validation
test in `tests/test_against_linearmodels.py`.

To run the full check suite locally:

```bash
uv run ruff check .
uv run mypy src
uv run pytest -q
```

## Adding a feature

1. Open an issue first describing the change. Small bugfixes can skip this.
2. Branch off `main`. Branch names follow `topic/<short-slug>` (e.g.
   `topic/grs-finite-sample-correction`).
3. Write code in `src/factorlab/`. Public API additions must be re-exported from
   `factorlab/__init__.py` and documented with a NumPy-style docstring.
4. Write tests *before* finishing the implementation. See the test conventions
   below.
5. Update `CHANGELOG.md` under the `## Unreleased` heading.
6. Open a PR and fill in the checklist.

## Test conventions

Every regression-style change must ship with three classes of tests where
applicable:

- **Hand-calculation tests.** A fixture small enough (typically 5-20 observations)
  that the expected coefficient/SE can be derived on paper and asserted with
  `pytest.approx`. These document what the code is supposed to do.
- **Property-based tests** in `tests/test_invariants.py` using `hypothesis`. These
  catch shape, sign, and scale bugs that example tests miss.
- **Cross-library parity tests** in `tests/test_against_linearmodels.py`. Where a
  reference implementation exists (statsmodels, linearmodels, scipy), point
  estimates must match to `rtol=1e-8`. Differences in standard errors caused by
  different default covariance estimators are documented in the test, not hidden.

Coverage targets: 95% line coverage on `src/factorlab/`. PRs that lower coverage
will be asked for additional tests.

## Commit conventions

- Imperative mood subject line, <= 72 characters: *"Add GRS finite-sample
  correction"*, not *"Added"* or *"Adds"*.
- Body wraps at 72 columns and explains the *why*, not the *what*.
- **Single sole author**: Fatih Hekimoglu. No co-author trailers, no machine
  attribution, no emoji robots.
- One logical change per commit. If a PR contains a refactor and a feature, they
  are separate commits.

## Pull-request checklist

- [ ] `ruff check .` is clean.
- [ ] `mypy src` is clean.
- [ ] `pytest -q` is green, including the property-based and parity tests.
- [ ] `CHANGELOG.md` updated under `## Unreleased`.
- [ ] Public API additions re-exported from `src/factorlab/__init__.py`'s
      `__all__` and noted in the README's "What's included" section.
- [ ] No new runtime dependency without a paragraph in `docs/DESIGN.md` justifying
      it.

## Reporting bugs

Open an issue with a minimal reproducer using only `numpy`, `pandas`, and
`factorlab`. If the bug is statistical in nature (a coefficient looks wrong),
include the hand-calculation or the reference-library output you are comparing
against.
