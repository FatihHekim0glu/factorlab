# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-05-20

### Added

- Initial project scaffolding with hatchling build backend and src/ layout.
- Core package skeleton at `src/factorlab` with `__version__`, `py.typed` marker,
  shared constants module, type aliases, and input-validation helpers.
- MIT license and contributor-facing documentation (README, CHANGELOG).
- Continuous integration workflow running ruff, mypy, and pytest with coverage
  on Python 3.10, 3.11, and 3.12.
- Optional dependency groups for data loaders, asset-pricing models,
  dashboard, and development tooling.

[Unreleased]: https://github.com/FatihHekim0glu/factorlab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FatihHekim0glu/factorlab/releases/tag/v0.1.0
