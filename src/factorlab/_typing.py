"""Shared type aliases for factorlab inputs."""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

ReturnsLike: t.TypeAlias = pd.Series | np.ndarray | list[float]
FactorsLike: t.TypeAlias = pd.DataFrame
