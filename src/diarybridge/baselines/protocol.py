from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from diarybridge.baselines.data_io import Artifacts


@runtime_checkable
class Synthesizer(Protocol):
    def fit(self, artifacts: Artifacts, split: str) -> None: ...
    def sample(self, n: int, seed: int) -> np.ndarray: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
