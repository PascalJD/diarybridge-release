from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from diarybridge.baselines.data_io import Artifacts


class Resample:
    def __init__(self) -> None:
        self._train: np.ndarray | None = None
        self.fit_info: dict[str, object] = {}

    def fit(self, artifacts: Artifacts, split: str) -> None:
        self._train = np.ascontiguousarray(
            artifacts.split_tokens(split), dtype=np.int32
        )
        self.fit_info = {"method": "resample", "n_train": int(self._train.shape[0])}

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._train is None:
            raise RuntimeError("not fitted")
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self._train), size=n)
        return self._train[idx]

    def save(self, path: Path) -> None:
        if self._train is None:
            raise RuntimeError("not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "train_tokens.npy", self._train)
        (path / "config.json").write_text(json.dumps({}))
        (path / "fit_info.json").write_text(json.dumps(self.fit_info))

    def load(self, path: Path) -> None:
        path = Path(path)
        self._train = np.load(path / "train_tokens.npy")
        self.fit_info = json.loads((path / "fit_info.json").read_text())
