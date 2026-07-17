from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from diarybridge.baselines.data_io import Artifacts, to_frames

_DEFAULT_CONTROLS = [
    "area_type",
    "home_type",
    "home_ownership",
    "hh_income_broad",
    "n_vehicles",
    "n_persons",
]


def weighted_resample(
    tokens: np.ndarray, weights: np.ndarray, n: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = weights / weights.sum()
    idx = rng.choice(len(weights), size=n, replace=True, p=p)
    return tokens[idx].copy()


def save_resampler(
    path: Path,
    weights: np.ndarray,
    tokens: np.ndarray,
    config: dict[str, Any],
    fit_info: dict[str, Any],
) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "weights.npy", weights.astype(np.float64))
    np.save(path / "train_tokens.npy", tokens.astype(np.int32))
    (path / "config.json").write_text(json.dumps(config))
    (path / "fit_info.json").write_text(json.dumps(fit_info))


def load_resampler(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    path = Path(path)
    weights = np.load(path / "weights.npy")
    tokens = np.load(path / "train_tokens.npy")
    config = json.loads((path / "config.json").read_text())
    fit_info = json.loads((path / "fit_info.json").read_text())
    return weights, tokens, config, fit_info


class IPFSynthesizer:
    def __init__(
        self,
        *,
        controls: list[str] | None = None,
        controls_source: str = "test",
        tol: float = 1e-4,
        max_iters: int = 200,
        drop_zero_target: bool = True,
    ) -> None:
        self.controls = (
            list(controls) if controls is not None else list(_DEFAULT_CONTROLS)
        )
        self.controls_source = controls_source
        self.tol = tol
        self.max_iters = max_iters
        self.drop_zero_target = drop_zero_target
        self._w: np.ndarray | None = None
        self._tokens: np.ndarray | None = None
        self.fit_info: dict[str, object] = {}

    def _config(self) -> dict[str, Any]:
        return {
            "controls": list(self.controls),
            "controls_source": self.controls_source,
            "tol": self.tol,
            "max_iters": self.max_iters,
            "drop_zero_target": self.drop_zero_target,
        }

    def fit(self, artifacts: Artifacts, split: str) -> None:
        hh = to_frames(artifacts.split_tokens(split), artifacts).households
        source_hh = to_frames(
            artifacts.split_tokens(self.controls_source), artifacts
        ).households

        missing = [c for c in self.controls if c not in hh.columns]
        if missing:
            raise ValueError(
                f"unknown controls {missing}; available columns: {sorted(hh.columns)}"
            )

        n_train = len(hh)

        codes: dict[str, np.ndarray] = {}
        targets: dict[str, np.ndarray] = {}
        categories: dict[str, list[int]] = {}
        n_categories: dict[str, int] = {}

        for c in self.controls:
            cats = sorted(int(v) for v in source_hh[c].unique())
            cat_index = {v: i for i, v in enumerate(cats)}
            k = len(cats)
            src_codes = source_hh[c].map(cat_index).astype(np.int64).to_numpy()
            target_counts = np.bincount(src_codes, minlength=k).astype(np.float64)
            mapped = hh[c].map(cat_index)
            code = mapped.fillna(-1).astype(np.int64).to_numpy()

            categories[c] = cats
            n_categories[c] = k
            targets[c] = target_counts
            codes[c] = code

        w = np.ones(n_train, dtype=np.float64)
        n_zeroed = 0
        if self.drop_zero_target:
            sentinel_mask = np.zeros(n_train, dtype=bool)
            offending: list[str] = []
            for c in self.controls:
                m = codes[c] < 0
                if m.any():
                    offending.append(c)
                sentinel_mask |= m
            if sentinel_mask.any():
                w[sentinel_mask] = 0.0
                n_zeroed = int(sentinel_mask.sum())
                if n_train > 0 and n_zeroed == n_train:
                    raise RuntimeError(
                        f"all {n_train} households zeroed by controls with train-only "
                        f"categories: {offending}"
                    )

        max_err = 0.0
        per_control_err: dict[str, float] = dict.fromkeys(self.controls, 0.0)
        unmet_cells: list[list[Any]] = []
        converged = False
        iters = 0

        for epoch in range(1, self.max_iters + 1):
            iters = epoch
            for c in self.controls:
                code = codes[c]
                target_counts = targets[c]
                k = n_categories[c]
                valid = code >= 0
                m = np.bincount(code[valid], weights=w[valid], minlength=k)
                factor = np.ones(k, dtype=np.float64)
                nz = (target_counts > 0) & (m > 0)
                factor[nz] = target_counts[nz] / m[nz]
                safe_code = np.where(valid, code, k)
                factor_padded = np.concatenate([factor, np.ones(1, dtype=np.float64)])
                w = w * factor_padded[safe_code]

            max_err = 0.0
            per_control_err = {}
            unmet_cells = []
            for c in self.controls:
                code = codes[c]
                target_counts = targets[c]
                k = n_categories[c]
                valid = code >= 0
                m = np.bincount(code[valid], weights=w[valid], minlength=k)
                nz = (target_counts > 0) & (m > 0)
                if nz.any():
                    rel = np.abs(m[nz] - target_counts[nz]) / target_counts[nz]
                    c_err = float(rel.max())
                else:
                    c_err = 0.0
                per_control_err[c] = c_err
                max_err = max(max_err, c_err)
                unmet_mask = (target_counts > 0) & (m == 0)
                for idx in np.flatnonzero(unmet_mask):
                    unmet_cells.append([c, categories[c][int(idx)]])

            if max_err < self.tol:
                converged = True
                break

        self._w = w
        self._tokens = np.ascontiguousarray(
            artifacts.split_tokens(split), dtype=np.int32
        )

        sq = float((w**2).sum())
        ess = float((w.sum() ** 2) / sq) if sq > 0 else 0.0

        self.fit_info = {
            "method": "ipf",
            "n_train": int(n_train),
            "controls": list(self.controls),
            "controls_source": self.controls_source,
            "iters": int(iters),
            "converged": bool(converged),
            "max_rel_err": float(max_err),
            "per_control_max_rel_err": {
                c: float(v) for c, v in per_control_err.items()
            },
            "unmet_cells": unmet_cells,
            "n_zeroed_households": int(n_zeroed),
            "weight_min": float(w.min()) if n_train else 0.0,
            "weight_max": float(w.max()) if n_train else 0.0,
            "ess": ess,
        }

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._w is None or self._tokens is None:
            raise RuntimeError("not fitted")
        return weighted_resample(self._tokens, self._w, n, seed)

    def save(self, path: Path) -> None:
        if self._w is None or self._tokens is None:
            raise RuntimeError("not fitted")
        save_resampler(Path(path), self._w, self._tokens, self._config(), self.fit_info)

    def load(self, path: Path) -> None:
        w, tokens, config, fit_info = load_resampler(Path(path))
        self._w = w
        self._tokens = tokens
        self.fit_info = fit_info
        self.controls = list(config.get("controls", self.controls))
        self.controls_source = config.get("controls_source", self.controls_source)
        self.tol = config.get("tol", self.tol)
        self.max_iters = config.get("max_iters", self.max_iters)
        self.drop_zero_target = config.get("drop_zero_target", self.drop_zero_target)
