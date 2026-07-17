from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from diarybridge.baselines.data_io import Artifacts, to_frames
from diarybridge.baselines.ipf import load_resampler, save_resampler, weighted_resample

_DEFAULT_HOUSEHOLD_CONTROLS = [
    "area_type",
    "home_type",
    "home_ownership",
    "hh_income_broad",
    "n_vehicles",
    "n_persons",
]
_DEFAULT_PERSON_CONTROLS = ["age", "employment_status", "license"]


class IPUSynthesizer:
    def __init__(
        self,
        *,
        household_controls: list[str] | None = None,
        person_controls: list[str] | None = None,
        controls_source: str = "test",
        tol: float = 1e-3,
        max_iters: int = 500,
        stall_eps: float = 1e-9,
        stall_patience: int = 10,
        drop_zero_target_household: bool = True,
    ) -> None:
        self.household_controls = (
            list(household_controls)
            if household_controls is not None
            else list(_DEFAULT_HOUSEHOLD_CONTROLS)
        )
        self.person_controls = (
            list(person_controls)
            if person_controls is not None
            else list(_DEFAULT_PERSON_CONTROLS)
        )
        self.controls_source = controls_source
        self.tol = tol
        self.max_iters = max_iters
        self.stall_eps = stall_eps
        self.stall_patience = stall_patience
        self.drop_zero_target_household = drop_zero_target_household
        self._w: np.ndarray | None = None
        self._tokens: np.ndarray | None = None
        self.fit_info: dict[str, object] = {}

    def _config(self) -> dict[str, Any]:
        return {
            "household_controls": list(self.household_controls),
            "person_controls": list(self.person_controls),
            "controls_source": self.controls_source,
            "tol": self.tol,
            "max_iters": self.max_iters,
            "stall_eps": self.stall_eps,
            "stall_patience": self.stall_patience,
            "drop_zero_target_household": self.drop_zero_target_household,
        }

    def fit(self, artifacts: Artifacts, split: str) -> None:
        train_frames = to_frames(artifacts.split_tokens(split), artifacts)
        source_frames = to_frames(
            artifacts.split_tokens(self.controls_source), artifacts
        )

        hh_train = train_frames.households
        hh_source = source_frames.households
        persons_train = train_frames.persons
        persons_source = source_frames.persons

        missing_hh = [c for c in self.household_controls if c not in hh_train.columns]
        if missing_hh:
            raise ValueError(
                f"unknown household controls {missing_hh}; "
                f"available columns: {sorted(hh_train.columns)}"
            )
        missing_person = [
            c for c in self.person_controls if c not in persons_train.columns
        ]
        if missing_person:
            raise ValueError(
                f"unknown person controls {missing_person}; "
                f"available columns: {sorted(persons_train.columns)}"
            )

        n_train = len(hh_train)

        cell_kind: list[str] = []
        cell_col: list[str] = []
        cell_value: list[int] = []
        a_blocks: list[np.ndarray] = []
        t_blocks: list[np.ndarray] = []

        for c in self.household_controls:
            # domain = train ∪ source so train-only categories form real T=0 cells
            # for the zero-target policies
            cats = sorted(
                set(hh_source[c].unique().tolist()) | set(hh_train[c].unique().tolist())
            )
            cat_index = {v: i for i, v in enumerate(cats)}
            k = len(cats)
            src_codes = hh_source[c].map(cat_index).astype(np.int64).to_numpy()
            target_counts = np.bincount(src_codes, minlength=k).astype(np.float64)
            codes = hh_train[c].map(cat_index).astype(np.int64).to_numpy()
            block = np.zeros((n_train, k), dtype=np.float64)
            block[np.arange(n_train), codes] = 1.0

            a_blocks.append(block)
            t_blocks.append(target_counts)
            cell_kind.extend(["household"] * k)
            cell_col.extend([c] * k)
            cell_value.extend(cats)

        for c in self.person_controls:
            cats = sorted(
                set(persons_source[c].unique().tolist())
                | set(persons_train[c].unique().tolist())
            )
            cat_index = {v: i for i, v in enumerate(cats)}
            k = len(cats)
            src_codes = persons_source[c].map(cat_index).astype(np.int64).to_numpy()
            target_counts = np.bincount(src_codes, minlength=k).astype(np.float64)
            ct = pd.crosstab(persons_train["hh_idx"], persons_train[c])
            ct = ct.reindex(index=range(n_train), columns=cats, fill_value=0)
            block = ct.to_numpy(dtype=np.float64)

            a_blocks.append(block)
            t_blocks.append(target_counts)
            cell_kind.extend(["person"] * k)
            cell_col.extend([c] * k)
            cell_value.extend(cats)

        a = np.concatenate(a_blocks, axis=1)
        t = np.concatenate(t_blocks)
        n_cells = a.shape[1]
        assert a.shape == (n_train, n_cells)

        kinds = np.array(cell_kind)
        cols = np.array(cell_col)

        w = np.ones(n_train, dtype=np.float64)
        n_zeroed = 0
        zero_target_person_cells = int(((kinds == "person") & (t == 0)).sum())

        zero_hh_mask = (kinds == "household") & (t == 0)
        if self.drop_zero_target_household and zero_hh_mask.any():
            incident = (a[:, zero_hh_mask] > 0).any(axis=1)
            if incident.any():
                w[incident] = 0.0
                n_zeroed = int(incident.sum())
                if n_train > 0 and n_zeroed == n_train:
                    offending_cols = sorted(set(cols[zero_hh_mask].tolist()))
                    raise RuntimeError(
                        f"all {n_train} households zeroed by household controls with "
                        f"train-only categories: {offending_cols}"
                    )

        s0 = a.T @ w
        unreachable_mask = (t > 0) & (s0 == 0)
        n_unreachable_cells = int(unreachable_mask.sum())

        evaluable_mask = (t > 0) & ~unreachable_mask
        evaluable_idx = np.flatnonzero(evaluable_mask)

        best_delta = float("inf")
        best_w = w.copy()
        best_iter = 0
        best_avg = 0.0
        prev_delta: float | None = None
        stall_count = 0
        converged = False
        stalled = False
        iters = 0
        final_delta = 0.0

        for epoch in range(1, self.max_iters + 1):
            iters = epoch
            for j in range(n_cells):
                tj = t[j]
                if tj <= 0:
                    continue
                col = a[:, j]
                s = float(col @ w)
                if s > 0:
                    w = w * np.where(col > 0, tj / s, 1.0)

            achieved = a.T @ w
            if evaluable_idx.size:
                errs = (
                    np.abs(achieved[evaluable_idx] - t[evaluable_idx])
                    / t[evaluable_idx]
                )
                delta = float(errs.max())
                delta_avg = float(errs.mean())
            else:
                delta = 0.0
                delta_avg = 0.0
            final_delta = delta

            if delta < best_delta:
                best_delta = delta
                best_w = w.copy()
                best_iter = epoch
                best_avg = delta_avg

            if delta < self.tol:
                converged = True
                break

            if prev_delta is not None and abs(prev_delta - delta) < self.stall_eps:
                stall_count += 1
                if stall_count >= self.stall_patience:
                    stalled = True
                    break
            else:
                stall_count = 0
            prev_delta = delta

        self._w = best_w
        self._tokens = np.ascontiguousarray(
            artifacts.split_tokens(split), dtype=np.int32
        )

        sq = float((best_w**2).sum())
        ess = float((best_w.sum() ** 2) / sq) if sq > 0 else 0.0

        achieved_best = a.T @ best_w
        achieved_vs_target: dict[str, list[float]] = {}
        for idx in range(n_cells):
            key = f"{cols[idx]}={int(cell_value[idx])}"
            achieved_vs_target[key] = [float(t[idx]), float(achieved_best[idx])]

        self.fit_info = {
            "method": "ipu",
            "n_train": int(n_train),
            "household_controls": list(self.household_controls),
            "person_controls": list(self.person_controls),
            "controls_source": self.controls_source,
            "iters": int(iters),
            "converged": bool(converged),
            "stalled": bool(stalled),
            "final_max_rel_err": float(final_delta),
            "best_max_rel_err": float(best_delta),
            "best_iter": int(best_iter),
            "avg_rel_err": float(best_avg),
            "n_unreachable_cells": n_unreachable_cells,
            "zero_target_person_cells": zero_target_person_cells,
            "n_zeroed_households": int(n_zeroed),
            "weight_min": float(best_w.min()) if n_train else 0.0,
            "weight_max": float(best_w.max()) if n_train else 0.0,
            "ess": ess,
            "achieved_vs_target": achieved_vs_target,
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
        self.household_controls = list(
            config.get("household_controls", self.household_controls)
        )
        self.person_controls = list(config.get("person_controls", self.person_controls))
        self.controls_source = config.get("controls_source", self.controls_source)
        self.tol = config.get("tol", self.tol)
        self.max_iters = config.get("max_iters", self.max_iters)
        self.stall_eps = config.get("stall_eps", self.stall_eps)
        self.stall_patience = config.get("stall_patience", self.stall_patience)
        self.drop_zero_target_household = config.get(
            "drop_zero_target_household", self.drop_zero_target_household
        )
