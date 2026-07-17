from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

from diarybridge.baselines.data_io import Artifacts
from diarybridge.eval.canonicalize import canonicalize, read_counts

TASKS = ("trip_mode", "vehicle_count")

_TRIP_FEATURE_KEYS = ("trip.departure_time_hhmm", "trip.o_activity", "trip.d_activity")


@dataclass(frozen=True)
class DownstreamConfig:
    n_train: int | None = None
    seed: int = 0
    eval_split: str = "test"

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> DownstreamConfig:
        n = m.get("n_train", cls.n_train)
        return cls(
            n_train=None if n is None else int(n),
            seed=int(m.get("seed", cls.seed)),
            eval_split=str(m.get("eval_split", cls.eval_split)),
        )


@dataclass
class DownstreamReference:
    scores: dict[str, tuple[float, float] | None]
    test_tables: dict[str, tuple[np.ndarray, np.ndarray]]


def _code_lut(artifacts: Artifacts, field_key: str) -> np.ndarray:
    # token id -> dense per-field value index; PAD/MISSING/NA/illegal -> -1
    lut = np.full(artifacts.vocab_size + 1, -1, dtype=np.int64)
    ids = artifacts.field_ids[field_key]
    lut[ids] = np.arange(ids.shape[0], dtype=np.int64)
    return lut


def _coded(tokens_1d: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[np.clip(tokens_1d, 0, lut.shape[0] - 1)]


def trip_mode_table(
    tokens: np.ndarray, artifacts: Artifacts
) -> tuple[np.ndarray, np.ndarray]:
    # features: household attrs + the traveler's person attrs + departure bin + o/d
    # activities; travel_mode (the label) and co_travelers are never features
    counts = read_counts(tokens, artifacts)
    person_cap = artifacts.caps["persons"]
    trip_cap = artifacts.caps["trips"]
    active = np.arange(trip_cap)[None, None, :] < counts.n_trip[:, :, None]
    active &= np.arange(person_cap)[None, :, None] < counts.n_per[:, None, None]
    rows, ps, ts = np.nonzero(active)

    cols: list[np.ndarray] = []
    for i, key in enumerate(artifacts.hh_keys):
        cols.append(
            _coded(tokens[rows, artifacts.hh_pos[i]], _code_lut(artifacts, key))
        )
    for j, key in enumerate(artifacts.person_keys):
        cols.append(
            _coded(tokens[rows, artifacts.person_pos[ps, j]], _code_lut(artifacts, key))
        )
    for key in _TRIP_FEATURE_KEYS:
        j = artifacts.trip_keys.index(key)
        cols.append(
            _coded(
                tokens[rows, artifacts.trip_pos[ps, ts, j]], _code_lut(artifacts, key)
            )
        )
    mode_j = artifacts.trip_keys.index("trip.travel_mode")
    y = _coded(
        tokens[rows, artifacts.trip_pos[ps, ts, mode_j]],
        _code_lut(artifacts, "trip.travel_mode"),
    )
    x = (
        np.column_stack(cols)
        if rows.shape[0]
        else np.zeros(
            (0, len(artifacts.hh_keys) + len(artifacts.person_keys) + 3), dtype=np.int64
        )
    )
    keep = y >= 0
    return x[keep], y[keep]


def vehicle_count_table(
    tokens: np.ndarray, artifacts: Artifacts
) -> tuple[np.ndarray, np.ndarray]:
    # features: household attrs + n_persons; the vehicle block never leaks in
    counts = read_counts(tokens, artifacts)
    cols = [
        _coded(tokens[:, artifacts.hh_pos[i]], _code_lut(artifacts, key))
        for i, key in enumerate(artifacts.hh_keys)
    ]
    cols.append(counts.n_per)
    x = np.column_stack(cols)
    y = np.clip(counts.n_veh, 0, 2)  # vehicle-count class: 0 / 1 / 2+
    return x, y


def _tables(
    tokens: np.ndarray, artifacts: Artifacts
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "trip_mode": trip_mode_table(tokens, artifacts),
        "vehicle_count": vehicle_count_table(tokens, artifacts),
    }


def _fit_eval(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
) -> tuple[float, float] | None:
    if x_tr.shape[0] == 0 or x_te.shape[0] == 0 or np.unique(y_tr).shape[0] < 2:
        return None
    # one fixed classifier config shared by every data source: the comparison is
    # between data sources, not classifiers
    clf = HistGradientBoostingClassifier(random_state=seed)
    clf.fit(x_tr, y_tr)
    pred = clf.predict(x_te)
    return (
        float(accuracy_score(y_te, pred)),
        float(f1_score(y_te, pred, average="macro")),
    )


def trtr_reference(artifacts: Artifacts, cfg: DownstreamConfig) -> DownstreamReference:
    train = artifacts.split_tokens("train")
    if cfg.n_train is not None:
        train = train[: cfg.n_train]
    train_tables = _tables(train, artifacts)
    test_tables = _tables(artifacts.split_tokens(cfg.eval_split), artifacts)
    scores = {
        task: _fit_eval(*train_tables[task], *test_tables[task], cfg.seed)
        for task in TASKS
    }
    return DownstreamReference(scores=scores, test_tables=test_tables)


def downstream_metrics(
    samples: np.ndarray,
    artifacts: Artifacts,
    cfg: DownstreamConfig,
    ref: DownstreamReference,
) -> dict[str, Any]:
    canon, _ = canonicalize(samples, artifacts)
    if cfg.n_train is not None:
        canon = canon[: cfg.n_train]
    gen_tables = _tables(canon, artifacts)

    out: dict[str, Any] = {}
    for task in TASKS:
        prefix = f"downstream.{task}"
        x_tr, y_tr = gen_tables[task]
        out[f"{prefix}_tstr_n"] = int(x_tr.shape[0])
        res = _fit_eval(x_tr, y_tr, *ref.test_tables[task], cfg.seed)
        if res is None:
            continue
        acc, f1 = res
        out[f"{prefix}_tstr_acc"] = acc
        out[f"{prefix}_tstr_f1"] = f1
        trtr = ref.scores.get(task)
        if trtr is None:
            continue
        trtr_acc, trtr_f1 = trtr
        out[f"{prefix}_trtr_acc"] = trtr_acc
        out[f"{prefix}_trtr_f1"] = trtr_f1
        out[f"{prefix}_ratio_acc"] = acc / trtr_acc if trtr_acc > 0 else None
        out[f"{prefix}_ratio_f1"] = f1 / trtr_f1 if trtr_f1 > 0 else None
    return out
