from __future__ import annotations

import json
import pickle
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from diarybridge.baselines.data_io import Artifacts, Frames, from_frames, to_frames

_TRIP_FIELDS = (
    "o_activity",
    "d_activity",
    "travel_mode",
    "departure_time_hhmm",
    "co_travelers",
)


def _short(key: str) -> str:
    return key.split(".", 1)[1]


def _to_state(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(str)


# pgmpy is fit-time only; never imported from load/sample paths.


def _import_pgmpy() -> dict[str, Any]:
    try:
        # Narrowly scoped: importing pgmpy.estimators triggers a FutureWarning
        # (StructureScore deprecation) as a side effect of its own __init__.py.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pgmpy as _pgmpy_pkg

            try:
                from pgmpy.models import DiscreteBayesianNetwork as Net
            except ImportError:
                from pgmpy.models import BayesianNetwork as Net
            try:
                from pgmpy.estimators import BIC as Score
            except ImportError:
                from pgmpy.estimators import BicScore as Score
            from pgmpy.estimators import BayesianEstimator, HillClimbSearch

            try:
                from pgmpy.estimators import ExpertKnowledge
            except ImportError:
                ExpertKnowledge = None
    except ImportError as e:
        raise ImportError(
            "pgmpy is required for the bn baseline: uv sync --extra baselines"
        ) from e

    return {
        "Net": Net,
        "Score": Score,
        "BayesianEstimator": BayesianEstimator,
        "HillClimbSearch": HillClimbSearch,
        "ExpertKnowledge": ExpertKnowledge,
        "version": getattr(_pgmpy_pkg, "__version__", "unknown"),
    }


def _hill_climb(
    df: pd.DataFrame,
    pg: dict[str, Any],
    max_indegree: int,
    forbidden_edges: list[tuple[str, str]],
) -> Any:
    # Narrowly scoped: HillClimbSearch's constructor emits a FutureWarning
    # pointing at the pgmpy.causal_discovery replacement.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        hc = pg["HillClimbSearch"](df)
    score = pg["Score"](df)
    expert_knowledge_cls = pg["ExpertKnowledge"]
    # Drift shim: recent pgmpy 1.x takes expert_knowledge=ExpertKnowledge(forbidden_edges=...);
    # older 1.x releases took black_list=... directly.
    if expert_knowledge_cls is not None:
        ek = expert_knowledge_cls(forbidden_edges=list(forbidden_edges))
        return hc.estimate(
            scoring_method=score,
            max_indegree=max_indegree,
            expert_knowledge=ek,
            show_progress=False,
        )
    return hc.estimate(
        scoring_method=score,
        max_indegree=max_indegree,
        black_list=list(forbidden_edges),
        show_progress=False,
    )


def _fit_bn(
    df: pd.DataFrame,
    max_indegree: int,
    equivalent_sample_size: float,
    forbidden_edges: list[tuple[str, str]],
    pg: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    dag = _hill_climb(df, pg, max_indegree, forbidden_edges)
    net = pg["Net"]()
    # Re-add every column as a node explicitly: guards against pgmpy releases whose
    # estimate() might drop nodes left isolated (no edges) by the structure search.
    net.add_nodes_from(list(df.columns))
    net.add_edges_from(dag.edges())
    # Narrowly scoped: BayesianEstimator's constructor emits a FutureWarning
    # pointing at the DiscreteBayesianEstimator replacement.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        estimator = pg["BayesianEstimator"](net, df)
    cpds = estimator.get_parameters(
        prior_type="BDeu", equivalent_sample_size=equivalent_sample_size
    )
    cpd_by_var = {cpd.variable: cpd for cpd in cpds}
    edges = [(str(u), str(v)) for u, v in net.edges()]
    return cpd_by_var, edges


# _PlainBN holds a plain-data extraction of a fitted pgmpy BN (no pgmpy
# objects retained), so load/sample paths never need pgmpy installed.


def _topo_order(nodes: list[str], parents: dict[str, list[str]]) -> list[str]:
    indegree = {n: len(parents[n]) for n in nodes}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for n in nodes:
        for p in parents[n]:
            children[p].append(n)
    queue: deque[str] = deque(n for n in nodes if indegree[n] == 0)
    order: list[str] = []
    while queue:
        n = queue.popleft()
        order.append(n)
        for c in children[n]:
            indegree[c] -= 1
            if indegree[c] == 0:
                queue.append(c)
    if len(order) != len(nodes):
        raise RuntimeError("cycle detected while computing BN topological order")
    return order


@dataclass
class _PlainBN:
    nodes: list[str]
    topo_order: list[str]
    parents: dict[str, list[str]]
    states: dict[str, list[str]]
    cpds: dict[str, np.ndarray]

    def parent_cards(self, node: str) -> list[int]:
        return [len(self.states[p]) for p in self.parents[node]]

    def ancestral_sample(
        self,
        rng: np.random.Generator,
        n: int,
        evidence: dict[str, np.ndarray] | None = None,
        mode: bool = False,
    ) -> dict[str, np.ndarray]:
        evidence = evidence or {}
        samples: dict[str, np.ndarray] = {}
        for node in self.topo_order:
            if node in evidence:
                samples[node] = np.asarray(evidence[node], dtype=np.int64)
                continue
            parent_names = self.parents[node]
            card = len(self.states[node])
            cpd = self.cpds[node]  # [card, prod(parent_cards)]
            if parent_names:
                parent_cards = self.parent_cards(node)
                parent_idx = [samples[p] for p in parent_names]
                col = np.ravel_multi_index(parent_idx, dims=tuple(parent_cards))
            else:
                col = np.zeros(n, dtype=np.int64)
            probs = cpd[:, col]  # [card, n]
            if mode:
                idx = probs.argmax(axis=0)
            else:
                cum = np.cumsum(probs, axis=0)
                u = rng.random(n)
                idx = (u[None, :] > cum).sum(axis=0)
            samples[node] = np.clip(idx, 0, card - 1).astype(np.int64)
        return samples


def _extract_plain_bn(cpd_by_var: dict[str, Any], nodes: list[str]) -> _PlainBN:
    parents: dict[str, list[str]] = {}
    states: dict[str, list[str]] = {}
    cpds: dict[str, np.ndarray] = {}
    for node in nodes:
        cpd = cpd_by_var[node]
        # Evidence order = cpd.variables[1:]; pgmpy's get_values() reshapes the CPD's
        # underlying C-order buffer to [card, prod(evidence_card)], i.e. column index
        # is exactly np.ravel_multi_index(evidence_state_idxs, dims=evidence_cards) in
        # that same order (verified against installed pgmpy source/behavior).
        evidence = [str(v) for v in cpd.variables[1:]]
        parents[node] = evidence
        states[node] = [str(s) for s in cpd.state_names[node]]
        cpds[node] = np.asarray(cpd.get_values(), dtype=np.float64)
    topo = _topo_order(nodes, parents)
    return _PlainBN(
        nodes=list(nodes), topo_order=topo, parents=parents, states=states, cpds=cpds
    )


def _decode(plain: _PlainBN, node: str, idx: np.ndarray) -> np.ndarray:
    lut = np.array([int(s) for s in plain.states[node]], dtype=np.int64)
    return lut[idx]


def _encode(plain: _PlainBN, node: str, values: np.ndarray) -> np.ndarray:
    lut = {s: i for i, s in enumerate(plain.states[node])}
    idx = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        key = str(int(v))
        if key not in lut:
            raise RuntimeError(
                f"value {key} for node {node!r} not observed in training states"
            )
        idx[i] = lut[key]
    return idx


@dataclass
class _BackoffTable:
    target: str
    condition_chains: list[list[str]]
    alpha: float
    min_count: int
    domain: np.ndarray
    levels: list[dict[tuple[int, ...], np.ndarray]]

    @property
    def k(self) -> int:
        return int(self.domain.shape[0])

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        target: str,
        condition_chains: list[list[str]],
        alpha: float,
        min_count: int,
    ) -> _BackoffTable:
        if len(df) == 0:
            raise ValueError(f"cannot fit backoff table for {target!r} on empty data")
        target_vals = df[target].to_numpy(dtype=np.int64)
        domain = np.array(sorted(set(target_vals.tolist())), dtype=np.int64)
        target_to_idx = {int(v): i for i, v in enumerate(domain)}
        target_idx = np.array(
            [target_to_idx[int(v)] for v in target_vals], dtype=np.int64
        )
        k = domain.shape[0]

        levels: list[dict[tuple[int, ...], np.ndarray]] = []
        for cond_cols in condition_chains:
            counts_by_key: dict[tuple[int, ...], np.ndarray] = {}
            if cond_cols:
                cond_vals = df[cond_cols].to_numpy(dtype=np.int64)
                keys = [tuple(int(v) for v in row) for row in cond_vals]
            else:
                keys = [()] * len(df)
            for key, ti in zip(keys, target_idx, strict=True):
                arr = counts_by_key.get(key)
                if arr is None:
                    arr = np.zeros(k, dtype=np.int64)
                    counts_by_key[key] = arr
                arr[int(ti)] += 1
            levels.append(counts_by_key)

        return cls(
            target=target,
            condition_chains=[list(c) for c in condition_chains],
            alpha=float(alpha),
            min_count=int(min_count),
            domain=domain,
            levels=levels,
        )

    def _level_probs(self, level_idx: int, key: tuple[int, ...]) -> np.ndarray | None:
        counts = self.levels[level_idx].get(key)
        if counts is None:
            return None
        total = int(counts.sum())
        if total == 0:
            return None
        is_last = level_idx == len(self.condition_chains) - 1
        if not is_last and total < self.min_count:
            return None
        k = self.k
        return (counts.astype(np.float64) + self.alpha) / (total + self.alpha * k)

    def resolve(self, values: dict[str, int]) -> tuple[np.ndarray, int]:
        for level_idx, cond_cols in enumerate(self.condition_chains):
            key = tuple(int(values[c]) for c in cond_cols)
            probs = self._level_probs(level_idx, key)
            if probs is not None:
                return probs, level_idx
        raise RuntimeError(
            f"backoff table for {self.target!r} did not resolve at marginal level"
        )

    def sample(
        self,
        rng: np.random.Generator,
        cond_rows: dict[str, np.ndarray],
        n: int,
        mode: bool = False,
    ) -> np.ndarray:
        out = np.zeros(n, dtype=np.int64)
        pending = np.arange(n)
        for level_idx, cond_cols in enumerate(self.condition_chains):
            if pending.size == 0:
                break
            if cond_cols:
                cols_data = [cond_rows[c][pending] for c in cond_cols]
                keys = list(zip(*(col.tolist() for col in cols_data), strict=True))
            else:
                keys = [()] * pending.size

            # Group pending rows by condition key so we draw once per unique key,
            # not once per row.
            groups: dict[tuple[int, ...], list[int]] = {}
            for local_i, key in enumerate(keys):
                groups.setdefault(key, []).append(local_i)

            resolved_local: list[int] = []
            for key, local_idxs in groups.items():
                probs = self._level_probs(level_idx, key)
                if probs is None:
                    continue
                if mode:
                    draws = np.full(
                        len(local_idxs), int(np.argmax(probs)), dtype=np.int64
                    )
                else:
                    draws = rng.choice(self.k, size=len(local_idxs), p=probs)
                global_idxs = pending[np.array(local_idxs, dtype=np.int64)]
                out[global_idxs] = self.domain[draws]
                resolved_local.extend(local_idxs)

            if resolved_local:
                keep = np.ones(pending.size, dtype=bool)
                keep[np.array(resolved_local, dtype=np.int64)] = False
                pending = pending[keep]

        if pending.size:
            raise RuntimeError(
                f"backoff table for {self.target!r} left {pending.size} rows unresolved"
            )
        return out


# o(k+1) := d(k) clamp — remapped through VALUES, never raw ids: the two
# fields share a value domain but occupy disjoint token-id ranges.


def _remap_value(
    artifacts: Artifacts, src_key: str, dst_key: str, ids: np.ndarray
) -> np.ndarray:
    src_spec = artifacts.vocab["fields"][src_key]
    dst_spec = artifacts.vocab["fields"][dst_key]
    src_ids = [int(v) for v in src_spec["ids"]]
    src_values = [int(v) for v in src_spec["values"]]
    dst_ids = [int(v) for v in dst_spec["ids"]]
    dst_values = [int(v) for v in dst_spec["values"]]
    if sorted(src_values) != sorted(dst_values):
        raise ValueError(
            f"{src_key} and {dst_key} value domains differ; cannot remap through values"
        )

    value_to_dst_id = dict(zip(dst_values, dst_ids, strict=True))
    lut = np.arange(
        artifacts.vocab_size, dtype=np.int64
    )  # identity default: specials map to selves
    for sid, val in zip(src_ids, src_values, strict=True):
        lut[sid] = value_to_dst_id[val]

    safe_ids = np.clip(np.asarray(ids, dtype=np.int64), 0, artifacts.vocab_size - 1)
    return lut[safe_ids]


# co_travelers legality clamp: clear the self-bit and bits >= n_persons, then
# remap through VALUES; masks outside the observed vocabulary fall back to the
# empty mask (traveled alone).


def _clamp_comask(
    artifacts: Artifacts,
    key: str,
    ids: np.ndarray,
    slots: np.ndarray,
    n_persons: np.ndarray,
) -> np.ndarray:
    spec = artifacts.vocab["fields"][key]
    field_ids = np.asarray(spec["ids"], dtype=np.int64)
    values = np.asarray(spec["values"], dtype=np.int64)
    id_to_value = np.full(artifacts.vocab_size, -1, dtype=np.int64)
    id_to_value[field_ids] = values
    max_value = int(values.max())
    value_to_id = np.full(max_value + 1, -1, dtype=np.int64)
    value_to_id[values] = field_ids
    if value_to_id[0] < 0:
        raise ValueError(f"{key} vocabulary lacks the empty mask")
    empty_id = int(value_to_id[0])

    ids = np.asarray(ids, dtype=np.int64)
    masks = id_to_value[np.clip(ids, 0, artifacts.vocab_size - 1)]
    named = masks >= 0  # non-mask tokens (e.g. [MISSING]) pass through unchanged
    m = (
        masks[named]
        & ~(np.int64(1) << slots[named])
        & ((np.int64(1) << n_persons[named]) - 1)
    )
    mapped = value_to_id[m]
    out = ids.copy()
    out[named] = np.where(mapped >= 0, mapped, empty_id)
    return out


class BNSynthesizer:
    def __init__(
        self,
        *,
        max_indegree: int = 3,
        equivalent_sample_size: float = 5.0,
        vehicle_parents: list[str] | None = None,
        person_context: list[str] | None = None,
        table_alpha: float = 0.5,
        backoff_min_count: int = 25,
    ) -> None:
        self.max_indegree = max_indegree
        self.equivalent_sample_size = equivalent_sample_size
        self.vehicle_parents = (
            list(vehicle_parents)
            if vehicle_parents is not None
            else ["hh_income_broad", "n_vehicles"]
        )
        self.person_context = (
            list(person_context)
            if person_context is not None
            else ["age", "employment_status"]
        )
        self.table_alpha = table_alpha
        self.backoff_min_count = backoff_min_count

        self._household_bn: _PlainBN | None = None
        self._person_bn: _PlainBN | None = None
        self._vehicle_tables: dict[str, _BackoffTable] | None = None
        self._o0_table: _BackoffTable | None = None
        self._d0_table: _BackoffTable | None = None
        self._mode_table: _BackoffTable | None = None
        self._dep0_table: _BackoffTable | None = None
        self._d_table: _BackoffTable | None = None
        self._dep_table: _BackoffTable | None = None
        self._co_table: _BackoffTable | None = None
        self._artifacts: Artifacts | None = None
        self.split: str | None = None
        self.fit_info: dict[str, object] = {}

    def _config(self) -> dict[str, Any]:
        return {
            "max_indegree": self.max_indegree,
            "equivalent_sample_size": self.equivalent_sample_size,
            "vehicle_parents": list(self.vehicle_parents),
            "person_context": list(self.person_context),
            "table_alpha": self.table_alpha,
            "backoff_min_count": self.backoff_min_count,
            "split": self.split,
        }

    def _field_names(self) -> tuple[list[str], list[str], list[str], list[str]]:
        assert self._artifacts is not None
        hh_cols = [_short(k) for k in self._artifacts.hh_keys]
        veh_keys = [_short(k) for k in self._artifacts.veh_keys]
        person_keys = [_short(k) for k in self._artifacts.person_keys]
        hh_context_cols = [*hh_cols, "n_vehicles", "n_persons"]
        return hh_cols, veh_keys, person_keys, hh_context_cols

    def fit(self, artifacts: Artifacts, split: str) -> None:
        pg = _import_pgmpy()
        frames = to_frames(artifacts.split_tokens(split), artifacts)
        households, vehicles, persons, trips = (
            frames.households,
            frames.vehicles,
            frames.persons,
            frames.trips,
        )
        n_train = len(households)

        hh_cols = [_short(k) for k in artifacts.hh_keys]
        hh_context_cols = [*hh_cols, "n_vehicles", "n_persons"]

        # 1. Household BN (unconstrained structure search).
        hh_df = _to_state(households[hh_context_cols])
        hh_cpds, hh_edges = _fit_bn(
            hh_df, self.max_indegree, self.equivalent_sample_size, [], pg
        )
        self._household_bn = _extract_plain_bn(hh_cpds, hh_context_cols)

        # 2. Vehicle backoff tables: one per field, vehicles i.i.d. across slots given household.
        missing_vp = [c for c in self.vehicle_parents if c not in hh_context_cols]
        if missing_vp:
            raise ValueError(
                f"unknown vehicle_parents {missing_vp}; available: {hh_context_cols}"
            )
        veh_keys = [_short(k) for k in artifacts.veh_keys]
        veh_joined = vehicles.merge(
            households[["hh_idx", *self.vehicle_parents]], on="hh_idx", how="left"
        )
        veh_chains = [list(self.vehicle_parents), [self.vehicle_parents[0]], []]
        self._vehicle_tables = {
            field: _BackoffTable.fit(
                veh_joined, field, veh_chains, self.table_alpha, self.backoff_min_count
            )
            for field in veh_keys
        }

        # 3. Person BN: hh columns forced upstream of person vars via forbidden edges.
        if set(persons["hh_idx"].unique().tolist()) != set(
            households["hh_idx"].unique().tolist()
        ):
            raise AssertionError(
                "every train household must contribute at least one person"
            )
        person_keys = [_short(k) for k in artifacts.person_keys]
        person_nodes = [*person_keys, "n_trips"]
        person_joined = persons.merge(
            households[["hh_idx", *hh_context_cols]], on="hh_idx", how="left"
        )
        person_all_cols = [*person_nodes, *hh_context_cols]
        person_df = _to_state(person_joined[person_all_cols])
        forbidden = [(p, h) for p in person_nodes for h in hh_context_cols]
        person_cpds, person_edges = _fit_bn(
            person_df, self.max_indegree, self.equivalent_sample_size, forbidden, pg
        )
        self._person_bn = _extract_plain_bn(person_cpds, person_all_cols)

        # 4. Trip backoff tables.
        missing_ctx = [c for c in self.person_context if c not in person_keys]
        if missing_ctx:
            raise ValueError(
                f"unknown person_context {missing_ctx}; available: {person_keys}"
            )
        ctx = list(self.person_context)

        trip0 = trips[trips["trip_slot"] == 0].merge(
            persons[["hh_idx", "slot", *ctx]],
            left_on=["hh_idx", "person_slot"],
            right_on=["hh_idx", "slot"],
            how="left",
        )
        self._o0_table = _BackoffTable.fit(
            trip0,
            "o_activity",
            [ctx, [ctx[0]], []],
            self.table_alpha,
            self.backoff_min_count,
        )
        self._d0_table = _BackoffTable.fit(
            trip0,
            "d_activity",
            [["o_activity", *ctx], ["o_activity"], []],
            self.table_alpha,
            self.backoff_min_count,
        )
        self._dep0_table = _BackoffTable.fit(
            trip0,
            "departure_time_hhmm",
            [["d_activity", *ctx], ["d_activity"], []],
            self.table_alpha,
            self.backoff_min_count,
        )

        # mode|d_activity,ctx does not depend on trip position: fit once on all trips
        # and reuse for both the first trip and every later trip.
        trips_ctx = trips.merge(
            persons[["hh_idx", "slot", *ctx]],
            left_on=["hh_idx", "person_slot"],
            right_on=["hh_idx", "slot"],
            how="left",
        )
        self._mode_table = _BackoffTable.fit(
            trips_ctx,
            "travel_mode",
            [["d_activity", *ctx], ["d_activity"], []],
            self.table_alpha,
            self.backoff_min_count,
        )

        # co_travelers|travel_mode,ctx is position-free like mode: fit once on all trips
        self._co_table = _BackoffTable.fit(
            trips_ctx,
            "co_travelers",
            [["travel_mode", *ctx], ["travel_mode"], []],
            self.table_alpha,
            self.backoff_min_count,
        )

        trips_sorted = trips.sort_values(
            ["hh_idx", "person_slot", "trip_slot"]
        ).reset_index(drop=True)
        grp = trips_sorted.groupby(["hh_idx", "person_slot"], sort=False)
        trips_sorted["prev_d"] = grp["d_activity"].shift(1)
        trips_sorted["prev_dep"] = grp["departure_time_hhmm"].shift(1)
        consec = (
            trips_sorted[trips_sorted["trip_slot"] > 0]
            .dropna(subset=["prev_d", "prev_dep"])
            .copy()
        )
        consec["prev_d"] = consec["prev_d"].astype(np.int64)
        consec["prev_dep"] = consec["prev_dep"].astype(np.int64)
        consec = consec.merge(
            persons[["hh_idx", "slot", *ctx]],
            left_on=["hh_idx", "person_slot"],
            right_on=["hh_idx", "slot"],
            how="left",
        )
        self._d_table = _BackoffTable.fit(
            consec,
            "d_activity",
            [["prev_d", *ctx], ["prev_d"], []],
            self.table_alpha,
            self.backoff_min_count,
        )
        self._dep_table = _BackoffTable.fit(
            consec,
            "departure_time_hhmm",
            [["prev_dep", *ctx], ["prev_dep"], []],
            self.table_alpha,
            self.backoff_min_count,
        )

        self._artifacts = artifacts
        self.split = split

        self.fit_info = {
            "method": "bn",
            "n_train": int(n_train),
            "split": split,
            "hh_edges": [list(e) for e in hh_edges],
            "person_edges": [list(e) for e in person_edges],
            "vehicle_parents": list(self.vehicle_parents),
            "person_context": list(self.person_context),
            "table_alpha": float(self.table_alpha),
            "backoff_min_count": int(self.backoff_min_count),
            "pgmpy_version": pg["version"],
            "o_activity_clamped": True,
            "structural_consistency": "by_construction",
            "notes": (
                "structurally consistent by construction; o_activity clamped to previous "
                "d_activity; co_travelers clamped to realized non-self slots"
            ),
        }

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._household_bn is None or self._artifacts is None:
            raise RuntimeError("not fitted")
        assert self._person_bn is not None
        assert self._vehicle_tables is not None
        assert self._o0_table is not None
        assert self._d0_table is not None
        assert self._mode_table is not None
        assert self._dep0_table is not None
        assert self._d_table is not None
        assert self._dep_table is not None
        assert self._co_table is not None

        artifacts = self._artifacts
        rng = np.random.default_rng(seed)
        hh_cols, veh_keys, person_keys, hh_context_cols = self._field_names()

        # 1. Household.
        hh_samples = self._household_bn.ancestral_sample(rng, n, None)
        hh_int = {
            c: _decode(self._household_bn, c, hh_samples[c]) for c in hh_context_cols
        }
        hh_idx = np.arange(n, dtype=np.int64)
        households_df = pd.DataFrame(
            {"hh_idx": hh_idx, **{c: hh_int[c] for c in hh_cols}}
        )

        n_veh = hh_int["n_vehicles"]
        n_per = hh_int["n_persons"]
        veh_cap = artifacts.caps["vehicles"]
        person_cap = artifacts.caps["persons"]
        trip_cap = artifacts.caps["trips"]

        # 2. Vehicles (long frame; i.i.d. across slots given household).
        active_v = np.arange(veh_cap)[None, :] < n_veh[:, None]
        v_hh, v_slot = np.nonzero(active_v)
        m_v = v_hh.shape[0]
        veh_cond_rows = {p: hh_int[p][v_hh] for p in self.vehicle_parents}
        veh_data: dict[str, np.ndarray] = {"hh_idx": v_hh, "slot": v_slot}
        for field in veh_keys:
            veh_data[field] = self._vehicle_tables[field].sample(
                rng, veh_cond_rows, m_v
            )
        vehicles_df = pd.DataFrame(veh_data)

        # 3. Persons (household columns are evidence, replicated per person row).
        active_p = np.arange(person_cap)[None, :] < n_per[:, None]
        p_hh, p_slot = np.nonzero(active_p)
        m_p = p_hh.shape[0]

        hh_evidence = {
            c: _encode(self._person_bn, c, hh_int[c][p_hh]) for c in hh_context_cols
        }
        person_samples = self._person_bn.ancestral_sample(rng, m_p, hh_evidence)
        persons_int = {
            c: _decode(self._person_bn, c, person_samples[c])
            for c in [*person_keys, "n_trips"]
        }
        n_trips = np.clip(persons_int["n_trips"], 0, trip_cap)
        persons_df = pd.DataFrame(
            {"hh_idx": p_hh, "slot": p_slot, **{c: persons_int[c] for c in person_keys}}
        )

        # 4. Trips: iterate trip index k over active persons (n_trips > k).
        ctx = list(self.person_context)
        ctx_values = {c: persons_int[c] for c in ctx}
        d_last = np.zeros(m_p, dtype=np.int64)
        dep_last = np.zeros(m_p, dtype=np.int64)
        trip_chunks: list[dict[str, np.ndarray]] = []
        max_k = int(n_trips.max()) if m_p else 0

        for k in range(max_k):
            active_k = np.nonzero(n_trips > k)[0]
            if active_k.size == 0:
                continue
            ctx_row = {c: ctx_values[c][active_k] for c in ctx}
            if k == 0:
                o = self._o0_table.sample(rng, ctx_row, active_k.size)
                d = self._d0_table.sample(
                    rng, {**ctx_row, "o_activity": o}, active_k.size
                )
                mode = self._mode_table.sample(
                    rng, {**ctx_row, "d_activity": d}, active_k.size
                )
                dep = self._dep0_table.sample(
                    rng, {**ctx_row, "d_activity": d}, active_k.size
                )
            else:
                prev_d = d_last[active_k]
                prev_dep = dep_last[active_k]
                # o(k+1) clamped to d(k) through VALUES, never raw ids.
                o = _remap_value(
                    artifacts, "trip.d_activity", "trip.o_activity", prev_d
                )
                d = self._d_table.sample(
                    rng, {**ctx_row, "prev_d": prev_d}, active_k.size
                )
                mode = self._mode_table.sample(
                    rng, {**ctx_row, "d_activity": d}, active_k.size
                )
                dep = self._dep_table.sample(
                    rng, {**ctx_row, "prev_dep": prev_dep}, active_k.size
                )
            co = self._co_table.sample(
                rng, {**ctx_row, "travel_mode": mode}, active_k.size
            )
            co = _clamp_comask(
                artifacts,
                "trip.co_travelers",
                co,
                p_slot[active_k],
                n_per[p_hh[active_k]],
            )

            d_last[active_k] = d
            dep_last[active_k] = dep
            trip_chunks.append(
                {
                    "hh_idx": p_hh[active_k],
                    "person_slot": p_slot[active_k],
                    "trip_slot": np.full(active_k.size, k, dtype=np.int64),
                    "o_activity": o,
                    "d_activity": d,
                    "travel_mode": mode,
                    "departure_time_hhmm": dep,
                    "co_travelers": co,
                }
            )

        trip_cols = ["hh_idx", "person_slot", "trip_slot", *_TRIP_FIELDS]
        if trip_chunks:
            trips_df = pd.DataFrame(
                {
                    c: np.concatenate([chunk[c] for chunk in trip_chunks])
                    for c in trip_cols
                }
            )
        else:
            trips_df = pd.DataFrame({c: np.zeros(0, dtype=np.int64) for c in trip_cols})

        frames = Frames(
            households=households_df,
            vehicles=vehicles_df,
            persons=persons_df,
            trips=trips_df,
        )
        return from_frames(frames, artifacts).astype(np.int32)

    # Conditional completion: ancestral evidence-forcing in the model's own
    # topological order. Evidence on descendants never informs ancestors (no
    # posterior inference); that gap is deliberate.

    def _grouped_ancestral_complete(
        self,
        plain: _PlainBN,
        rng: np.random.Generator,
        values: dict[str, np.ndarray],
        observed: dict[str, np.ndarray],
        mode: bool = False,
    ) -> dict[str, np.ndarray]:
        nodes = list(plain.nodes)
        out = {c: values[c].astype(np.int64).copy() for c in nodes}
        usable = {}
        for c in nodes:
            states = set(plain.states[c])
            in_states = np.array([str(int(v)) in states for v in out[c]], dtype=bool)
            # unseen observed states are excluded from evidence but the observed value
            # is still preserved in the output; only genuinely masked cells get samples
            usable[c] = observed[c] & in_states
        pattern = np.stack([usable[c] for c in nodes], axis=1)
        for row_pattern in np.unique(pattern, axis=0):
            rows = np.nonzero((pattern == row_pattern[None, :]).all(axis=1))[0]
            evidence = {
                c: _encode(plain, c, out[c][rows])
                for c, flag in zip(nodes, row_pattern, strict=True)
                if flag
            }
            samples = plain.ancestral_sample(rng, rows.size, evidence, mode=mode)
            for c, flag in zip(nodes, row_pattern, strict=True):
                if flag:
                    continue
                masked_rows = ~observed[c][rows]
                out[c][rows[masked_rows]] = _decode(plain, c, samples[c])[masked_rows]
        return out

    @staticmethod
    def _fill_masked(
        table: _BackoffTable,
        rng: np.random.Generator,
        cond: dict[str, np.ndarray],
        current: np.ndarray,
        masked: np.ndarray,
        mode: bool = False,
    ) -> np.ndarray:
        idx = np.nonzero(masked)[0]
        if idx.size:
            sub = {c: np.asarray(v)[idx] for c, v in cond.items()}
            current = current.copy()
            current[idx] = table.sample(rng, sub, idx.size, mode=mode)
        return current

    def complete(
        self,
        tokens: np.ndarray,
        observed_mask: np.ndarray,
        seed: int,
        decode_mode: bool = False,
    ) -> np.ndarray:
        if self._household_bn is None or self._artifacts is None:
            raise RuntimeError("not fitted")
        assert self._person_bn is not None
        assert self._vehicle_tables is not None
        artifacts = self._artifacts
        rng = np.random.default_rng(seed)
        n = tokens.shape[0]
        hh_cols, veh_keys, person_keys, hh_context_cols = self._field_names()
        count_base = artifacts.count_base
        trip_cap = artifacts.caps["trips"]

        if not observed_mask[:, artifacts.count_v_pos].all():
            raise ValueError("n_vehicles must be observed for BN completion")
        if not observed_mask[:, artifacts.count_p_pos].all():
            raise ValueError("n_persons must be observed for BN completion")
        n_veh = tokens[:, artifacts.count_v_pos].astype(np.int64) - count_base
        n_per = tokens[:, artifacts.count_p_pos].astype(np.int64) - count_base

        hh_values = {c: tokens[:, artifacts.hh_pos[i]] for i, c in enumerate(hh_cols)}
        hh_obs = {
            c: observed_mask[:, artifacts.hh_pos[i]] for i, c in enumerate(hh_cols)
        }
        hh_values["n_vehicles"] = n_veh
        hh_values["n_persons"] = n_per
        hh_obs["n_vehicles"] = np.ones(n, dtype=bool)
        hh_obs["n_persons"] = np.ones(n, dtype=bool)
        hh_int = self._grouped_ancestral_complete(
            self._household_bn, rng, hh_values, hh_obs, mode=decode_mode
        )

        # vehicles: i.i.d. across slots given household context
        active_v = np.arange(artifacts.caps["vehicles"])[None, :] < n_veh[:, None]
        v_hh, v_slot = np.nonzero(active_v)
        veh_cond = {p: hh_int[p][v_hh] for p in self.vehicle_parents}
        veh_data: dict[str, np.ndarray] = {"hh_idx": v_hh, "slot": v_slot}
        for j, field in enumerate(veh_keys):
            pos = artifacts.veh_pos[v_slot, j]
            current = tokens[v_hh, pos].astype(np.int64)
            masked = ~observed_mask[v_hh, pos]
            veh_data[field] = self._fill_masked(
                self._vehicle_tables[field],
                rng,
                veh_cond,
                current,
                masked,
                mode=decode_mode,
            )
        vehicles_df = pd.DataFrame(veh_data)

        # persons: household context is evidence; observed person fields and observed
        # per-person trip counts join it; masked ones are sampled forward
        active_p = np.arange(artifacts.caps["persons"])[None, :] < n_per[:, None]
        p_hh, p_slot = np.nonzero(active_p)
        m_p = p_hh.shape[0]
        person_values: dict[str, np.ndarray] = {}
        person_obs: dict[str, np.ndarray] = {}
        for j, c in enumerate(person_keys):
            pos = artifacts.person_pos[p_slot, j]
            person_values[c] = tokens[p_hh, pos].astype(np.int64)
            person_obs[c] = observed_mask[p_hh, pos]
        ct_pos = artifacts.count_t_pos[p_slot]
        ct_observed = observed_mask[p_hh, ct_pos]
        person_values["n_trips"] = np.where(
            ct_observed, tokens[p_hh, ct_pos].astype(np.int64) - count_base, 0
        )
        person_obs["n_trips"] = ct_observed
        for c in hh_context_cols:
            person_values[c] = hh_int[c][p_hh]
            person_obs[c] = np.ones(m_p, dtype=bool)
        persons_int = self._grouped_ancestral_complete(
            self._person_bn, rng, person_values, person_obs, mode=decode_mode
        )
        n_trips = np.clip(persons_int["n_trips"], 0, trip_cap)

        # a masked trip count means that person's whole trip block must be masked too,
        # otherwise frozen trips could contradict the freshly sampled count
        for j in range(len(_TRIP_FIELDS)):
            pos = artifacts.trip_pos[p_slot, :, j]
            frozen = observed_mask[p_hh[:, None], pos] & ~ct_observed[:, None]
            if frozen.any():
                raise ValueError(
                    "structurally inconsistent mask: observed trip fields under a masked trip count"
                )

        persons_df = pd.DataFrame(
            {
                "hh_idx": p_hh,
                "slot": p_slot,
                **{c: persons_int[c] for c in person_keys},
            }
        )

        ctx = list(self.person_context)
        ctx_values = {c: persons_int[c] for c in ctx}
        d_last = np.zeros(m_p, dtype=np.int64)
        dep_last = np.zeros(m_p, dtype=np.int64)
        trip_chunks: list[dict[str, np.ndarray]] = []
        max_k = int(n_trips.max()) if m_p else 0

        def truth(rows: np.ndarray, k: int, j: int) -> tuple[np.ndarray, np.ndarray]:
            pos = artifacts.trip_pos[p_slot[rows], k, j]
            vals = tokens[p_hh[rows], pos].astype(np.int64)
            masked = ~observed_mask[p_hh[rows], pos] | ~ct_observed[rows]
            return vals, masked

        field_j = {f: artifacts.trip_keys.index(f"trip.{f}") for f in _TRIP_FIELDS}
        for k in range(max_k):
            rows = np.nonzero(n_trips > k)[0]
            if rows.size == 0:
                continue
            ctx_row = {c: ctx_values[c][rows] for c in ctx}
            o_truth, o_masked = truth(rows, k, field_j["o_activity"])
            d_truth, d_masked = truth(rows, k, field_j["d_activity"])
            mode_truth, mode_masked = truth(rows, k, field_j["travel_mode"])
            dep_truth, dep_masked = truth(rows, k, field_j["departure_time_hhmm"])
            co_truth, co_masked = truth(rows, k, field_j["co_travelers"])
            if k == 0:
                assert self._o0_table is not None and self._d0_table is not None
                assert self._dep0_table is not None
                o = self._fill_masked(
                    self._o0_table, rng, ctx_row, o_truth, o_masked, mode=decode_mode
                )
                d = self._fill_masked(
                    self._d0_table,
                    rng,
                    {**ctx_row, "o_activity": o},
                    d_truth,
                    d_masked,
                    mode=decode_mode,
                )
                dep = self._fill_masked(
                    self._dep0_table,
                    rng,
                    {**ctx_row, "d_activity": d},
                    dep_truth,
                    dep_masked,
                    mode=decode_mode,
                )
            else:
                assert self._d_table is not None and self._dep_table is not None
                prev_d = d_last[rows]
                prev_dep = dep_last[rows]
                clamped = _remap_value(
                    artifacts, "trip.d_activity", "trip.o_activity", prev_d
                )
                o = np.where(o_masked, clamped, o_truth)
                d = self._fill_masked(
                    self._d_table,
                    rng,
                    {**ctx_row, "prev_d": prev_d},
                    d_truth,
                    d_masked,
                    mode=decode_mode,
                )
                dep = self._fill_masked(
                    self._dep_table,
                    rng,
                    {**ctx_row, "prev_dep": prev_dep},
                    dep_truth,
                    dep_masked,
                    mode=decode_mode,
                )
            assert self._mode_table is not None and self._co_table is not None
            mode = self._fill_masked(
                self._mode_table,
                rng,
                {**ctx_row, "d_activity": d},
                mode_truth,
                mode_masked,
                mode=decode_mode,
            )
            co = self._fill_masked(
                self._co_table,
                rng,
                {**ctx_row, "travel_mode": mode},
                co_truth,
                co_masked,
                mode=decode_mode,
            )
            if co_masked.any():
                clamped_co = _clamp_comask(
                    artifacts, "trip.co_travelers", co, p_slot[rows], n_per[p_hh[rows]]
                )
                co = np.where(co_masked, clamped_co, co)

            d_last[rows] = d
            dep_last[rows] = dep
            trip_chunks.append(
                {
                    "hh_idx": p_hh[rows],
                    "person_slot": p_slot[rows],
                    "trip_slot": np.full(rows.size, k, dtype=np.int64),
                    "o_activity": o,
                    "d_activity": d,
                    "travel_mode": mode,
                    "departure_time_hhmm": dep,
                    "co_travelers": co,
                }
            )

        trip_cols = ["hh_idx", "person_slot", "trip_slot", *_TRIP_FIELDS]
        if trip_chunks:
            trips_df = pd.DataFrame(
                {
                    c: np.concatenate([chunk[c] for chunk in trip_chunks])
                    for c in trip_cols
                }
            )
        else:
            trips_df = pd.DataFrame({c: np.zeros(0, dtype=np.int64) for c in trip_cols})

        households_df = pd.DataFrame(
            {"hh_idx": np.arange(n, dtype=np.int64), **{c: hh_int[c] for c in hh_cols}}
        )
        frames = Frames(
            households=households_df,
            vehicles=vehicles_df,
            persons=persons_df,
            trips=trips_df,
        )
        return from_frames(frames, self._artifacts).astype(np.int32)

    def _bn_node_nll(
        self, plain: _PlainBN, node: str, value: int, parent_values: dict[str, int]
    ) -> float | None:
        state = str(int(value))
        if state not in plain.states[node]:
            return None
        state_idx = plain.states[node].index(state)
        parent_idx = []
        for p in plain.parents[node]:
            p_state = str(int(parent_values[p]))
            if p_state not in plain.states[p]:
                return None
            parent_idx.append(plain.states[p].index(p_state))
        if parent_idx:
            col = int(
                np.ravel_multi_index(tuple(parent_idx), tuple(plain.parent_cards(node)))
            )
        else:
            col = 0
        return -float(np.log(max(plain.cpds[node][state_idx, col], 1e-300)))

    @staticmethod
    def _table_nll(
        table: _BackoffTable, value: int, cond: dict[str, int]
    ) -> float | None:
        matches = np.nonzero(table.domain == int(value))[0]
        if matches.size == 0:
            return None
        probs, _ = table.resolve(cond)
        return -float(np.log(max(probs[int(matches[0])], 1e-300)))

    def conditional_nll(
        self, tokens: np.ndarray, observed_mask: np.ndarray
    ) -> dict[str, Any]:
        # chain-rule NLL of the ground truth under the hierarchical factorization,
        # teacher-forcing every condition on truth (like the AR convention); cells whose
        # conditional is undefined (unseen states, out-of-domain values, deterministic
        # o(k+1):=d(k) clamps) are skipped and counted
        if self._household_bn is None or self._artifacts is None:
            raise RuntimeError("not fitted")
        assert self._person_bn is not None
        assert self._vehicle_tables is not None
        artifacts = self._artifacts
        hh_cols, veh_keys, person_keys, hh_context_cols = self._field_names()
        count_base = artifacts.count_base
        missing_id = artifacts.missing_id
        n = tokens.shape[0]
        total = 0.0
        n_scored = 0
        n_skipped = 0
        n_missing_truth = 0
        n_deterministic = 0

        n_veh = tokens[:, artifacts.count_v_pos].astype(np.int64) - count_base
        n_per = tokens[:, artifacts.count_p_pos].astype(np.int64) - count_base

        def score(value: float | None) -> None:
            nonlocal total, n_scored, n_skipped
            if value is None:
                n_skipped += 1
            else:
                total += value
                n_scored += 1

        for r in range(n):
            hh_vals = {
                c: int(tokens[r, artifacts.hh_pos[i]]) for i, c in enumerate(hh_cols)
            }
            hh_vals["n_vehicles"] = int(n_veh[r])
            hh_vals["n_persons"] = int(n_per[r])
            for i, c in enumerate(hh_cols):
                pos = artifacts.hh_pos[i]
                if observed_mask[r, pos]:
                    continue
                if tokens[r, pos] == missing_id:
                    n_missing_truth += 1
                    continue
                score(self._bn_node_nll(self._household_bn, c, hh_vals[c], hh_vals))

            for slot in range(int(n_veh[r])):
                for j, field in enumerate(veh_keys):
                    pos = artifacts.veh_pos[slot, j]
                    if observed_mask[r, pos]:
                        continue
                    if tokens[r, pos] == missing_id:
                        n_missing_truth += 1
                        continue
                    cond = {p: hh_vals[p] for p in self.vehicle_parents}
                    score(
                        self._table_nll(
                            self._vehicle_tables[field], tokens[r, pos], cond
                        )
                    )

            for slot in range(int(n_per[r])):
                person_vals = {
                    c: int(tokens[r, artifacts.person_pos[slot, j]])
                    for j, c in enumerate(person_keys)
                }
                ct_pos = artifacts.count_t_pos[slot]
                k_trips = int(tokens[r, ct_pos]) - count_base
                person_vals["n_trips"] = k_trips
                person_vals.update(hh_vals)
                for j, c in enumerate(person_keys):
                    pos = artifacts.person_pos[slot, j]
                    if observed_mask[r, pos]:
                        continue
                    if tokens[r, pos] == missing_id:
                        n_missing_truth += 1
                        continue
                    score(
                        self._bn_node_nll(
                            self._person_bn, c, person_vals[c], person_vals
                        )
                    )
                if not observed_mask[r, ct_pos]:
                    score(
                        self._bn_node_nll(
                            self._person_bn, "n_trips", k_trips, person_vals
                        )
                    )

                ctx_vals = {c: person_vals[c] for c in self.person_context}
                field_j = {
                    f: artifacts.trip_keys.index(f"trip.{f}") for f in _TRIP_FIELDS
                }
                for k in range(max(k_trips, 0)):
                    cell = {
                        f: int(tokens[r, artifacts.trip_pos[slot, k, field_j[f]]])
                        for f in _TRIP_FIELDS
                    }
                    prev = (
                        {
                            f: int(
                                tokens[r, artifacts.trip_pos[slot, k - 1, field_j[f]]]
                            )
                            for f in ("d_activity", "departure_time_hhmm")
                        }
                        if k > 0
                        else {}
                    )
                    for f in _TRIP_FIELDS:
                        pos = artifacts.trip_pos[slot, k, field_j[f]]
                        if observed_mask[r, pos]:
                            continue
                        if cell[f] == missing_id:
                            n_missing_truth += 1
                            continue
                        if f == "o_activity":
                            if k > 0:
                                n_deterministic += (
                                    1  # o(k+1):=d(k) clamp, not probabilistic
                                )
                                continue
                            assert self._o0_table is not None
                            score(self._table_nll(self._o0_table, cell[f], ctx_vals))
                        elif f == "d_activity":
                            if k == 0:
                                assert self._d0_table is not None
                                cond = {**ctx_vals, "o_activity": cell["o_activity"]}
                                score(self._table_nll(self._d0_table, cell[f], cond))
                            else:
                                assert self._d_table is not None
                                cond = {**ctx_vals, "prev_d": prev["d_activity"]}
                                score(self._table_nll(self._d_table, cell[f], cond))
                        elif f == "travel_mode":
                            assert self._mode_table is not None
                            cond = {**ctx_vals, "d_activity": cell["d_activity"]}
                            score(self._table_nll(self._mode_table, cell[f], cond))
                        elif f == "departure_time_hhmm":
                            if k == 0:
                                assert self._dep0_table is not None
                                cond = {**ctx_vals, "d_activity": cell["d_activity"]}
                                score(self._table_nll(self._dep0_table, cell[f], cond))
                            else:
                                assert self._dep_table is not None
                                cond = {
                                    **ctx_vals,
                                    "prev_dep": prev["departure_time_hhmm"],
                                }
                                score(self._table_nll(self._dep_table, cell[f], cond))
                        else:
                            assert self._co_table is not None
                            cond = {**ctx_vals, "travel_mode": cell["travel_mode"]}
                            score(self._table_nll(self._co_table, cell[f], cond))

        return {
            "nll": total / n_scored if n_scored else None,
            "n_scored": n_scored,
            "n_skipped": n_skipped,
            "n_deterministic": n_deterministic,
            "n_missing_truth": n_missing_truth,
            "note": (
                "chain-rule CPD NLL, conditions teacher-forced on truth; deterministic "
                "o(k+1):=d(k) cells and undefined conditionals skipped"
            ),
        }

    def _bn_node_argmax(
        self, plain: _PlainBN, node: str, parent_values: dict[str, int]
    ) -> int | None:
        parent_idx = []
        for par in plain.parents[node]:
            p_state = str(int(parent_values[par]))
            if p_state not in plain.states[par]:
                return None
            parent_idx.append(plain.states[par].index(p_state))
        if parent_idx:
            col = int(
                np.ravel_multi_index(tuple(parent_idx), tuple(plain.parent_cards(node)))
            )
        else:
            col = 0
        return int(plain.states[node][int(np.argmax(plain.cpds[node][:, col]))])

    @staticmethod
    def _table_argmax(table: _BackoffTable, cond: dict[str, int]) -> int:
        probs, _ = table.resolve(cond)
        return int(table.domain[int(np.argmax(probs))])

    def complete_marginal_argmax(
        self, tokens: np.ndarray, observed_mask: np.ndarray
    ) -> np.ndarray:
        # per-position marginal argmax wherever the forward factorization defines the
        # marginal from OBSERVED conditioning values alone; -1 (undefined) elsewhere —
        # the caller records undefined cells instead of scoring them
        if self._household_bn is None or self._artifacts is None:
            raise RuntimeError("not fitted")
        assert self._person_bn is not None
        assert self._vehicle_tables is not None
        artifacts = self._artifacts
        hh_cols, veh_keys, person_keys, _ = self._field_names()
        count_base = artifacts.count_base
        n = tokens.shape[0]
        out = tokens.astype(np.int64).copy()

        if not observed_mask[:, artifacts.count_v_pos].all():
            raise ValueError("n_vehicles must be observed for BN completion")
        if not observed_mask[:, artifacts.count_p_pos].all():
            raise ValueError("n_persons must be observed for BN completion")
        n_veh = tokens[:, artifacts.count_v_pos].astype(np.int64) - count_base
        n_per = tokens[:, artifacts.count_p_pos].astype(np.int64) - count_base
        field_j = {f: artifacts.trip_keys.index(f"trip.{f}") for f in _TRIP_FIELDS}

        for r in range(n):
            hh_pos = {c: int(artifacts.hh_pos[i]) for i, c in enumerate(hh_cols)}
            hh_vals: dict[str, int] = {
                "n_vehicles": int(n_veh[r]),
                "n_persons": int(n_per[r]),
            }
            hh_seen: dict[str, bool] = {"n_vehicles": True, "n_persons": True}
            for c in hh_cols:
                hh_vals[c] = int(tokens[r, hh_pos[c]])
                hh_seen[c] = bool(observed_mask[r, hh_pos[c]])

            def defined(names: list[str], seen: dict[str, bool]) -> bool:
                return all(seen.get(c, False) for c in names)

            for c in hh_cols:
                if observed_mask[r, hh_pos[c]]:
                    continue
                if defined(self._household_bn.parents[c], hh_seen):
                    value = self._bn_node_argmax(self._household_bn, c, hh_vals)
                    out[r, hh_pos[c]] = -1 if value is None else value
                else:
                    out[r, hh_pos[c]] = -1

            for slot in range(int(n_veh[r])):
                cond_ok = defined(self.vehicle_parents, hh_seen)
                cond = {p: hh_vals[p] for p in self.vehicle_parents}
                for j, field in enumerate(veh_keys):
                    pos = int(artifacts.veh_pos[slot, j])
                    if observed_mask[r, pos]:
                        continue
                    out[r, pos] = (
                        self._table_argmax(self._vehicle_tables[field], cond)
                        if cond_ok
                        else -1
                    )

            for slot in range(int(n_per[r])):
                p_pos = {
                    c: int(artifacts.person_pos[slot, j])
                    for j, c in enumerate(person_keys)
                }
                ct_pos = int(artifacts.count_t_pos[slot])
                person_vals = dict(hh_vals)
                person_seen = dict(hh_seen)
                for c in person_keys:
                    person_vals[c] = int(tokens[r, p_pos[c]])
                    person_seen[c] = bool(observed_mask[r, p_pos[c]])
                k_trips = int(tokens[r, ct_pos]) - count_base
                person_vals["n_trips"] = k_trips
                person_seen["n_trips"] = bool(observed_mask[r, ct_pos])

                for c in person_keys:
                    if observed_mask[r, p_pos[c]]:
                        continue
                    if defined(self._person_bn.parents[c], person_seen):
                        value = self._bn_node_argmax(self._person_bn, c, person_vals)
                        out[r, p_pos[c]] = -1 if value is None else value
                    else:
                        out[r, p_pos[c]] = -1
                if not observed_mask[r, ct_pos]:
                    if defined(self._person_bn.parents["n_trips"], person_seen):
                        value = self._bn_node_argmax(
                            self._person_bn, "n_trips", person_vals
                        )
                        out[r, ct_pos] = -1 if value is None else count_base + value
                    else:
                        out[r, ct_pos] = -1

                ctx_ok = defined(self.person_context, person_seen)
                ctx = {c: person_vals[c] for c in self.person_context}
                for k in range(max(k_trips, 0)):
                    cell_pos = {
                        f: int(artifacts.trip_pos[slot, k, field_j[f]])
                        for f in _TRIP_FIELDS
                    }
                    cell_seen = {
                        f: bool(observed_mask[r, cell_pos[f]]) for f in _TRIP_FIELDS
                    }
                    cell_val = {f: int(tokens[r, cell_pos[f]]) for f in _TRIP_FIELDS}
                    prev_seen = (
                        {
                            f: bool(
                                observed_mask[
                                    r, int(artifacts.trip_pos[slot, k - 1, field_j[f]])
                                ]
                            )
                            for f in ("d_activity", "departure_time_hhmm")
                        }
                        if k > 0
                        else {}
                    )
                    prev_val = (
                        {
                            f: int(
                                tokens[
                                    r, int(artifacts.trip_pos[slot, k - 1, field_j[f]])
                                ]
                            )
                            for f in ("d_activity", "departure_time_hhmm")
                        }
                        if k > 0
                        else {}
                    )
                    for f in _TRIP_FIELDS:
                        if cell_seen[f]:
                            continue
                        pos = cell_pos[f]
                        if f == "o_activity":
                            if k == 0:
                                assert self._o0_table is not None
                                out[r, pos] = (
                                    self._table_argmax(self._o0_table, ctx)
                                    if ctx_ok
                                    else -1
                                )
                            elif prev_seen["d_activity"]:
                                clamp = _remap_value(
                                    artifacts,
                                    "trip.d_activity",
                                    "trip.o_activity",
                                    np.array([prev_val["d_activity"]]),
                                )
                                out[r, pos] = int(clamp[0])
                            else:
                                out[r, pos] = -1
                        elif f == "d_activity":
                            if k == 0:
                                if ctx_ok and cell_seen["o_activity"]:
                                    assert self._d0_table is not None
                                    out[r, pos] = self._table_argmax(
                                        self._d0_table,
                                        {**ctx, "o_activity": cell_val["o_activity"]},
                                    )
                                else:
                                    out[r, pos] = -1
                            elif ctx_ok and prev_seen["d_activity"]:
                                assert self._d_table is not None
                                out[r, pos] = self._table_argmax(
                                    self._d_table,
                                    {**ctx, "prev_d": prev_val["d_activity"]},
                                )
                            else:
                                out[r, pos] = -1
                        elif f == "travel_mode":
                            if ctx_ok and cell_seen["d_activity"]:
                                assert self._mode_table is not None
                                out[r, pos] = self._table_argmax(
                                    self._mode_table,
                                    {**ctx, "d_activity": cell_val["d_activity"]},
                                )
                            else:
                                out[r, pos] = -1
                        elif f == "departure_time_hhmm":
                            if k == 0:
                                if ctx_ok and cell_seen["d_activity"]:
                                    assert self._dep0_table is not None
                                    out[r, pos] = self._table_argmax(
                                        self._dep0_table,
                                        {**ctx, "d_activity": cell_val["d_activity"]},
                                    )
                                else:
                                    out[r, pos] = -1
                            elif ctx_ok and prev_seen["departure_time_hhmm"]:
                                assert self._dep_table is not None
                                out[r, pos] = self._table_argmax(
                                    self._dep_table,
                                    {
                                        **ctx,
                                        "prev_dep": prev_val["departure_time_hhmm"],
                                    },
                                )
                            else:
                                out[r, pos] = -1
                        else:
                            if ctx_ok and cell_seen["travel_mode"]:
                                assert self._co_table is not None
                                out[r, pos] = self._table_argmax(
                                    self._co_table,
                                    {**ctx, "travel_mode": cell_val["travel_mode"]},
                                )
                            else:
                                out[r, pos] = -1

        return out.astype(np.int32)

    def save(self, path: Path) -> None:
        if self._household_bn is None or self._artifacts is None:
            raise RuntimeError("not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "household_bn": self._household_bn,
            "person_bn": self._person_bn,
            "vehicle_tables": self._vehicle_tables,
            "o0_table": self._o0_table,
            "d0_table": self._d0_table,
            "mode_table": self._mode_table,
            "dep0_table": self._dep0_table,
            "d_table": self._d_table,
            "dep_table": self._dep_table,
            "co_table": self._co_table,
            # Whole Artifacts pickled (plain numpy arrays/dicts, no pgmpy objects):
            # fit() only ever sees an in-memory Artifacts and the protocol has no
            # slot to record its source directory, so this is the only way load()
            # can reconstruct what from_frames needs at sample time.
            "artifacts": self._artifacts,
        }
        with (path / "model.pkl").open("wb") as f:
            pickle.dump(payload, f)
        (path / "config.json").write_text(json.dumps(self._config()))
        (path / "fit_info.json").write_text(json.dumps(self.fit_info))

    def load(self, path: Path) -> None:
        path = Path(path)
        with (path / "model.pkl").open("rb") as f:
            payload = pickle.load(f)
        self._household_bn = payload["household_bn"]
        self._person_bn = payload["person_bn"]
        self._vehicle_tables = payload["vehicle_tables"]
        self._o0_table = payload["o0_table"]
        self._d0_table = payload["d0_table"]
        self._mode_table = payload["mode_table"]
        self._dep0_table = payload["dep0_table"]
        self._d_table = payload["d_table"]
        self._dep_table = payload["dep_table"]
        self._co_table = payload["co_table"]
        self._artifacts = payload["artifacts"]

        config = json.loads((path / "config.json").read_text())
        self.max_indegree = int(config.get("max_indegree", self.max_indegree))
        self.equivalent_sample_size = float(
            config.get("equivalent_sample_size", self.equivalent_sample_size)
        )
        self.vehicle_parents = list(config.get("vehicle_parents", self.vehicle_parents))
        self.person_context = list(config.get("person_context", self.person_context))
        self.table_alpha = float(config.get("table_alpha", self.table_alpha))
        self.backoff_min_count = int(
            config.get("backoff_min_count", self.backoff_min_count)
        )
        self.split = config.get("split", self.split)
        self.fit_info = json.loads((path / "fit_info.json").read_text())
