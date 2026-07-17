from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from diarybridge.baselines.data_io import Artifacts
from diarybridge.eval.canonicalize import (
    Counts,
    canonicalize,
    position_count_cap,
    read_counts,
    structure_mask,
)


def _field_positions(artifacts: Artifacts, field_key: str) -> np.ndarray:
    if field_key in artifacts.hh_keys:
        i = artifacts.hh_keys.index(field_key)
        return np.array([artifacts.hh_pos[i]], dtype=np.int64)
    if field_key in artifacts.veh_keys:
        j = artifacts.veh_keys.index(field_key)
        return artifacts.veh_pos[:, j]
    if field_key in artifacts.person_keys:
        j = artifacts.person_keys.index(field_key)
        return artifacts.person_pos[:, j]
    if field_key in artifacts.trip_keys:
        j = artifacts.trip_keys.index(field_key)
        return artifacts.trip_pos[:, :, j].reshape(-1)
    raise ValueError(f"unknown field_key: {field_key!r}")


def _realized_field_tokens(
    tokens: np.ndarray, artifacts: Artifacts, field_key: str
) -> np.ndarray:
    if field_key in artifacts.hh_keys:
        i = artifacts.hh_keys.index(field_key)
        return tokens[:, artifacts.hh_pos[i]]

    counts = read_counts(tokens, artifacts)
    r = structure_mask(counts, artifacts)
    positions = _field_positions(artifacts, field_key)
    vals = tokens[:, positions]
    mask = r[:, positions]
    return vals[mask]


def _support(artifacts: Artifacts, field_key: str) -> np.ndarray:
    ids = artifacts.field_ids[field_key]
    positions = _field_positions(artifacts, field_key)
    support = list(ids) + [artifacts.missing_id]
    if artifacts.legality[positions, artifacts.na_id].any():
        support.append(artifacts.na_id)
    return np.array(support, dtype=np.int64)


def _match_index(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(support)
    sorted_support = support[order]
    pos = np.searchsorted(sorted_support, values)
    pos_clipped = np.clip(pos, 0, support.shape[0] - 1)
    matched = sorted_support[pos_clipped] == values
    idx = np.full(values.shape[0], -1, dtype=np.int64)
    idx[matched] = order[pos_clipped[matched]]
    return idx


def _dist(tokens_1d: np.ndarray, support: np.ndarray) -> np.ndarray:
    if tokens_1d.shape[0] == 0:
        return np.zeros(support.shape[0], dtype=np.float64)
    idx = _match_index(tokens_1d, support)
    valid = idx >= 0
    counts = np.bincount(idx[valid], minlength=support.shape[0]).astype(np.float64)
    return counts / tokens_1d.shape[0]


def _joint_dist(
    value_arrays: list[np.ndarray], supports: list[np.ndarray]
) -> np.ndarray:
    sizes = [s.shape[0] for s in supports]
    total = int(np.prod(sizes)) if sizes else 1
    n = value_arrays[0].shape[0] if value_arrays else 0
    if n == 0:
        return np.zeros(total, dtype=np.float64)

    idxs = [_match_index(v, s) for v, s in zip(value_arrays, supports, strict=True)]
    valid = np.ones(n, dtype=bool)
    for idx in idxs:
        valid &= idx >= 0
    flat = np.zeros(n, dtype=np.int64)
    for idx, size in zip(idxs, sizes, strict=True):
        flat = flat * size + np.where(idx < 0, 0, idx)
    counts = np.bincount(flat[valid], minlength=total).astype(np.float64)
    return counts / n


def _value_lut(artifacts: Artifacts, field_key: str) -> np.ndarray:
    lut = np.full(artifacts.vocab_size + 1, -1, dtype=np.int64)
    spec = artifacts.vocab["fields"][field_key]
    ids = np.array(spec["ids"], dtype=np.int64)
    values = np.array(spec["values"], dtype=np.int64)
    lut[ids] = values
    return lut


def _dep_rank_lut(artifacts: Artifacts) -> np.ndarray | None:
    key = "trip.departure_time_hhmm"
    if key not in artifacts.field_ids:
        return None
    ids = artifacts.field_ids[key]
    lut = np.full(artifacts.vocab_size + 1, -1, dtype=np.int64)
    lut[ids] = np.arange(ids.shape[0], dtype=np.int64)
    return lut


def _mode_class_sets(pairs: tuple[tuple[int, int], ...]) -> dict[int, np.ndarray]:
    groups: dict[int, set[int]] = {}
    for a, b in pairs:
        groups.setdefault(a, {a}).add(b)
        groups.setdefault(b, {b}).add(a)
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in groups.items()}


def _as_mode_compat(value: bool | str | ModeCompat) -> ModeCompat:
    if isinstance(value, ModeCompat):
        return value
    if isinstance(value, bool):
        # deprecated boolean form: mode_equal true/false
        return ModeCompat("exact" if value else "agnostic")
    return ModeCompat(str(value))


def _bitmask_trip_key(artifacts: Artifacts) -> str | None:
    for f in artifacts.field_spec["fields"]:
        if f["block"] == "trip" and f["kind"] == "bitmask":
            return f"{f['block']}.{f['name']}"
    return None


def _trip_field_grid(tokens: np.ndarray, artifacts: Artifacts, key: str) -> np.ndarray:
    j = artifacts.trip_keys.index(key)
    return tokens[:, artifacts.trip_pos[:, :, j]]


def _consecutive_pair_index(
    counts: Counts, artifacts: Artifacts
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trip_cap = artifacts.caps["trips"]
    t_idx = np.arange(max(trip_cap - 1, 0))[None, None, :]
    valid = (t_idx + 1) < counts.n_trip[:, :, None]
    return np.nonzero(valid)


def _consecutive_field_values(
    tokens: np.ndarray, artifacts: Artifacts, field_key: str, counts: Counts
) -> tuple[np.ndarray, np.ndarray]:
    rows, persons, trips = _consecutive_pair_index(counts, artifacts)
    j = artifacts.trip_keys.index(field_key)
    pos_a = artifacts.trip_pos[persons, trips, j]
    pos_b = artifacts.trip_pos[persons, trips + 1, j]
    return tokens[rows, pos_a], tokens[rows, pos_b]


def _consecutive_cross_field_values(
    tokens: np.ndarray, artifacts: Artifacts, field_a: str, field_b: str, counts: Counts
) -> tuple[np.ndarray, np.ndarray]:
    rows, persons, trips = _consecutive_pair_index(counts, artifacts)
    ja = artifacts.trip_keys.index(field_a)
    jb = artifacts.trip_keys.index(field_b)
    pos_a = artifacts.trip_pos[persons, trips, ja]
    pos_b = artifacts.trip_pos[persons, trips + 1, jb]
    return tokens[rows, pos_a], tokens[rows, pos_b]


def _count_violations(
    tokens: np.ndarray, artifacts: Artifacts
) -> tuple[Counts, np.ndarray]:
    count_base = artifacts.count_base
    n, length = tokens.shape

    def _parse(pos: int, cap: int) -> tuple[np.ndarray, np.ndarray]:
        t = tokens[:, pos].astype(np.int64)
        is_count = (t >= count_base) & (t <= count_base + 12)
        raw = np.where(is_count, t - count_base, 0)
        bad = (~is_count) | (is_count & (raw > cap))
        value = np.clip(raw, 0, cap)
        return value, bad

    cap_v = position_count_cap(artifacts, artifacts.count_v_pos)
    cap_p = position_count_cap(artifacts, artifacts.count_p_pos)
    n_veh, veh_bad = _parse(artifacts.count_v_pos, cap_v)
    n_per, per_bad = _parse(artifacts.count_p_pos, cap_p)

    person_cap = artifacts.caps["persons"]
    n_trip_raw = np.zeros((n, person_cap), dtype=np.int64)
    trip_bad = np.zeros((n, person_cap), dtype=bool)
    for p in range(person_cap):
        pos = int(artifacts.count_t_pos[p])
        cap_t = position_count_cap(artifacts, pos)
        value, bad = _parse(pos, cap_t)
        n_trip_raw[:, p] = value
        trip_bad[:, p] = bad

    person_idx = np.arange(person_cap)[None, :]
    orphan = (n_trip_raw > 0) & (person_idx >= n_per[:, None])
    n_trip = np.where(person_idx < n_per[:, None], n_trip_raw, 0)

    cell_bad = np.zeros((n, length), dtype=bool)
    cell_bad[:, artifacts.count_v_pos] = veh_bad
    cell_bad[:, artifacts.count_p_pos] = per_bad
    for p in range(person_cap):
        pos = int(artifacts.count_t_pos[p])
        cell_bad[:, pos] = trip_bad[:, p] | orphan[:, p]

    return Counts(n_veh=n_veh, n_per=n_per, n_trip=n_trip), cell_bad


def _level_of(var: str) -> str:
    if var in ("n_vehicles", "n_persons"):
        return "household"
    if var == "n_trips":
        return "person"
    if var.startswith("household."):
        return "household"
    if var.startswith("person."):
        return "person"
    if var.startswith("trip."):
        return "trip"
    raise ValueError(f"unsupported srmse_cells variable: {var!r}")


def _var_support(artifacts: Artifacts, var: str) -> np.ndarray:
    if var == "n_vehicles":
        return np.arange(artifacts.caps["vehicles"] + 1, dtype=np.int64)
    if var == "n_persons":
        return np.arange(artifacts.caps["persons"] + 1, dtype=np.int64)
    if var == "n_trips":
        return np.arange(artifacts.caps["trips"] + 1, dtype=np.int64)
    return _support(artifacts, var)


def _var_values(
    tokens: np.ndarray,
    artifacts: Artifacts,
    var: str,
    counts: Counts,
    person_mask: np.ndarray,
    trip_mask: np.ndarray,
) -> np.ndarray:
    if var == "n_vehicles":
        return counts.n_veh
    if var == "n_persons":
        return counts.n_per
    if var == "n_trips":
        return counts.n_trip[person_mask]
    if var.startswith("household."):
        i = artifacts.hh_keys.index(var)
        return tokens[:, artifacts.hh_pos[i]]
    if var.startswith("person."):
        j = artifacts.person_keys.index(var)
        pos = artifacts.person_pos[:, j]
        vals = tokens[:, pos]
        return vals[person_mask]
    if var.startswith("trip."):
        j = artifacts.trip_keys.index(var)
        vals = tokens[:, artifacts.trip_pos[:, :, j]]
        return vals[trip_mask]
    raise ValueError(f"unsupported srmse_cells variable: {var!r}")


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    if p_sum == 0.0 and q_sum == 0.0:
        return 0.0
    if p_sum == 0.0 or q_sum == 0.0:
        return 1.0
    return float(0.5 * np.abs(p - q).sum())


def srmse(p_hat: np.ndarray, p_ref: np.ndarray) -> float:
    mean_ref = float(p_ref.mean())
    if mean_ref == 0.0:
        return 0.0
    rmse = float(np.sqrt(np.mean((p_hat - p_ref) ** 2)))
    return rmse / mean_ref


def field_distribution(
    tokens: np.ndarray, artifacts: Artifacts, field_key: str
) -> tuple[np.ndarray, np.ndarray]:
    support = _support(artifacts, field_key)
    return support, _dist(_realized_field_tokens(tokens, artifacts, field_key), support)


def count_distribution(
    tokens: np.ndarray, artifacts: Artifacts, which: str
) -> tuple[np.ndarray, np.ndarray]:
    counts = read_counts(tokens, artifacts)
    if which == "n_vehicles":
        support = np.arange(artifacts.caps["vehicles"] + 1, dtype=np.int64)
        return support, _dist(counts.n_veh, support)
    if which == "n_persons":
        support = np.arange(artifacts.caps["persons"] + 1, dtype=np.int64)
        return support, _dist(counts.n_per, support)
    if which == "n_trips":
        support = np.arange(artifacts.caps["trips"] + 1, dtype=np.int64)
        person_mask = (
            np.arange(artifacts.caps["persons"])[None, :] < counts.n_per[:, None]
        )
        return support, _dist(counts.n_trip[person_mask], support)
    raise ValueError(f"unknown count distribution: {which!r}")


def field_marginal_tvds(
    gen: np.ndarray, ref: np.ndarray, artifacts: Artifacts
) -> dict[str, float]:
    keys = (
        artifacts.hh_keys
        + artifacts.veh_keys
        + artifacts.person_keys
        + artifacts.trip_keys
    )
    out: dict[str, float] = {}
    for key in keys:
        support = _support(artifacts, key)
        p = _dist(_realized_field_tokens(gen, artifacts, key), support)
        q = _dist(_realized_field_tokens(ref, artifacts, key), support)
        out[key] = tvd(p, q)
    return out


def _cell_set_values(
    tokens: np.ndarray, artifacts: Artifacts, cell_set: Sequence[str], level: str
) -> list[np.ndarray]:
    counts = read_counts(tokens, artifacts)
    person_mask = np.zeros((0, 0), dtype=bool)
    trip_mask = np.zeros((0, 0, 0), dtype=bool)
    if level == "person":
        person_cap = artifacts.caps["persons"]
        person_mask = np.arange(person_cap)[None, :] < counts.n_per[:, None]
    if level == "trip":
        # realized trips per the same structure-mask convention as the per-field
        # TVD extraction; realizedness is per-trip, so field 0's positions suffice
        trip_mask = structure_mask(counts, artifacts)[:, artifacts.trip_pos[:, :, 0]]
    return [
        _var_values(tokens, artifacts, v, counts, person_mask, trip_mask)
        for v in cell_set
    ]


def srmse_cells(
    gen: np.ndarray,
    ref: np.ndarray,
    artifacts: Artifacts,
    cell_sets: Sequence[Sequence[str]],
) -> dict[str, float]:
    out: dict[str, float] = {}

    for cell_set in cell_sets:
        levels = {_level_of(v) for v in cell_set}
        if len(levels) > 1:
            raise ValueError(f"mixed-level srmse_cells set: {list(cell_set)!r}")
        level = levels.pop() if levels else "household"
        supports = [_var_support(artifacts, v) for v in cell_set]

        p = _joint_dist(_cell_set_values(gen, artifacts, cell_set, level), supports)
        q = _joint_dist(_cell_set_values(ref, artifacts, cell_set, level), supports)
        key = "__x__".join(cell_set)
        out[key] = srmse(p, q)
    return out


SRMSE_K_CAP = 25000


def srmse_k_panels(
    artifacts: Artifacts,
) -> dict[str, tuple[tuple[str, ...], tuple[int, ...]]]:
    # counts join their entity's panel; the cap decides what actually computes at k=4
    return {
        "household": (
            tuple(artifacts.hh_keys) + ("n_vehicles", "n_persons"),
            (1, 2, 3, 4),
        ),
        "person": (tuple(artifacts.person_keys) + ("n_trips",), (1, 2, 3, 4)),
        "trip": (tuple(artifacts.trip_keys), (1, 2, 4)),
    }


def _broadcast_household(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    shape = (values.shape[0],) + (1,) * (mask.ndim - 1)
    return np.broadcast_to(values.reshape(shape), mask.shape)[mask]


def _cross_row_values(
    tokens: np.ndarray, artifacts: Artifacts, counts: Counts
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    # row units: person rows carry their household's attributes and n_vehicles;
    # trip rows carry the traveler's person attributes and the household's
    # attributes (no n_vehicles)
    person_mask = np.arange(artifacts.caps["persons"])[None, :] < counts.n_per[:, None]
    trip_mask = structure_mask(counts, artifacts)[:, artifacts.trip_pos[:, :, 0]]
    person_rows: dict[str, np.ndarray] = {}
    trip_rows: dict[str, np.ndarray] = {}
    for i, key in enumerate(artifacts.hh_keys):
        col = tokens[:, artifacts.hh_pos[i]]
        person_rows[key] = _broadcast_household(col, person_mask)
        trip_rows[key] = _broadcast_household(col, trip_mask)
    person_rows["n_vehicles"] = _broadcast_household(counts.n_veh, person_mask)
    for j, key in enumerate(artifacts.person_keys):
        col = tokens[:, artifacts.person_pos[:, j]]
        person_rows[key] = col[person_mask]
        trip_rows[key] = np.broadcast_to(col[:, :, None], trip_mask.shape)[trip_mask]
    for j, key in enumerate(artifacts.trip_keys):
        trip_rows[key] = tokens[:, artifacts.trip_pos[:, :, j]][trip_mask]
    return person_rows, trip_rows


def _pair_row_values(
    tokens: np.ndarray, artifacts: Artifacts, counts: Counts
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray], int]:
    i, j = np.triu_indices(artifacts.caps["persons"], k=1)
    realized = np.arange(artifacts.caps["persons"])[None, :] < counts.n_per[:, None]
    pair_mask = realized[:, i] & realized[:, j]
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for jf, key in enumerate(artifacts.person_keys):
        col = tokens[:, artifacts.person_pos[:, jf]]
        pairs[key] = (col[:, i][pair_mask], col[:, j][pair_mask])
    hh: dict[str, np.ndarray] = {}
    for idx, key in enumerate(artifacts.hh_keys):
        hh[key] = _broadcast_household(tokens[:, artifacts.hh_pos[idx]], pair_mask)
    hh["n_vehicles"] = _broadcast_household(counts.n_veh, pair_mask)
    return pairs, hh, int(pair_mask.sum())


def pair_row_count(tokens: np.ndarray, artifacts: Artifacts) -> int:
    n_per = read_counts(tokens, artifacts).n_per.astype(np.int64)
    return int((n_per * (n_per - 1) // 2).sum())


def pair_cells(m: int) -> int:
    return m * (m + 1) // 2


def _pair_dist(
    u: np.ndarray,
    v: np.ndarray,
    support: np.ndarray,
    extra: np.ndarray | None = None,
    extra_support: np.ndarray | None = None,
) -> np.ndarray:
    # symmetrized unordered-multiset cells: (lo, hi) with lo <= hi enumerated as
    # upper-triangular indices incl. the diagonal — no slot indexing survives
    m = support.shape[0]
    total = pair_cells(m)
    n = u.shape[0]
    iu = _match_index(u, support)
    iv = _match_index(v, support)
    valid = (iu >= 0) & (iv >= 0)
    lo = np.minimum(np.clip(iu, 0, m - 1), np.clip(iv, 0, m - 1))
    hi = np.maximum(np.clip(iu, 0, m - 1), np.clip(iv, 0, m - 1))
    flat = lo * m - lo * (lo - 1) // 2 + (hi - lo)
    if extra is not None and extra_support is not None:
        ie = _match_index(extra, extra_support)
        valid &= ie >= 0
        flat = flat * extra_support.shape[0] + np.clip(
            ie, 0, extra_support.shape[0] - 1
        )
        total *= extra_support.shape[0]
    if n == 0:
        return np.zeros(total, dtype=np.float64)
    counts = np.bincount(flat[valid], minlength=total).astype(np.float64)
    return counts / n


def srmse_cross(
    gen: np.ndarray, ref: np.ndarray, artifacts: Artifacts, cap: int = SRMSE_K_CAP
) -> tuple[dict[str, float], dict[str, float], list[tuple[str, str, int]]]:
    per_subset: dict[str, float] = {}
    means: dict[str, float] = {}
    skips: list[tuple[str, str, int]] = []
    hh_side = tuple(artifacts.hh_keys) + ("n_vehicles",)
    person_side = tuple(artifacts.person_keys)
    trip_side = tuple(artifacts.trip_keys)
    supports = {
        a: _var_support(artifacts, a) for a in hh_side + person_side + trip_side
    }
    gen_counts = read_counts(gen, artifacts)
    ref_counts = read_counts(ref, artifacts)
    gen_person, gen_trip = _cross_row_values(gen, artifacts, gen_counts)
    ref_person, ref_trip = _cross_row_values(ref, artifacts, ref_counts)

    def one(
        tag: str,
        k: int,
        subset: tuple[str, ...],
        rows_g: dict[str, np.ndarray],
        rows_r: dict[str, np.ndarray],
    ) -> float | None:
        cells = int(np.prod([supports[a].shape[0] for a in subset]))
        name = "__x__".join(subset)
        if cells > cap:
            skips.append((tag, name, cells))
            return None
        p = _joint_dist([rows_g[a] for a in subset], [supports[a] for a in subset])
        q = _joint_dist([rows_r[a] for a in subset], [supports[a] for a in subset])
        value = srmse(p, q)
        per_subset[f"{tag}.k{k}.{name}"] = value
        return value

    def family(
        tag: str,
        rows_g: dict[str, np.ndarray],
        rows_r: dict[str, np.ndarray],
        side_a: tuple[str, ...],
        side_b: tuple[str, ...],
        ks: tuple[int, ...],
    ) -> None:
        for k in ks:
            values: list[float] = []
            for subset in itertools.combinations(side_a + side_b, k):
                chosen = set(subset)
                if not chosen & set(side_a) or not chosen & set(side_b):
                    continue
                value = one(tag, k, subset, rows_g, rows_r)
                if value is not None:
                    values.append(value)
            if values:
                means[f"{tag}.k{k}"] = float(np.mean(values))

    family("hp", gen_person, ref_person, hh_side, person_side, (2, 3, 4))
    family("pt", gen_trip, ref_trip, person_side, trip_side, (2, 3, 4))

    span_values: list[float] = []
    for subset in itertools.product(artifacts.hh_keys, person_side, trip_side):
        value = one("span", 3, tuple(subset), gen_trip, ref_trip)
        if value is not None:
            span_values.append(value)
    if span_values:
        means["span.k3"] = float(np.mean(span_values))

    gen_pairs, gen_pair_hh, _ = _pair_row_values(gen, artifacts, gen_counts)
    ref_pairs, ref_pair_hh, _ = _pair_row_values(ref, artifacts, ref_counts)
    pair_values: list[float] = []
    for key in person_side:
        support = supports[key]
        cells = pair_cells(support.shape[0])
        if cells > cap:
            skips.append(("pair", key, cells))
            continue
        p = _pair_dist(*gen_pairs[key], support)
        q = _pair_dist(*ref_pairs[key], support)
        value = srmse(p, q)
        per_subset[f"pair.k2.{key}"] = value
        pair_values.append(value)
    if pair_values:
        means["pair"] = float(np.mean(pair_values))

    pair_hh_values: list[float] = []
    for key in person_side:
        support = supports[key]
        for h in hh_side:
            cells = pair_cells(support.shape[0]) * supports[h].shape[0]
            name = f"{key}__x__{h}"
            if cells > cap:
                skips.append(("pair_hh", name, cells))
                continue
            p = _pair_dist(*gen_pairs[key], support, gen_pair_hh[h], supports[h])
            q = _pair_dist(*ref_pairs[key], support, ref_pair_hh[h], supports[h])
            value = srmse(p, q)
            per_subset[f"pair_hh.k3.{name}"] = value
            pair_hh_values.append(value)
    if pair_hh_values:
        means["pair_hh"] = float(np.mean(pair_hh_values))
    return per_subset, means, skips


def srmse_k(
    gen: np.ndarray, ref: np.ndarray, artifacts: Artifacts, cap: int = SRMSE_K_CAP
) -> tuple[dict[str, float], dict[str, float], list[tuple[str, str, int]]]:
    per_subset: dict[str, float] = {}
    means: dict[str, float] = {}
    skips: list[tuple[str, str, int]] = []
    for panel, (attrs, ks) in srmse_k_panels(artifacts).items():
        supports = {a: _var_support(artifacts, a) for a in attrs}
        gen_vals = dict(
            zip(attrs, _cell_set_values(gen, artifacts, attrs, panel), strict=True)
        )
        ref_vals = dict(
            zip(attrs, _cell_set_values(ref, artifacts, attrs, panel), strict=True)
        )
        for k in ks:
            values: list[float] = []
            for subset in itertools.combinations(attrs, k):
                cells = int(np.prod([supports[a].shape[0] for a in subset]))
                name = "__x__".join(subset)
                if cells > cap:
                    skips.append((panel, name, cells))
                    continue
                p = _joint_dist(
                    [gen_vals[a] for a in subset], [supports[a] for a in subset]
                )
                q = _joint_dist(
                    [ref_vals[a] for a in subset], [supports[a] for a in subset]
                )
                value = srmse(p, q)
                per_subset[f"{panel}.k{k}.{name}"] = value
                values.append(value)
            # a fully-skipped column must stay absent: 0.0 would read as perfect fit
            if values:
                means[f"{panel}.k{k}"] = float(np.mean(values))
    return per_subset, means, skips


def feasibility(raw: np.ndarray, artifacts: Artifacts) -> dict[str, float | int]:
    n, length = raw.shape
    n_cells = n * length

    counts, cell_bad = _count_violations(raw, artifacts)
    r = structure_mask(counts, artifacts)

    count_pos_mask = np.zeros(length, dtype=bool)
    count_pos_mask[artifacts.count_v_pos] = True
    count_pos_mask[artifacts.count_p_pos] = True
    count_pos_mask[artifacts.count_t_pos] = True

    outside_nonpad = (~r) & (raw != artifacts.pad_id)
    pad_in_structure_noncount = (
        r & (~count_pos_mask)[None, :] & (raw == artifacts.pad_id)
    )

    cell_viol = cell_bad | outside_nonpad | pad_in_structure_noncount
    row_viol = cell_viol.any(axis=1)

    count_pad_row_rate = float(row_viol.sum() / n) if n > 0 else 0.0
    count_pad_cell_rate = float(cell_viol.sum() / n_cells) if n_cells > 0 else 0.0

    in_range = (raw >= 0) & (raw < artifacts.vocab_size)
    safe = np.where(in_range, raw, 0)
    legal = artifacts.legality[np.arange(length)[None, :], safe]
    illegal = (~in_range) | (~legal)
    illegal_token_rate = float(illegal.sum() / n_cells) if n_cells > 0 else 0.0

    dep_lut = _dep_rank_lut(artifacts)
    if dep_lut is None:
        warnings.warn(
            "trip.departure_time_hhmm field missing; chronology_violation_rate undefined",
            stacklevel=2,
        )
        chrono_rate, chrono_n = 0.0, 0
    else:
        a, b = _consecutive_field_values(
            raw, artifacts, "trip.departure_time_hhmm", counts
        )
        vmax = dep_lut.shape[0] - 1
        ra = dep_lut[np.clip(a, 0, vmax)]
        rb = dep_lut[np.clip(b, 0, vmax)]
        valid = (ra >= 0) & (rb >= 0)
        chrono_n = int(valid.sum())
        chrono_rate = (
            float((rb[valid] < ra[valid]).sum() / chrono_n) if chrono_n > 0 else 0.0
        )

    o_lut = _value_lut(artifacts, "trip.o_activity")
    d_lut = _value_lut(artifacts, "trip.d_activity")
    d_k, o_k1 = _consecutive_cross_field_values(
        raw, artifacts, "trip.d_activity", "trip.o_activity", counts
    )
    d_val = d_lut[np.clip(d_k, 0, d_lut.shape[0] - 1)]
    o_val = o_lut[np.clip(o_k1, 0, o_lut.shape[0] - 1)]
    valid_od = (d_val >= 0) & (o_val >= 0)
    od_n = int(valid_od.sum())
    od_rate = (
        float((o_val[valid_od] != d_val[valid_od]).sum() / od_n) if od_n > 0 else 0.0
    )

    co_key = _bitmask_trip_key(artifacts)
    if co_key is None:
        phantom_rate, phantom_n = 0.0, 0
    else:
        lut = _value_lut(artifacts, co_key)
        m = lut[np.clip(_trip_field_grid(raw, artifacts, co_key), 0, lut.shape[0] - 1)]
        trip_cap = artifacts.caps["trips"]
        person_cap = artifacts.caps["persons"]
        active = np.arange(trip_cap)[None, None, :] < counts.n_trip[:, :, None]
        has_mask = active & (m >= 0)
        slot = np.arange(person_cap)[None, :, None]
        phantom = has_mask & (
            ((m >> counts.n_per[:, None, None]) > 0) | (((m >> slot) & 1) == 1)
        )
        phantom_n = int(has_mask.sum())
        phantom_rate = float(phantom.sum() / phantom_n) if phantom_n > 0 else 0.0

    return {
        "count_pad_row_rate": count_pad_row_rate,
        "count_pad_row_rate_n": n,
        "count_pad_cell_rate": count_pad_cell_rate,
        "count_pad_cell_rate_n": n_cells,
        "illegal_token_rate": illegal_token_rate,
        "illegal_token_rate_n": n_cells,
        "chronology_violation_rate": chrono_rate,
        "chronology_violation_rate_n": chrono_n,
        "od_chain_violation_rate": od_rate,
        "od_chain_violation_rate_n": od_n,
        "phantom_cotraveler_rate": phantom_rate,
        "phantom_cotraveler_rate_n": phantom_n,
    }


class ModeCompat(str):
    # str subclass so the rule spec survives compare.py's csv/report/leaderboard
    # serialization unchanged while still carrying the class pairs
    __slots__ = ("class_pairs",)

    class_pairs: tuple[tuple[int, int], ...]

    def __new__(
        cls, kind: str, class_pairs: Sequence[Sequence[int]] = ()
    ) -> ModeCompat:
        if kind not in ("exact", "class", "agnostic"):
            raise ValueError(f"unknown mode_compat: {kind!r}")
        obj = super().__new__(cls, kind)
        obj.class_pairs = tuple((int(a), int(b)) for a, b in class_pairs)
        return obj


def joint_travel_consistency(
    tokens: np.ndarray,
    artifacts: Artifacts,
    require_reciprocal: bool = True,
    mode_equal: bool | str | ModeCompat = True,
    time_tolerance_bins: int = 1,
) -> tuple[float, int]:
    # mode_equal keeps its legacy name and slot for existing callers: bools mean
    # exact/agnostic, strings or ModeCompat select the compatibility relation
    co_key = _bitmask_trip_key(artifacts)
    dep_lut = _dep_rank_lut(artifacts)
    if co_key is None or dep_lut is None:
        warnings.warn(
            "co-traveler or departure-time field missing; joint_travel_consistency undefined",
            stacklevel=2,
        )
        return 1.0, 0

    person_cap = artifacts.caps["persons"]
    trip_cap = artifacts.caps["trips"]
    counts = read_counts(tokens, artifacts)
    active = np.arange(trip_cap)[None, None, :] < counts.n_trip[:, :, None]

    co_lut = _value_lut(artifacts, co_key)
    m = co_lut[
        np.clip(_trip_field_grid(tokens, artifacts, co_key), 0, co_lut.shape[0] - 1)
    ]
    mode_lut = _value_lut(artifacts, "trip.travel_mode")
    mode_grid = _trip_field_grid(tokens, artifacts, "trip.travel_mode")
    mode = mode_lut[np.clip(mode_grid, 0, mode_lut.shape[0] - 1)]
    dep_grid = _trip_field_grid(tokens, artifacts, "trip.departure_time_hhmm")
    dep = dep_lut[np.clip(dep_grid, 0, dep_lut.shape[0] - 1)]

    bits = (m[..., None] >> np.arange(person_cap)) & 1  # [n, P, T, P]
    named = active[..., None] & (m[..., None] >= 0) & (bits == 1)

    total = int(named.sum())
    if total == 0:
        return 1.0, 0

    compat = _as_mode_compat(mode_equal)
    class_sets = _mode_class_sets(compat.class_pairs) if compat == "class" else {}
    compatible = 0
    for r, i, k, j in zip(*np.nonzero(named), strict=True):
        if j == i or j >= counts.n_per[r]:
            continue  # self-named or phantom: no counterpart exists
        cand = active[r, j].copy()
        if require_reciprocal:
            cand &= (m[r, j] >= 0) & (((m[r, j] >> i) & 1) == 1)
        if compat != "agnostic":
            # [MISSING]/illegal mode maps to -1: unknown mode is incompatible, like unknown dep
            mk = int(mode[r, i, k])
            allowed = class_sets.get(mk)
            same = (
                (mode[r, j] == mk) if allowed is None else np.isin(mode[r, j], allowed)
            )
            cand &= (mk >= 0) & (mode[r, j] >= 0) & same
        cand &= (
            (dep[r, j] >= 0)
            & (dep[r, i, k] >= 0)
            & (np.abs(dep[r, j] - dep[r, i, k]) <= time_tolerance_bins)
        )
        if cand.any():
            compatible += 1
    return compatible / total, total


def novelty(gen: np.ndarray, train: np.ndarray) -> float:
    if gen.shape[0] == 0:
        return 0.0
    gen = np.ascontiguousarray(gen, dtype=np.int32)
    train = np.ascontiguousarray(train, dtype=np.int32)
    train_set = {row.tobytes() for row in train}
    novel = sum(1 for row in gen if row.tobytes() not in train_set)
    return novel / gen.shape[0]


def unique_rate(gen: np.ndarray) -> float:
    if gen.shape[0] == 0:
        return 0.0
    gen = np.ascontiguousarray(gen, dtype=np.int32)
    unique_count = len({row.tobytes() for row in gen})
    return unique_count / gen.shape[0]


def _pattern_columns(artifacts: Artifacts, pattern: Sequence[str]) -> np.ndarray:
    cols: list[int] = []
    for p in pattern:
        if p == "hh":
            cols.extend(int(c) for c in artifacts.hh_pos)
        elif p == "count_v":
            cols.append(int(artifacts.count_v_pos))
        elif p == "count_p":
            cols.append(int(artifacts.count_p_pos))
        elif p == "count_t":
            cols.extend(int(c) for c in artifacts.count_t_pos)
        else:
            raise ValueError(f"unknown sampling_zero_recovery pattern component: {p!r}")
    return np.array(cols, dtype=np.int64)


def sampling_zero_recovery(
    gen: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    artifacts: Artifacts,
    pattern: Sequence[str],
) -> tuple[float, int]:
    cols = _pattern_columns(artifacts, pattern)

    def _rows_as_tuples(tokens: np.ndarray) -> set[tuple[int, ...]]:
        sub = tokens[:, cols]
        return {tuple(int(v) for v in row) for row in sub}

    train_patterns = _rows_as_tuples(train)
    test_patterns = _rows_as_tuples(test)
    s = test_patterns - train_patterns
    if len(s) == 0:
        return 1.0, 0

    gen_patterns = _rows_as_tuples(gen)
    recovered = len(gen_patterns & s)
    return recovered / len(s), len(s)


@dataclass(frozen=True)
class DcrResult:
    values: np.ndarray
    mean: float
    p5: float
    min: float
    hist: np.ndarray
    n_compared: int


def dcr(
    gen: np.ndarray,
    train: np.ndarray,
    artifacts: Artifacts,
    max_rows: int,
    block_bytes: int,
    seed: int,
    bins: int = 40,
) -> DcrResult:
    if gen.shape[0] == 0 or train.shape[0] == 0:
        return DcrResult(
            values=np.zeros(0, dtype=np.float64),
            mean=0.0,
            p5=0.0,
            min=0.0,
            hist=np.zeros(bins, dtype=np.int64),
            n_compared=0,
        )

    rng = np.random.default_rng(seed)
    if gen.shape[0] > max_rows:
        idx = rng.choice(gen.shape[0], size=max_rows, replace=False)
        gen_sub = gen[idx]
    else:
        gen_sub = gen

    length = artifacts.length
    dtype = np.uint8 if artifacts.vocab_size < 256 else np.uint16
    g = gen_sub.astype(dtype)
    t = train.astype(dtype)

    nonpad_mask = g != artifacts.pad_id
    nonpad_count = np.maximum(nonpad_mask.sum(axis=1).astype(np.float64), 1.0)

    g_rows = g.shape[0]
    t_rows = t.shape[0]
    budget = max(block_bytes // max(length, 1), 1)
    g_chunk = max(1, min(g_rows, int(np.sqrt(budget))))
    t_chunk = max(1, min(t_rows, budget // g_chunk))

    best = np.full(g_rows, np.inf, dtype=np.float64)
    for gi in range(0, g_rows, g_chunk):
        g_end = min(gi + g_chunk, g_rows)
        g_block = g[gi:g_end]
        mask_block = nonpad_mask[gi:g_end]
        for ti in range(0, t_rows, t_chunk):
            t_end = min(ti + t_chunk, t_rows)
            t_block = t[ti:t_end]
            diff = (g_block[:, None, :] != t_block[None, :, :]) & mask_block[:, None, :]
            mism = diff.sum(axis=2).astype(np.float64)
            best[gi:g_end] = np.minimum(best[gi:g_end], mism.min(axis=1))

    values = best / nonpad_count
    edges = np.linspace(0, 1, bins + 1)
    hist_counts, _ = np.histogram(values, bins=edges)

    return DcrResult(
        values=values.astype(np.float64),
        mean=float(values.mean()),
        p5=float(np.percentile(values, 5)),
        min=float(values.min()),
        hist=hist_counts.astype(np.int64),
        n_compared=int(g_rows),
    )


@dataclass(frozen=True)
class JointTravelConfig:
    require_reciprocal: bool = True
    # the pair mirrors configs/eval/default.yaml, which quotes the dictionary labels
    mode_compat: ModeCompat = ModeCompat("class", ((4, 5),))
    time_tolerance_bins: int = 1

    @property
    def mode_equal(self) -> ModeCompat:
        # legacy alias: compare.py reads jt.mode_equal and forwards it positionally
        return self.mode_compat

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> JointTravelConfig:
        raw = m.get("mode_compat")
        if raw is None:
            legacy = m.get("mode_equal")
            raw = cls.mode_compat if legacy is None else legacy
        base = _as_mode_compat(raw)
        pairs = m.get("mode_class_pairs")
        if pairs is None:
            pairs = base.class_pairs or cls.mode_compat.class_pairs
        return cls(
            require_reciprocal=bool(
                m.get("require_reciprocal", cls.require_reciprocal)
            ),
            mode_compat=ModeCompat(str(base), pairs),
            time_tolerance_bins=int(
                m.get("time_tolerance_bins", cls.time_tolerance_bins)
            ),
        )


@dataclass(frozen=True)
class EvalConfig:
    srmse_cells: tuple[tuple[str, ...], ...] = (
        ("household.area_type", "n_vehicles"),
        ("household.home_type", "n_vehicles"),
        ("household.home_ownership", "n_vehicles"),
        ("household.hh_income_broad", "n_vehicles"),
        ("person.age", "person.license"),
    )
    sampling_zero_pattern: tuple[str, ...] = ("hh", "count_v", "count_p")
    srmse_k_cap: int = SRMSE_K_CAP
    dcr_max_rows: int = 2000
    dcr_block_bytes: int = 1 << 27
    dcr_bins: int = 40
    seed: int = 0
    joint_travel: JointTravelConfig = JointTravelConfig()

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> EvalConfig:
        if OmegaConf.is_config(m):
            data: dict[str, Any] = OmegaConf.to_container(m, resolve=True)  # type: ignore[assignment]
        else:
            data = dict(m)
        cells = tuple(tuple(cell) for cell in data.get("srmse_cells", cls.srmse_cells))
        pattern = tuple(data.get("sampling_zero_pattern", cls.sampling_zero_pattern))
        return cls(
            srmse_cells=cells,
            sampling_zero_pattern=pattern,
            srmse_k_cap=int(data.get("srmse_k_cap", cls.srmse_k_cap)),
            dcr_max_rows=int(data.get("dcr_max_rows", cls.dcr_max_rows)),
            dcr_block_bytes=int(data.get("dcr_block_bytes", cls.dcr_block_bytes)),
            dcr_bins=int(data.get("dcr_bins", cls.dcr_bins)),
            seed=int(data.get("seed", cls.seed)),
            joint_travel=JointTravelConfig.from_mapping(data.get("joint_travel", {})),
        )


def compute_all(
    samples: np.ndarray, artifacts: Artifacts, cfg: EvalConfig, ref_split: str = "test"
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n = samples.shape[0]
    out["meta.n_samples"] = int(n)

    feas = feasibility(samples, artifacts)
    for k, v in feas.items():
        out[f"feasibility.{k}"] = v

    canon, repair_counters = canonicalize(samples, artifacts)
    for k, v in repair_counters.items():
        out[f"repair.{k}"] = v

    train = artifacts.split_tokens("train")
    test = artifacts.split_tokens(ref_split)

    field_tvds = field_marginal_tvds(canon, test, artifacts)
    for k, v in field_tvds.items():
        out[f"fit.tvd.{k}"] = v

    hh_vals = [field_tvds[k] for k in artifacts.hh_keys]
    veh_vals = [field_tvds[k] for k in artifacts.veh_keys]
    person_vals = [field_tvds[k] for k in artifacts.person_keys]
    trip_vals = [field_tvds[k] for k in artifacts.trip_keys]
    all_vals = hh_vals + veh_vals + person_vals + trip_vals
    out["fit.tvd_mean.household"] = float(np.mean(hh_vals)) if hh_vals else 0.0
    out["fit.tvd_mean.vehicle"] = float(np.mean(veh_vals)) if veh_vals else 0.0
    out["fit.tvd_mean.person"] = float(np.mean(person_vals)) if person_vals else 0.0
    out["fit.tvd_mean.trip"] = float(np.mean(trip_vals)) if trip_vals else 0.0
    out["fit.tvd_mean.overall"] = float(np.mean(all_vals)) if all_vals else 0.0

    srmse_vals = srmse_cells(canon, test, artifacts, cfg.srmse_cells)
    for k, v in srmse_vals.items():
        out[f"fit.srmse.{k}"] = v
    out["fit.srmse_mean"] = (
        float(np.mean(list(srmse_vals.values()))) if srmse_vals else 0.0
    )

    _, srmse_k_means, srmse_k_skips = srmse_k(canon, test, artifacts, cfg.srmse_k_cap)
    for k, v in srmse_k_means.items():
        out[f"fit.srmse_k.{k}"] = v
    out["fit.srmse_k.skipped_subsets"] = len(srmse_k_skips)

    _, cross_means, cross_skips = srmse_cross(canon, test, artifacts, cfg.srmse_k_cap)
    for k, v in cross_means.items():
        out[f"fit.srmse_cross.{k}"] = v
    out["fit.srmse_cross.skipped_subsets"] = len(cross_skips)

    jt = cfg.joint_travel
    # raw samples, not canon: canonicalize would repair self-bit masks to [MISSING],
    # silently excluding references that must count as incompatible
    joint_rate, joint_n = joint_travel_consistency(
        samples,
        artifacts,
        jt.require_reciprocal,
        jt.mode_compat,
        jt.time_tolerance_bins,
    )
    out["joint.travel_consistency"] = joint_rate
    out["joint.travel_consistency_n"] = joint_n

    out["diversity.novelty"] = novelty(canon, train)
    out["diversity.unique_rate"] = unique_rate(canon)
    zero_rate, zero_n = sampling_zero_recovery(
        canon, train, test, artifacts, cfg.sampling_zero_pattern
    )
    out["diversity.sampling_zero_recovery"] = zero_rate
    out["diversity.sampling_zero_n"] = zero_n

    dcr_result = dcr(
        canon,
        train,
        artifacts,
        cfg.dcr_max_rows,
        cfg.dcr_block_bytes,
        cfg.seed,
        cfg.dcr_bins,
    )
    out["privacy.dcr_mean"] = dcr_result.mean
    out["privacy.dcr_p5"] = dcr_result.p5
    out["privacy.dcr_min"] = dcr_result.min
    out["privacy.dcr_n"] = dcr_result.n_compared
    edges = np.linspace(0, 1, cfg.dcr_bins + 1)
    out["privacy.dcr_hist"] = {
        "edges": edges.tolist(),
        "counts": [int(c) for c in dcr_result.hist],
    }

    return out
