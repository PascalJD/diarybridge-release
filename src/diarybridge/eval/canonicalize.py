from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diarybridge.baselines.data_io import Artifacts


@dataclass(frozen=True)
class Counts:
    n_veh: np.ndarray
    n_per: np.ndarray
    n_trip: np.ndarray


def position_count_cap(artifacts: Artifacts, pos: int) -> int:
    values = np.arange(13, dtype=np.int64)
    legal = artifacts.legality[pos, artifacts.count_base + values]
    if not legal.any():
        return 0
    return int(values[legal].max())


def _read_count_cell(
    tokens: np.ndarray, pos: int, cap: int, count_base: int
) -> np.ndarray:
    t = tokens[:, pos].astype(np.int64)
    is_count = (t >= count_base) & (t <= count_base + 12)
    raw = np.where(is_count, t - count_base, 0)
    value = np.clip(raw, 0, cap)
    return np.where(is_count, value, 0)


def read_counts(tokens: np.ndarray, artifacts: Artifacts) -> Counts:
    count_base = artifacts.count_base
    cap_v = position_count_cap(artifacts, artifacts.count_v_pos)
    cap_p = position_count_cap(artifacts, artifacts.count_p_pos)

    n_veh = _read_count_cell(tokens, artifacts.count_v_pos, cap_v, count_base)
    n_per = _read_count_cell(tokens, artifacts.count_p_pos, cap_p, count_base)

    person_cap = artifacts.caps["persons"]
    n_trip = np.zeros((tokens.shape[0], person_cap), dtype=np.int64)
    for p in range(person_cap):
        pos = int(artifacts.count_t_pos[p])
        cap_t = position_count_cap(artifacts, pos)
        n_trip[:, p] = _read_count_cell(tokens, pos, cap_t, count_base)

    person_idx = np.arange(person_cap)[None, :]
    n_trip = np.where(person_idx < n_per[:, None], n_trip, 0)

    return Counts(n_veh=n_veh, n_per=n_per, n_trip=n_trip)


def structure_mask(counts: Counts, artifacts: Artifacts) -> np.ndarray:
    n = counts.n_veh.shape[0]
    mask = np.zeros((n, artifacts.length), dtype=bool)
    mask[:, artifacts.hh_pos] = True
    mask[:, artifacts.count_v_pos] = True
    mask[:, artifacts.count_p_pos] = True
    mask[:, artifacts.count_t_pos] = True

    veh_cap = artifacts.caps["vehicles"]
    veh_active = np.arange(veh_cap)[None, :] < counts.n_veh[:, None]
    for j in range(artifacts.veh_pos.shape[1]):
        mask[:, artifacts.veh_pos[:, j]] = veh_active

    person_cap = artifacts.caps["persons"]
    person_active = np.arange(person_cap)[None, :] < counts.n_per[:, None]
    for j in range(artifacts.person_pos.shape[1]):
        mask[:, artifacts.person_pos[:, j]] = person_active

    trip_cap = artifacts.caps["trips"]
    trip_active = np.arange(trip_cap)[None, None, :] < counts.n_trip[:, :, None]
    for j in range(artifacts.trip_pos.shape[2]):
        mask[:, artifacts.trip_pos[:, :, j]] = trip_active

    return mask


def canonicalize(
    tokens: np.ndarray, artifacts: Artifacts
) -> tuple[np.ndarray, dict[str, int | float]]:
    n, length = tokens.shape
    out = tokens.copy()
    count_base = artifacts.count_base

    cap_v = position_count_cap(artifacts, artifacts.count_v_pos)
    cap_p = position_count_cap(artifacts, artifacts.count_p_pos)

    def _parse(pos: int, cap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = out[:, pos].astype(np.int64)
        is_count = (t >= count_base) & (t <= count_base + 12)
        raw = np.where(is_count, t - count_base, 0)
        clamped = is_count & (raw > cap)
        invalid = ~is_count
        value = np.clip(raw, 0, cap)
        return value, clamped, invalid

    n_veh, veh_clamped, veh_invalid = _parse(artifacts.count_v_pos, cap_v)
    n_per, per_clamped, per_invalid = _parse(artifacts.count_p_pos, cap_p)

    person_cap = artifacts.caps["persons"]
    n_trip = np.zeros((n, person_cap), dtype=np.int64)
    t_clamped = np.zeros((n, person_cap), dtype=bool)
    t_invalid = np.zeros((n, person_cap), dtype=bool)
    for p in range(person_cap):
        pos = int(artifacts.count_t_pos[p])
        cap_t = position_count_cap(artifacts, pos)
        value, clamped, invalid = _parse(pos, cap_t)
        n_trip[:, p] = value
        t_clamped[:, p] = clamped
        t_invalid[:, p] = invalid

    count_clamped = int(veh_clamped.sum() + per_clamped.sum() + t_clamped.sum())
    count_invalid = int(veh_invalid.sum() + per_invalid.sum() + t_invalid.sum())

    person_idx = np.arange(person_cap)[None, :]
    orphan = (n_trip > 0) & (person_idx >= n_per[:, None])
    count_t_orphan = int(orphan.sum())
    n_trip = np.where(person_idx < n_per[:, None], n_trip, 0)

    counts = Counts(n_veh=n_veh, n_per=n_per, n_trip=n_trip)

    out[:, artifacts.count_v_pos] = count_base + n_veh
    out[:, artifacts.count_p_pos] = count_base + n_per
    for p in range(person_cap):
        pos = int(artifacts.count_t_pos[p])
        out[:, pos] = count_base + n_trip[:, p]

    r = structure_mask(counts, artifacts)

    outside_nonpad = (~r) & (out != artifacts.pad_id)
    pad_written = int(outside_nonpad.sum())
    out = np.where(outside_nonpad, artifacts.pad_id, out)

    count_positions = np.zeros(length, dtype=bool)
    count_positions[artifacts.count_v_pos] = True
    count_positions[artifacts.count_p_pos] = True
    count_positions[artifacts.count_t_pos] = True
    noncount_mask = r & ~count_positions[None, :]

    in_range = (out >= 0) & (out < artifacts.vocab_size)
    safe_tok = np.where(in_range, out, 0)
    legal = artifacts.legality[np.arange(length)[None, :], safe_tok]
    acceptable = (out == artifacts.missing_id) | (
        in_range & legal & (out != artifacts.pad_id)
    )

    to_missing_mask = noncount_mask & ~acceptable
    to_missing = int(to_missing_mask.sum())
    out = np.where(to_missing_mask, artifacts.missing_id, out)

    cells_changed = int((out != tokens).sum())
    rows_repaired = int(np.any(out != tokens, axis=1).sum())
    total_cells = n * length
    cell_change_rate = cells_changed / total_cells if total_cells > 0 else 0.0

    counters: dict[str, int | float] = {
        "rows": n,
        "rows_repaired": rows_repaired,
        "count_clamped": count_clamped,
        "count_invalid": count_invalid,
        "count_t_orphan": count_t_orphan,
        "pad_written": pad_written,
        "to_missing": to_missing,
        "cells_changed": cells_changed,
        "cell_change_rate": cell_change_rate,
    }
    return out.astype(tokens.dtype), counters
