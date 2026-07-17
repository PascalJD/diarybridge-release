from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class _Layout:
    hh_keys: list[str]
    veh_keys: list[str]
    person_keys: list[str]
    trip_keys: list[str]
    hh_pos: np.ndarray
    count_v_pos: int
    veh_pos: np.ndarray
    count_p_pos: int
    person_pos: np.ndarray
    count_t_pos: np.ndarray
    trip_pos: np.ndarray


def _parse_layout(field_spec: dict[str, Any]) -> _Layout:
    length = field_spec["length"]
    caps = field_spec["caps"]
    positions = field_spec["positions"]

    hh_positions = sorted(
        (p for p in positions if p["kind"] == "hh_field"), key=lambda p: p["index"]
    )
    hh_keys = [p["field_key"] for p in hh_positions]
    hh_pos = np.array([p["index"] for p in hh_positions], dtype=np.int64)

    count_v_positions = [p for p in positions if p["kind"] == "count_v"]
    assert len(count_v_positions) == 1
    count_v_pos = int(count_v_positions[0]["index"])

    veh_positions = [p for p in positions if p["kind"] == "veh_field"]
    veh_keys: list[str] = []
    for p in veh_positions:
        if p["veh_slot"] == 0 and p["field_key"] not in veh_keys:
            veh_keys.append(p["field_key"])
    veh_col = {k: i for i, k in enumerate(veh_keys)}
    veh_pos = np.zeros((caps["vehicles"], len(veh_keys)), dtype=np.int64)
    for p in veh_positions:
        veh_pos[p["veh_slot"], veh_col[p["field_key"]]] = p["index"]

    count_p_positions = [p for p in positions if p["kind"] == "count_p"]
    assert len(count_p_positions) == 1
    count_p_pos = int(count_p_positions[0]["index"])

    person_positions = [p for p in positions if p["kind"] == "person_field"]
    person_keys: list[str] = []
    for p in person_positions:
        if p["person_slot"] == 0 and p["field_key"] not in person_keys:
            person_keys.append(p["field_key"])
    person_col = {k: i for i, k in enumerate(person_keys)}
    person_pos = np.zeros((caps["persons"], len(person_keys)), dtype=np.int64)
    for p in person_positions:
        person_pos[p["person_slot"], person_col[p["field_key"]]] = p["index"]

    count_t_positions = [p for p in positions if p["kind"] == "count_t"]
    count_t_pos = np.zeros(caps["persons"], dtype=np.int64)
    for p in count_t_positions:
        count_t_pos[p["person_slot"]] = p["index"]

    trip_positions = [p for p in positions if p["kind"] == "trip_field"]
    trip_keys: list[str] = []
    for p in trip_positions:
        if (
            p["person_slot"] == 0
            and p["trip_slot"] == 0
            and p["field_key"] not in trip_keys
        ):
            trip_keys.append(p["field_key"])
    trip_col = {k: i for i, k in enumerate(trip_keys)}
    trip_pos = np.zeros(
        (caps["persons"], caps["trips"], len(trip_keys)), dtype=np.int64
    )
    for p in trip_positions:
        trip_pos[p["person_slot"], p["trip_slot"], trip_col[p["field_key"]]] = p[
            "index"
        ]

    all_idx = np.concatenate(
        [
            hh_pos,
            np.array([count_v_pos], dtype=np.int64),
            veh_pos.reshape(-1),
            np.array([count_p_pos], dtype=np.int64),
            person_pos.reshape(-1),
            count_t_pos,
            trip_pos.reshape(-1),
        ]
    )
    assert all_idx.shape[0] == length
    assert np.array_equal(np.sort(all_idx), np.arange(length))

    return _Layout(
        hh_keys=hh_keys,
        veh_keys=veh_keys,
        person_keys=person_keys,
        trip_keys=trip_keys,
        hh_pos=hh_pos,
        count_v_pos=count_v_pos,
        veh_pos=veh_pos,
        count_p_pos=count_p_pos,
        person_pos=person_pos,
        count_t_pos=count_t_pos,
        trip_pos=trip_pos,
    )


@dataclass
class Artifacts:
    tokens: np.ndarray
    vocab: dict[str, Any]
    field_spec: dict[str, Any]
    legality: np.ndarray
    splits: dict[str, Any]
    length: int
    vocab_size: int
    pad_id: int
    missing_id: int
    na_id: int
    count_base: int
    caps: dict[str, int]
    hh_keys: list[str]
    veh_keys: list[str]
    person_keys: list[str]
    trip_keys: list[str]
    hh_pos: np.ndarray
    count_v_pos: int
    veh_pos: np.ndarray
    count_p_pos: int
    person_pos: np.ndarray
    count_t_pos: np.ndarray
    trip_pos: np.ndarray
    field_ids: dict[str, np.ndarray]

    @classmethod
    def load(cls, processed_dir: str | Path) -> Artifacts:
        d = Path(processed_dir)
        tokens = np.load(d / "encoded.npy")
        vocab = json.loads((d / "vocab.json").read_text())
        field_spec = json.loads((d / "field_spec.json").read_text())
        legality = np.load(d / "legality_mask.npy")
        splits = json.loads((d / "splits.json").read_text())

        layout = _parse_layout(field_spec)
        specials = vocab["specials"]
        count_ids = np.array(vocab["count_ids"], dtype=np.int64)
        field_ids = {
            key: np.array(spec["ids"], dtype=np.int64)
            for key, spec in vocab["fields"].items()
        }

        return cls(
            tokens=tokens,
            vocab=vocab,
            field_spec=field_spec,
            legality=legality,
            splits=splits,
            length=field_spec["length"],
            vocab_size=vocab["size"],
            pad_id=specials["pad"],
            missing_id=specials["missing"],
            na_id=specials["na"],
            count_base=int(count_ids[0]),
            caps=field_spec["caps"],
            hh_keys=layout.hh_keys,
            veh_keys=layout.veh_keys,
            person_keys=layout.person_keys,
            trip_keys=layout.trip_keys,
            hh_pos=layout.hh_pos,
            count_v_pos=layout.count_v_pos,
            veh_pos=layout.veh_pos,
            count_p_pos=layout.count_p_pos,
            person_pos=layout.person_pos,
            count_t_pos=layout.count_t_pos,
            trip_pos=layout.trip_pos,
            field_ids=field_ids,
        )

    def split_indices(self, split: str) -> np.ndarray:
        if split == "all":
            return np.arange(self.tokens.shape[0], dtype=np.int64)
        return np.asarray(self.splits[split], dtype=np.int64)

    def split_tokens(self, split: str) -> np.ndarray:
        return self.tokens[self.split_indices(split)]


@dataclass
class Frames:
    households: pd.DataFrame
    vehicles: pd.DataFrame
    persons: pd.DataFrame
    trips: pd.DataFrame


def _short(key: str) -> str:
    return key.split(".", 1)[1]


def to_frames(tokens: np.ndarray, artifacts: Artifacts) -> Frames:
    n = tokens.shape[0]
    count_base = artifacts.count_base

    n_veh = tokens[:, artifacts.count_v_pos] - count_base
    n_per = tokens[:, artifacts.count_p_pos] - count_base
    n_trip = tokens[:, artifacts.count_t_pos] - count_base

    hh_cols = [_short(k) for k in artifacts.hh_keys]
    hh_data: dict[str, np.ndarray] = {"hh_idx": np.arange(n, dtype=np.int64)}
    hh_vals = tokens[:, artifacts.hh_pos]
    for j, col in enumerate(hh_cols):
        hh_data[col] = hh_vals[:, j]
    hh_data["n_vehicles"] = n_veh
    hh_data["n_persons"] = n_per
    households = pd.DataFrame(hh_data)

    veh_cap = artifacts.caps["vehicles"]
    V = tokens[:, artifacts.veh_pos]
    vmask = np.arange(veh_cap)[None, :] < n_veh[:, None]
    v_hh, v_slot = np.nonzero(vmask)
    v_vals = V[v_hh, v_slot]
    veh_cols = [_short(k) for k in artifacts.veh_keys]
    veh_data: dict[str, np.ndarray] = {"hh_idx": v_hh, "slot": v_slot}
    for j, col in enumerate(veh_cols):
        veh_data[col] = v_vals[:, j]
    vehicles = pd.DataFrame(veh_data)

    person_cap = artifacts.caps["persons"]
    P = tokens[:, artifacts.person_pos]
    pmask = np.arange(person_cap)[None, :] < n_per[:, None]
    p_hh, p_slot = np.nonzero(pmask)
    p_vals = P[p_hh, p_slot]
    person_cols = [_short(k) for k in artifacts.person_keys]
    person_data: dict[str, np.ndarray] = {"hh_idx": p_hh, "slot": p_slot}
    for j, col in enumerate(person_cols):
        person_data[col] = p_vals[:, j]
    person_data["n_trips"] = n_trip[pmask]
    persons = pd.DataFrame(person_data)

    trip_cap = artifacts.caps["trips"]
    T = tokens[:, artifacts.trip_pos]
    tmask = np.arange(trip_cap)[None, None, :] < n_trip[:, :, None]
    t_hh, t_pslot, t_tslot = np.nonzero(tmask)
    t_vals = T[t_hh, t_pslot, t_tslot]
    trip_cols = [_short(k) for k in artifacts.trip_keys]
    trip_data: dict[str, np.ndarray] = {
        "hh_idx": t_hh,
        "person_slot": t_pslot,
        "trip_slot": t_tslot,
    }
    for j, col in enumerate(trip_cols):
        trip_data[col] = t_vals[:, j]
    trips = pd.DataFrame(trip_data)

    return Frames(
        households=households, vehicles=vehicles, persons=persons, trips=trips
    )


def from_frames(frames: Frames, artifacts: Artifacts) -> np.ndarray:
    n = len(frames.households)
    hh_idx = frames.households["hh_idx"].to_numpy(dtype=np.int64)
    assert np.array_equal(hh_idx, np.arange(n))

    out = np.full((n, artifacts.length), artifacts.pad_id, dtype=np.int32)

    hh_cols = [_short(k) for k in artifacts.hh_keys]
    out[:, artifacts.hh_pos] = frames.households[hh_cols].to_numpy(dtype=np.int32)

    veh_cap = artifacts.caps["vehicles"]
    v_idx = frames.vehicles["hh_idx"].to_numpy(dtype=np.int64)
    v_slot = frames.vehicles["slot"].to_numpy(dtype=np.int64)
    assert v_slot.size == 0 or v_slot.max() < veh_cap
    n_veh = np.bincount(v_idx, minlength=n)
    assert (n_veh <= veh_cap).all()
    out[:, artifacts.count_v_pos] = artifacts.count_base + n_veh
    veh_cols = [_short(k) for k in artifacts.veh_keys]
    if v_idx.size:
        out[v_idx[:, None], artifacts.veh_pos[v_slot]] = frames.vehicles[
            veh_cols
        ].to_numpy(dtype=np.int32)

    person_cap = artifacts.caps["persons"]
    p_idx = frames.persons["hh_idx"].to_numpy(dtype=np.int64)
    p_slot = frames.persons["slot"].to_numpy(dtype=np.int64)
    assert p_slot.size == 0 or p_slot.max() < person_cap
    n_per = np.bincount(p_idx, minlength=n)
    assert (n_per <= person_cap).all()
    out[:, artifacts.count_p_pos] = artifacts.count_base + n_per
    person_cols = [_short(k) for k in artifacts.person_keys]
    if p_idx.size:
        out[p_idx[:, None], artifacts.person_pos[p_slot]] = frames.persons[
            person_cols
        ].to_numpy(dtype=np.int32)

    trip_cap = artifacts.caps["trips"]
    t_idx = frames.trips["hh_idx"].to_numpy(dtype=np.int64)
    t_pslot = frames.trips["person_slot"].to_numpy(dtype=np.int64)
    t_tslot = frames.trips["trip_slot"].to_numpy(dtype=np.int64)
    assert t_tslot.size == 0 or t_tslot.max() < trip_cap
    n_trip_flat = np.bincount(
        t_idx * person_cap + t_pslot, minlength=n * person_cap
    ).reshape(n, person_cap)
    assert (n_trip_flat <= trip_cap).all()
    out[:, artifacts.count_t_pos] = artifacts.count_base + n_trip_flat
    trip_cols = [_short(k) for k in artifacts.trip_keys]
    if t_idx.size:
        out[t_idx[:, None], artifacts.trip_pos[t_pslot, t_tslot]] = frames.trips[
            trip_cols
        ].to_numpy(dtype=np.int32)

    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def write_samples(
    out_dir: str | Path, tokens: np.ndarray, meta: dict[str, Any]
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "samples.npy", tokens.astype(np.int32))
    with (out_dir / "meta.json").open("w") as f:
        json.dump(meta, f, indent=1, default=_json_default)


def read_samples(sample_dir: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    sample_dir = Path(sample_dir)
    tokens = np.load(sample_dir / "samples.npy")
    meta = json.loads((sample_dir / "meta.json").read_text())
    return tokens, meta
