from __future__ import annotations

import enum
import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from omegaconf import DictConfig, ListConfig

if TYPE_CHECKING:
    from diarybridge.data.vocab import Vocab

BLOCKS: tuple[str, ...] = ("household", "vehicle", "person", "trip")


class Special(enum.Enum):
    MISSING = "MISSING"
    NA = "NA"


Value = int | Special


def hhmm_to_minutes(v: int) -> int:
    return (v // 100) * 60 + v % 100


TRANSFORMS = {"hhmm_to_minutes": hhmm_to_minutes}


@dataclass(frozen=True)
class FieldSpec:
    block: str
    name: str
    kind: str
    values: tuple[int, ...]
    bin_edges: tuple[float, ...]
    transform: str | None
    missing_codes: tuple[int, ...]
    na_rule_field: str | None
    na_rule_below: int | None
    population: str | None

    @property
    def key(self) -> str:
        return f"{self.block}.{self.name}"

    @property
    def n_values(self) -> int:
        return len(self.bin_edges) + 1 if self.kind == "binned" else len(self.values)


@dataclass(frozen=True)
class PositionSpec:
    index: int
    kind: str
    field: FieldSpec | None
    veh_slot: int | None
    person_slot: int | None
    trip_slot: int | None


@dataclass(frozen=True)
class EncodingSpec:
    hh_fields: tuple[FieldSpec, ...]
    vehicle_fields: tuple[FieldSpec, ...]
    person_fields: tuple[FieldSpec, ...]
    trip_fields: tuple[FieldSpec, ...]
    v_max: int
    p_max: int
    t_max: int
    cap_policy: str

    @property
    def length(self) -> int:
        h, v, p, t = (len(f) for f in self.block_fields().values())
        return (
            h
            + 1
            + self.v_max * v
            + 1
            + self.p_max * p
            + self.p_max * (1 + self.t_max * t)
        )

    @property
    def max_count(self) -> int:
        return max(self.v_max, self.p_max, self.t_max)

    def block_fields(self) -> dict[str, tuple[FieldSpec, ...]]:
        return {
            "household": self.hh_fields,
            "vehicle": self.vehicle_fields,
            "person": self.person_fields,
            "trip": self.trip_fields,
        }

    def all_fields(self) -> tuple[FieldSpec, ...]:
        return (
            self.hh_fields + self.vehicle_fields + self.person_fields + self.trip_fields
        )

    def positions(self) -> tuple[PositionSpec, ...]:
        return _positions(self)


@functools.lru_cache(maxsize=8)
def _positions(spec: EncodingSpec) -> tuple[PositionSpec, ...]:
    out: list[PositionSpec] = []

    def add(
        kind: str, field: FieldSpec | None, v: int | None, p: int | None, t: int | None
    ) -> None:
        out.append(PositionSpec(len(out), kind, field, v, p, t))

    for f in spec.hh_fields:
        add("hh_field", f, None, None, None)
    add("count_v", None, None, None, None)
    for j in range(spec.v_max):
        for f in spec.vehicle_fields:
            add("veh_field", f, j, None, None)
    add("count_p", None, None, None, None)
    for i in range(spec.p_max):
        for f in spec.person_fields:
            add("person_field", f, None, i, None)
    for i in range(spec.p_max):
        add("count_t", None, None, i, None)
        for k in range(spec.t_max):
            for f in spec.trip_fields:
                add("trip_field", f, None, i, k)
    return tuple(out)


def field_id_table(spec: EncodingSpec) -> tuple[dict[tuple[str, str], int], int]:
    ids: dict[tuple[str, str], int] = {}
    for f in spec.hh_fields:
        ids[("hh_field", f.name)] = len(ids)
    ids[("count_v", "")] = len(ids)
    for f in spec.vehicle_fields:
        ids[("veh_field", f.name)] = len(ids)
    ids[("count_p", "")] = len(ids)
    for f in spec.person_fields:
        ids[("person_field", f.name)] = len(ids)
    ids[("count_t", "")] = len(ids)
    for f in spec.trip_fields:
        ids[("trip_field", f.name)] = len(ids)
    return ids, len(ids)


def _expand_edges(edges: object) -> tuple[float, ...]:
    if isinstance(edges, dict | DictConfig):
        return tuple(
            float(x) for x in np.arange(edges["start"], edges["stop"], edges["step"])
        )
    if isinstance(edges, list | tuple | ListConfig):
        return tuple(float(x) for x in edges)
    raise TypeError(f"unsupported bin_edges: {edges!r}")


def build_field(
    block: str, cfg: DictConfig, observed: tuple[int, ...] | None
) -> FieldSpec:
    kind = str(cfg["kind"])
    if kind in ("categorical", "bitmask") and observed is None:
        raise ValueError(f"{kind} field {block}.{cfg['name']} needs observed values")
    if kind == "bitmask" and block != "trip":
        raise ValueError(
            f"bitmask field {block}.{cfg['name']} only supported in the trip block"
        )
    na_rule = cfg.get("na_rule")
    return FieldSpec(
        block=block,
        name=str(cfg["name"]),
        kind=kind,
        values=tuple(observed) if kind in ("categorical", "bitmask") else (),
        bin_edges=_expand_edges(cfg["bin_edges"]) if kind == "binned" else (),
        transform=str(cfg["transform"]) if cfg.get("transform") is not None else None,
        missing_codes=tuple(int(c) for c in cfg.get("missing_codes", [])),
        na_rule_field=str(na_rule["field"]) if na_rule is not None else None,
        na_rule_below=int(na_rule["below"]) if na_rule is not None else None,
        population=(
            str(cfg["population"]) if cfg.get("population") is not None else None
        ),
    )


def build_spec(
    features_cfg: DictConfig,
    data_cfg: DictConfig,
    observed_values: dict[str, tuple[int, ...]],
) -> EncodingSpec:
    def fields(block: str) -> tuple[FieldSpec, ...]:
        return tuple(
            build_field(block, f, observed_values.get(f"{block}.{f['name']}"))
            for f in features_cfg[block]
        )

    return EncodingSpec(
        hh_fields=fields("household"),
        vehicle_fields=fields("vehicle"),
        person_fields=fields("person"),
        trip_fields=fields("trip"),
        v_max=int(data_cfg.caps.vehicles),
        p_max=int(data_cfg.caps.persons),
        t_max=int(data_cfg.caps.trips),
        cap_policy=str(data_cfg.cap_policy),
    )


def as_int(raw: object) -> int:
    f = float(raw)  # type: ignore[arg-type]
    i = int(f)
    if f != i:
        raise ValueError(f"non-integer value {raw!r}")
    return i


def canonical_value(
    field: FieldSpec, raw: object, context_age: int | None = None
) -> Value:
    if raw is None or pd.isna(raw):
        if not field.missing_codes:
            raise ValueError(f"unexpected missing value in {field.key}")
        return Special.MISSING
    v = as_int(raw)
    if v in field.missing_codes:
        if (
            field.na_rule_below is not None
            and context_age is not None
            and context_age < field.na_rule_below
        ):
            return Special.NA
        return Special.MISSING
    if field.transform is not None:
        v = TRANSFORMS[field.transform](v)
    if field.kind == "binned":
        return int(np.digitize(v, field.bin_edges))
    if v not in field.values:
        raise ValueError(f"value {v} not in vocabulary of {field.key}")
    return v


def bin_label(field: FieldSpec, i: int) -> str:
    e = field.bin_edges
    if i == 0:
        return f"<{e[0]:g}"
    if i == len(e):
        return f">={e[-1]:g}"
    return f"{e[i - 1]:g}-{e[i]:g}"


def value_to_json(field: FieldSpec, v: Value) -> str | int:
    if isinstance(v, Special):
        return f"[{v.value}]"
    if field.kind == "binned":
        return bin_label(field, v)
    return v


def spec_from_json(d: dict[str, object]) -> EncodingSpec:
    def parse_field(e: dict[str, object]) -> FieldSpec:
        na_rule = e.get("na_rule")
        return FieldSpec(
            block=str(e["block"]),
            name=str(e["name"]),
            kind=str(e["kind"]),
            values=tuple(int(v) for v in e["values"]),  # type: ignore[union-attr]
            bin_edges=tuple(float(v) for v in e["bin_edges"]),  # type: ignore[union-attr]
            transform=str(e["transform"]) if e["transform"] is not None else None,
            missing_codes=tuple(int(c) for c in e["missing_codes"]),  # type: ignore[union-attr]
            na_rule_field=str(na_rule["field"]) if na_rule else None,  # type: ignore[index]
            na_rule_below=int(na_rule["below"]) if na_rule else None,  # type: ignore[index]
            population=str(e["population"]) if e["population"] is not None else None,
        )

    fields = [parse_field(e) for e in d["fields"]]  # type: ignore[union-attr]
    by_block: dict[str, list[FieldSpec]] = {b: [] for b in BLOCKS}
    for f in fields:
        by_block[f.block].append(f)
    caps: dict[str, int] = d["caps"]  # type: ignore[assignment]
    return EncodingSpec(
        hh_fields=tuple(by_block["household"]),
        vehicle_fields=tuple(by_block["vehicle"]),
        person_fields=tuple(by_block["person"]),
        trip_fields=tuple(by_block["trip"]),
        v_max=int(caps["vehicles"]),
        p_max=int(caps["persons"]),
        t_max=int(caps["trips"]),
        cap_policy=str(d["cap_policy"]),
    )


@dataclass(frozen=True)
class Trip:
    values: tuple[Value, ...]


@dataclass(frozen=True)
class Person:
    values: tuple[Value, ...]
    trips: tuple[Trip, ...]


@dataclass(frozen=True)
class Vehicle:
    values: tuple[Value, ...]


@dataclass(frozen=True)
class Household:
    values: tuple[Value, ...]
    vehicles: tuple[Vehicle, ...]
    persons: tuple[Person, ...]


def household_to_json(h: Household, spec: EncodingSpec) -> dict[str, object]:
    def block(
        fields: tuple[FieldSpec, ...], values: tuple[Value, ...]
    ) -> dict[str, object]:
        return {
            f.name: value_to_json(f, v) for f, v in zip(fields, values, strict=True)
        }

    return {
        "household": block(spec.hh_fields, h.values),
        "vehicles": [block(spec.vehicle_fields, v.values) for v in h.vehicles],
        "persons": [
            {
                "person": block(spec.person_fields, p.values),
                "trips": [block(spec.trip_fields, t.values) for t in p.trips],
            }
            for p in h.persons
        ],
    }


def spec_to_json(spec: EncodingSpec, vocab: Vocab) -> dict[str, object]:
    table, n_ids = field_id_table(spec)
    specials = {"pad": vocab.pad_id, "missing": vocab.missing_id, "na": vocab.na_id}
    count_ids = [vocab.count_id(n) for n in range(spec.max_count + 1)]

    def domain(f: FieldSpec) -> tuple[int, ...] | range:
        return range(f.n_values) if f.kind == "binned" else f.values

    fields = [
        {
            "block": f.block,
            "name": f.name,
            "kind": f.kind,
            "values": list(f.values),
            "token_ids": [vocab.field_value_id(f, v) for v in domain(f)],
            "bin_edges": list(f.bin_edges),
            "bin_labels": (
                [bin_label(f, i) for i in range(f.n_values)]
                if f.kind == "binned"
                else []
            ),
            "transform": f.transform,
            "missing_codes": list(f.missing_codes),
            "na_rule": (
                {"field": f.na_rule_field, "below": f.na_rule_below}
                if f.na_rule_below is not None
                else None
            ),
            "population": f.population,
        }
        for f in spec.all_fields()
    ]
    positions = [
        {
            "index": p.index,
            "kind": p.kind,
            "field_key": p.field.key if p.field is not None else None,
            "field_id": int(
                table[(p.kind, p.field.name if p.field is not None else "")]
            ),
            "veh_slot": p.veh_slot,
            "person_slot": p.person_slot,
            "trip_slot": p.trip_slot,
        }
        for p in spec.positions()
    ]
    return {
        "version": 1,
        "length": spec.length,
        "vocab_size": vocab.size,
        "caps": {"vehicles": spec.v_max, "persons": spec.p_max, "trips": spec.t_max},
        "cap_policy": spec.cap_policy,
        "specials": specials,
        "count_ids": count_ids,
        "num_field_ids": n_ids,
        "fields": fields,
        "positions": positions,
    }
