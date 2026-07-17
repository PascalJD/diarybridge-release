from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from diarybridge.data.load import RawTables
from diarybridge.data.schema import (
    EncodingSpec,
    FieldSpec,
    Household,
    Person,
    Trip,
    Value,
    Vehicle,
    canonical_value,
    hhmm_to_minutes,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LinkStats:
    n_orphan_persons: int
    n_orphan_vehicles: int
    n_orphan_trips: int
    hhsize_disagreements: int
    numvehicle_disagreements: int
    trip_reorder_persons: int
    zero_vehicle_households: int
    zero_trip_persons: int
    over_person_cap: tuple[int, ...]
    over_vehicle_cap: tuple[int, ...]
    over_trip_cap: tuple[int, ...]
    dropped_households: tuple[int, ...]


def assert_no_orphans(tables: RawTables, keys: DictConfig) -> tuple[int, int, int]:
    hh_ids = set(tables.household[keys.household_id])
    person_ids = set(tables.person[keys.person_id])
    orphans = (
        int((~tables.person[keys.household_id].isin(hh_ids)).sum()),
        int((~tables.vehicle[keys.household_id].isin(hh_ids)).sum()),
        int(
            (
                ~tables.trip[keys.household_id].isin(hh_ids)
                | ~tables.trip[keys.person_id].isin(person_ids)
            ).sum()
        ),
    )
    if any(orphans):
        raise RuntimeError(f"orphan rows (persons, vehicles, trips): {orphans}")
    return orphans


def derive_counts(
    tables: RawTables, keys: DictConfig
) -> tuple[pd.Series, pd.Series, pd.Series]:
    hh_index = tables.household[keys.household_id]
    person_index = tables.person[keys.person_id]
    persons_per_hh = (
        tables.person.groupby(keys.household_id).size().reindex(hh_index, fill_value=0)
    )
    vehicles_per_hh = (
        tables.vehicle.groupby(keys.household_id).size().reindex(hh_index, fill_value=0)
    )
    trips_per_person = (
        tables.trip.groupby(keys.person_id).size().reindex(person_index, fill_value=0)
    )
    return persons_per_hh, vehicles_per_hh, trips_per_person


def count_column_disagreements(
    tables: RawTables,
    keys: DictConfig,
    persons_per_hh: pd.Series,
    vehicles_per_hh: pd.Series,
) -> tuple[int, int]:
    hh = tables.household.set_index(keys.household_id)
    n_size = int((hh["hhsize"].reindex(persons_per_hh.index) != persons_per_hh).sum())
    n_veh = int(
        (hh["numvehicle"].reindex(vehicles_per_hh.index) != vehicles_per_hh).sum()
    )
    return n_size, n_veh


def sort_trips(trip: pd.DataFrame, keys: DictConfig) -> tuple[pd.DataFrame, int]:
    minutes = trip[keys.departure_time].map(hhmm_to_minutes)
    ordered = trip.assign(_minutes=minutes).sort_values(
        [keys.person_id, "_minutes", keys.tripno], kind="stable"
    )
    reordered = int(
        ordered.groupby(keys.person_id)[keys.tripno]
        .apply(lambda s: bool((s.diff().dropna() < 0).any()))
        .sum()
    )
    log.info("trip order corrected by departure time for %d persons", reordered)
    return ordered.drop(columns="_minutes"), reordered


def derive_co_travelers(
    trip: pd.DataFrame,
    person: pd.DataFrame,
    keys: DictConfig,
    p_max: int,
    name: str,
    member_prefix: str,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    roster = person.sort_values([keys.household_id, keys.persno])
    slot_by_member = pd.Series(
        roster.groupby(keys.household_id).cumcount().to_numpy(),
        index=pd.MultiIndex.from_frame(roster[[keys.household_id, keys.persno]]),
    )
    member_cols = [f"{member_prefix}{n}" for n in range(1, p_max + 1)]
    missing = (trip[member_cols].to_numpy() < 0).any(axis=1)
    hid = trip[keys.household_id].to_numpy()
    persno = trip[keys.persno].to_numpy()
    mask = np.zeros(len(trip), dtype=np.int64)
    named = 0
    unmatched = 0
    for n, col in enumerate(member_cols, start=1):
        sel = (trip[col].to_numpy() == 1) & (
            persno != n
        )  # self is implied by trip position
        named += int(sel.sum())
        index = pd.MultiIndex.from_arrays([hid[sel], np.full(int(sel.sum()), n)])
        slots = slot_by_member.reindex(index).to_numpy(dtype=np.float64)
        found = ~np.isnan(slots)
        unmatched += int((~found).sum())
        found_slots = slots[found].astype(np.int64)
        if (found_slots >= p_max).any():
            raise AssertionError(f"{col} maps to a roster slot >= {p_max}")
        rows = np.nonzero(sel)[0][found]
        mask[rows] |= 1 << found_slots
    out = trip.copy()
    out[name] = np.where(missing, -9, mask)
    stats: dict[str, int | float] = {
        "named_refs": named,
        "unmatched_refs": unmatched,
        "unmatched_rate": unmatched / named if named else 0.0,
    }
    return out, stats


def _block_values(
    fields: tuple[FieldSpec, ...],
    row: dict[str, object],
    context_age: int | None = None,
) -> tuple[Value, ...]:
    return tuple(canonical_value(f, row[f.name], context_age) for f in fields)


def _context_age(row: dict[str, object], fields: tuple[FieldSpec, ...]) -> int | None:
    rule_fields = {f.na_rule_field for f in fields if f.na_rule_field is not None}
    if not rule_fields:
        return None
    (name,) = rule_fields
    raw = row[name]
    if raw is None or pd.isna(raw):
        return None
    age = int(raw)  # type: ignore[arg-type]
    return age if age >= 0 else None


def build_households(
    tables: RawTables, spec: EncodingSpec, keys: DictConfig
) -> tuple[list[int], list[Household], LinkStats]:
    orphans = assert_no_orphans(tables, keys)
    persons_per_hh, vehicles_per_hh, trips_per_person = derive_counts(tables, keys)
    n_size, n_veh = count_column_disagreements(
        tables, keys, persons_per_hh, vehicles_per_hh
    )
    trips_sorted, reordered = sort_trips(tables.trip, keys)

    persons_by_hh = {
        hid: g.to_dict("records")
        for hid, g in tables.person.sort_values(
            [keys.household_id, keys.persno]
        ).groupby(keys.household_id)
    }
    vehicles_by_hh = {
        hid: g.to_dict("records")
        for hid, g in tables.vehicle.sort_values(
            [keys.household_id, keys.vehnum]
        ).groupby(keys.household_id)
    }
    trips_by_person = {
        pid: g.to_dict("records") for pid, g in trips_sorted.groupby(keys.person_id)
    }

    over_p = tuple(int(h) for h in persons_per_hh[persons_per_hh > spec.p_max].index)
    over_v = tuple(int(h) for h in vehicles_per_hh[vehicles_per_hh > spec.v_max].index)
    over_t_person_ids = set(trips_per_person[trips_per_person > spec.t_max].index)
    person_to_hh = dict(
        zip(
            tables.person[keys.person_id], tables.person[keys.household_id], strict=True
        )
    )
    over_t = tuple(sorted({int(person_to_hh[p]) for p in over_t_person_ids}))
    dropped = tuple(sorted(set(over_p) | set(over_v) | set(over_t)))
    exceeders = set(dropped)

    if spec.cap_policy != "drop":
        raise ValueError(
            f"unsupported cap_policy {spec.cap_policy!r}: only 'drop' is supported"
        )

    ids: list[int] = []
    households: list[Household] = []
    for hh_row in tables.household.sort_values(keys.household_id).to_dict("records"):
        hid = int(hh_row[keys.household_id])
        if hid in exceeders:
            continue
        person_rows = persons_by_hh.get(hid, [])[: spec.p_max]
        vehicle_rows = vehicles_by_hh.get(hid, [])[: spec.v_max]
        persons = tuple(
            Person(
                values=_block_values(
                    spec.person_fields, row, _context_age(row, spec.person_fields)
                ),
                trips=tuple(
                    Trip(values=_block_values(spec.trip_fields, t))
                    for t in trips_by_person.get(row[keys.person_id], [])[: spec.t_max]
                ),
            )
            for row in person_rows
        )
        vehicles = tuple(
            Vehicle(values=_block_values(spec.vehicle_fields, row))
            for row in vehicle_rows
        )
        ids.append(hid)
        households.append(
            Household(
                values=_block_values(spec.hh_fields, hh_row),
                vehicles=vehicles,
                persons=persons,
            )
        )

    log.info("cap policy drop removed %d households: %s", len(dropped), dropped)

    stats = LinkStats(
        n_orphan_persons=orphans[0],
        n_orphan_vehicles=orphans[1],
        n_orphan_trips=orphans[2],
        hhsize_disagreements=n_size,
        numvehicle_disagreements=n_veh,
        trip_reorder_persons=reordered,
        zero_vehicle_households=int((vehicles_per_hh == 0).sum()),
        zero_trip_persons=int((trips_per_person == 0).sum()),
        over_person_cap=over_p,
        over_vehicle_cap=over_v,
        over_trip_cap=over_t,
        dropped_households=dropped,
    )
    return ids, households, stats


def compute_raw_stats(
    tables: RawTables, keys: DictConfig, caps: DictConfig, percentile: int
) -> dict[str, float | int]:
    persons_per_hh, vehicles_per_hh, trips_per_person = derive_counts(tables, keys)
    return {
        "n_household_days": len(tables.household),
        "n_persons": len(tables.person),
        "n_vehicles": len(tables.vehicle),
        "n_trips": len(tables.trip),
        "persons_per_hh_mean": float(persons_per_hh.mean()),
        "persons_per_hh_p99": float(
            np.percentile(persons_per_hh, percentile, method="linear")
        ),
        "vehicles_per_hh_mean": float(vehicles_per_hh.mean()),
        "vehicles_per_hh_p99": float(
            np.percentile(vehicles_per_hh, percentile, method="linear")
        ),
        "trips_per_person_mean": float(trips_per_person.mean()),
        "trips_per_person_p99": float(
            np.percentile(trips_per_person, percentile, method="linear")
        ),
        "hh_over_person_cap": int((persons_per_hh > int(caps.persons)).sum()),
        "hh_over_vehicle_cap": int((vehicles_per_hh > int(caps.vehicles)).sum()),
        "person_days_over_trip_cap": int((trips_per_person > int(caps.trips)).sum()),
    }
