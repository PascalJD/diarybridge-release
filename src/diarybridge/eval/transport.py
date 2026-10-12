"""Travel metrics for canonical diaries, retaining missing generated outcomes."""

from __future__ import annotations

from typing import Any

import numpy as np

from diarybridge.baselines.data_io import Artifacts
from diarybridge.eval.canonicalize import read_counts, structure_mask

MODE_LABELS = (
    "driver",
    "passenger",
    "transit",
    "active",
    "school_bus",
    "taxi_tnc",
    "other",
    "missing",
)
PURPOSE_LABELS = (
    "home",
    "work",
    "school",
    "maintenance",
    "discretionary",
    "other",
    "missing",
)
PERIOD_LABELS = ("night", "am_peak", "midday", "pm_peak", "evening", "missing")
RESOURCE_LABELS = ("zero", "deficit", "sufficient")
EMPLOYMENT_LABELS = ("employed", "not_employed", "na_under16", "missing")


def _decode(tokens: np.ndarray, artifacts: Artifacts, key: str) -> np.ndarray:
    lut = np.full(artifacts.vocab_size + 1, -3, dtype=np.int64)
    field = artifacts.vocab["fields"][key]
    lut[np.asarray(field["ids"], dtype=np.int64)] = np.asarray(field["values"])
    lut[artifacts.missing_id] = -1
    lut[artifacts.na_id] = -2
    return lut[tokens]


def _categories(codes: np.ndarray, groups: tuple[tuple[int, ...], ...]) -> np.ndarray:
    values = np.full(codes.shape, len(groups), dtype=np.int64)
    for index, group in enumerate(groups):
        values[np.isin(codes, group)] = index
    values[codes < 0] = len(groups) + 1
    return values


def _counts(
    households: np.ndarray, categories: np.ndarray, n: int, k: int
) -> np.ndarray:
    return (
        np.bincount(households * k + categories, minlength=n * k)
        .reshape(n, k)
        .astype(float)
    )


def _normalize(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def conditional_tvd(real: np.ndarray, generated: np.ndarray) -> float:
    """Weight context-specific TVDs by real trip counts, including missing outcomes."""
    r = np.asarray(real, dtype=float).sum(axis=0)
    g = np.asarray(generated, dtype=float).sum(axis=0)
    mass = r.sum(axis=-1)
    if mass.sum() == 0:
        return float("nan")
    rp, gp = _normalize(r), _normalize(g)
    tv = 0.5 * np.abs(rp - gp).sum(axis=-1)
    tv = np.where((rp.sum(axis=-1) == 0) != (gp.sum(axis=-1) == 0), 1.0, tv)
    return float(np.sum(mass / mass.sum() * tv))


def _population_arrays(
    tokens: np.ndarray, artifacts: Artifacts
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    a = artifacts
    n = len(tokens)
    counts = read_counts(tokens, a)
    active_persons = np.arange(a.caps["persons"])[None, :] < counts.n_per[:, None]
    license_pos = a.person_pos[:, a.person_keys.index("person.license")]
    licenses = _decode(tokens[:, license_pos], a, "person.license")
    employment_pos = a.person_pos[:, a.person_keys.index("person.employment_status")]
    employment = _decode(tokens[:, employment_pos], a, "person.employment_status")
    licensed = ((licenses == 1) & active_persons).sum(axis=1)
    resources = np.where(counts.n_veh == 0, 0, np.where(counts.n_veh < licensed, 1, 2))
    workers = np.full(employment.shape, 3, dtype=np.int64)
    workers[employment == 0] = 0
    workers[(employment >= 0) & (employment != 0)] = 1
    workers[employment == -2] = 2
    hh, person, trip = np.nonzero(
        np.arange(a.caps["trips"])[None, None, :] < counts.n_trip[:, :, None]
    )

    def field(key: str) -> np.ndarray:
        pos = a.trip_pos[person, trip, a.trip_keys.index(key)]
        return _decode(tokens[hh, pos], a, key)

    mode = field("trip.travel_mode")
    destination = field("trip.d_activity")
    departure = field("trip.departure_time_hhmm")
    mode_group = _categories(mode, ((4,), (5,), (7, 8), (1, 2), (6,), (11, 12)))
    purpose_group = _categories(
        destination,
        ((1,), (2,), (4,), (5, 6, 8, 9, 10, 16), (3, 7, 11, 12, 13, 14, 15)),
    )
    period = np.zeros(departure.shape, dtype=np.int64)
    for index, (low, high) in enumerate(((13, 17), (18, 30), (31, 36)), start=1):
        period[(departure >= low) & (departure <= high)] = index
    period[departure > 36] = 4
    period[departure < 0] = 5
    shape = (len(MODE_LABELS), len(PURPOSE_LABELS), len(PERIOD_LABELS))
    demand = np.ravel_multi_index((mode_group, purpose_group, period), shape)
    arrays = {
        "demand": _counts(hh, demand, n, int(np.prod(shape))),
        "persons_per_hh": counts.n_per,
        "mode_resource": _counts(
            hh,
            resources[hh] * len(MODE_LABELS) + mode_group,
            n,
            len(RESOURCE_LABELS) * len(MODE_LABELS),
        ).reshape(n, len(RESOURCE_LABELS), len(MODE_LABELS)),
        "purpose_employment": _counts(
            hh,
            workers[hh, person] * len(PURPOSE_LABELS) + purpose_group,
            n,
            len(EMPLOYMENT_LABELS) * len(PURPOSE_LABELS),
        ).reshape(n, len(EMPLOYMENT_LABELS), len(PURPOSE_LABELS)),
    }
    active = structure_mask(counts, a)
    active[:, np.r_[a.count_v_pos, a.count_p_pos, a.count_t_pos]] = False
    active_cells = int(active.sum())
    values = {
        "immobile_persons_pct": 100 * float((counts.n_trip[active_persons] == 0).mean())
        if active_persons.any()
        else float("nan"),
        "missing_active_cell_pct": 100
        * float((tokens[active] == a.missing_id).sum() / active_cells)
        if active_cells
        else 0.0,
    }
    driver = mode == 4
    zero_vehicles = counts.n_veh == 0
    driver_household = np.bincount(hh, weights=driver, minlength=n) > 0
    license_trip = licenses[hh, person]
    employment_trip = employment[hh, person]
    work = (destination == 2) & (employment_trip != -1)
    for name, numerator, denominator in (
        (
            "zero_vehicle_hh_driver_pct",
            (driver_household & zero_vehicles).sum(),
            zero_vehicles.sum(),
        ),
        (
            "unlicensed_driver_trip_pct",
            (driver & (license_trip == 2)).sum(),
            (driver & np.isin(license_trip, (1, 2))).sum(),
        ),
        (
            "work_trips_non_employed_pct",
            (work & (employment_trip != 0)).sum(),
            work.sum(),
        ),
    ):
        values[name] = (
            100 * float(numerator / denominator) if denominator else float("nan")
        )
        values[f"{name}_numerator"] = int(numerator)
        values[f"{name}_denominator"] = int(denominator)
    return arrays, values


def population_statistics(
    real_tokens: np.ndarray, generated_tokens: np.ndarray, artifacts: Artifacts
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Score aligned canonical diaries using fixed real person and trip denominators."""
    if real_tokens.shape != generated_tokens.shape or real_tokens.ndim != 2:
        raise ValueError("Real and generated household rows must align")
    real, _ = _population_arrays(real_tokens, artifacts)
    generated, values = _population_arrays(generated_tokens, artifacts)
    arrays = {
        f"real_{key}": value for key, value in real.items() if key != "persons_per_hh"
    }
    arrays.update(
        {
            f"generated_{key}": value
            for key, value in generated.items()
            if key != "persons_per_hh"
        }
    )
    arrays["persons_per_hh"] = real["persons_per_hh"]
    r, g = real["demand"], generated["demand"]
    population = float(real["persons_per_hh"].sum())
    total_real, total_generated = float(r.sum()), float(g.sum())
    values.update(
        {
            "trips_per_person": total_generated / population
            if population
            else float("nan"),
            "trip_volume_error_pct": 100 * (total_generated - total_real) / total_real
            if total_real
            else float("nan"),
            "demand_cell_error_pct": 100
            * float(np.abs(g.sum(0) - r.sum(0)).sum())
            / total_real
            if total_real
            else float("nan"),
            "trip_count_mae_hh": float(np.abs(g.sum(1) - r.sum(1)).mean()),
            "zero_trip_households_pct": 100 * float((g.sum(1) == 0).mean()),
            "mode_given_resources_tvd": conditional_tvd(
                real["mode_resource"], generated["mode_resource"]
            ),
            "purpose_given_employment_tvd": conditional_tvd(
                real["purpose_employment"], generated["purpose_employment"]
            ),
        }
    )
    modes = (
        g.sum(0)
        .reshape(len(MODE_LABELS), len(PURPOSE_LABELS), len(PERIOD_LABELS))
        .sum(axis=(1, 2))
    )
    for name, value in zip(MODE_LABELS, modes, strict=True):
        values[f"{name}_trips_per_1000_persons"] = (
            1000 * float(value) / population if population else float("nan")
        )
    return values, arrays


def paired_recovery_gain(
    without: np.ndarray,
    with_evidence: np.ndarray,
    denominator: np.ndarray,
    *,
    bootstrap: int = 1000,
    seed: int = 314159,
) -> dict[str, float]:
    """Bootstrap paired recovery gains over seeds and household clusters."""
    off, on = np.asarray(without, float), np.asarray(with_evidence, float)
    den = np.asarray(denominator, float)
    if off.shape != on.shape or off.ndim != 2 or off.shape[1] != len(den):
        raise ValueError("Paired seeds/households must align")
    if np.any(off < 0) or np.any(on < 0) or np.any(den < 0):
        raise ValueError("Counts must be nonnegative")
    if den.sum() <= 0:
        return {"gain_pp": float("nan"), "lo_pp": float("nan"), "hi_pp": float("nan")}
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(bootstrap):
        which = rng.integers(off.shape[0], size=off.shape[0])
        hh = rng.multinomial(len(den), np.full(len(den), 1 / len(den)))
        d = float(hh @ den)
        if d > 0:
            gains.append(100 * float(hh @ (on[which] - off[which]).mean(axis=0)) / d)
    lo, hi = np.quantile(gains, [0.025, 0.975])
    return {
        "gain_pp": 100 * float((on - off).mean(axis=0).sum()) / float(den.sum()),
        "lo_pp": float(lo),
        "hi_pp": float(hi),
    }


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(denominator.shape, np.nan, dtype=np.float64)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def score_member_joint_completion(
    generated_tokens: np.ndarray,
    real_tokens: np.ndarray,
    target_person_slots: np.ndarray,
    artifacts: Artifacts,
) -> dict[str, np.ndarray]:
    """Match reciprocal references within one bin, with equal or driver/passenger modes."""
    generated_tokens = np.asarray(generated_tokens)
    real_tokens = np.asarray(real_tokens)
    targets = np.asarray(target_person_slots)
    if (
        generated_tokens.ndim != 2
        or real_tokens.ndim != 2
        or generated_tokens.shape != real_tokens.shape
        or real_tokens.shape[1] != artifacts.length
    ):
        raise ValueError(
            "generated and real tokens must have equal [households, length] shapes"
        )
    n = real_tokens.shape[0]
    if targets.shape != (n,) or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(
            "target_person_slots must be an integer vector with one slot per household"
        )
    real_counts = read_counts(real_tokens, artifacts)
    generated_counts = read_counts(generated_tokens, artifacts)
    if ((targets < 0) | (targets >= real_counts.n_per)).any():
        raise ValueError(
            "each target slot must identify an existing real household member"
        )

    co_key = next(
        (
            f"trip.{field['name']}"
            for field in artifacts.field_spec["fields"]
            if field["block"] == "trip" and field["kind"] == "bitmask"
        ),
        None,
    )
    keys = {
        "mask": co_key,
        "mode": "trip.travel_mode",
        "dep": "trip.departure_time_hhmm",
    }
    if any(key not in artifacts.field_ids for key in keys.values()):
        raise ValueError("co-traveler, departure-time and mode fields are required")

    def decode(tokens: np.ndarray) -> dict[str, np.ndarray]:
        result = {}
        for name, key in keys.items():
            field = artifacts.vocab["fields"][key]
            ids = np.asarray(field["ids"], dtype=np.int64)
            lut = np.full(artifacts.vocab_size + 1, -1, dtype=np.int64)
            lut[ids] = np.arange(len(ids)) if name == "dep" else field["values"]
            grid = tokens[:, artifacts.trip_pos[:, :, artifacts.trip_keys.index(key)]]
            result[name] = lut[np.clip(grid, 0, len(lut) - 1)]
        return result

    real = decode(real_tokens)
    generated = decode(generated_tokens)
    person_cap = artifacts.caps["persons"]
    rows = np.arange(n)
    result = {
        "target_person_slot": targets.copy(),
        "real_n_persons": real_counts.n_per.copy(),
        "real_n_vehicles": real_counts.n_veh.copy(),
        "real_target_trips": real_counts.n_trip[rows, targets].copy(),
        "generated_target_trips": generated_counts.n_trip[rows, targets].copy(),
    }
    count_keys = (
        "incoming_reference_total",
        "incoming_reference_matched",
        "real_incoming_reference_matched",
        "generated_target_references",
        "generated_target_references_matched",
        "real_target_references",
        "real_target_references_matched",
        "generated_target_rule_defined_trips",
        "generated_target_missing_cells",
        "generated_target_cells",
    )
    result.update({key: np.zeros(n, dtype=np.int64) for key in count_keys})

    def match_matrix(
        target: dict[str, np.ndarray], counterpart: dict[str, np.ndarray]
    ) -> np.ndarray:
        td, cd = target["dep"][:, None], counterpart["dep"][None, :]
        matches = (td >= 0) & (cd >= 0) & (np.abs(td - cd) <= 1)
        tm, cm = target["mode"][:, None], counterpart["mode"][None, :]
        modes = (tm == cm) | ((tm == 4) & (cm == 5)) | ((tm == 5) & (cm == 4))
        return matches & (tm >= 0) & (cm >= 0) & modes

    for row, target_slot in enumerate(targets):
        target_slot = int(target_slot)
        ng = int(result["generated_target_trips"][row])
        nr = int(result["real_target_trips"][row])
        gen_target = {
            key: values[row, target_slot, :ng] for key, values in generated.items()
        }
        real_target = {
            key: values[row, target_slot, :nr] for key, values in real.items()
        }
        defined = np.ones(ng, dtype=bool)
        for field in ("mask", "mode", "dep"):
            defined &= gen_target[field] >= 0
        result["generated_target_rule_defined_trips"][row] = int(defined.sum())
        target_cells = generated_tokens[row, artifacts.trip_pos[target_slot, :ng]]
        result["generated_target_cells"][row] = target_cells.size
        result["generated_target_missing_cells"][row] = int(
            (
                (target_cells == artifacts.missing_id)
                | (target_cells == artifacts.pad_id)
            ).sum()
        )
        for prefix, target in (("generated", gen_target), ("real", real_target)):
            masks = target["mask"]
            bits = (masks[:, None] >> np.arange(person_cap)[None, :]) & 1
            result[f"{prefix}_target_references"][row] = int(
                ((masks[:, None] >= 0) & (bits == 1)).sum()
            )
        for other in range(int(real_counts.n_per[row])):
            if other == target_slot:
                continue
            nc = int(real_counts.n_trip[row, other])
            counterpart = {key: values[row, other, :nc] for key, values in real.items()}
            masks = counterpart["mask"]
            incoming = (masks >= 0) & (((masks >> target_slot) & 1) == 1)
            result["incoming_reference_total"][row] += int(incoming.sum())
            for prefix, target in (("generated", gen_target), ("real", real_target)):
                target_masks = target["mask"]
                outgoing = (target_masks >= 0) & (((target_masks >> other) & 1) == 1)
                matches = match_matrix(target, counterpart)
                incoming_matches = matches & outgoing[:, None]
                outgoing_matches = matches & incoming[None, :]
                incoming_key = (
                    "incoming_reference_matched"
                    if prefix == "generated"
                    else "real_incoming_reference_matched"
                )
                result[incoming_key][row] += int(
                    (incoming & incoming_matches.any(axis=0)).sum()
                )
                result[f"{prefix}_target_references_matched"][row] += int(
                    (outgoing & outgoing_matches.any(axis=1)).sum()
                )

    result["incoming_reference_recall"] = _ratio(
        result["incoming_reference_matched"], result["incoming_reference_total"]
    )
    result["generated_reference_precision"] = _ratio(
        result["generated_target_references_matched"],
        result["generated_target_references"],
    )
    result["real_incoming_reference_recall"] = _ratio(
        result["real_incoming_reference_matched"], result["incoming_reference_total"]
    )
    result["real_reference_precision"] = _ratio(
        result["real_target_references_matched"], result["real_target_references"]
    )
    return result
