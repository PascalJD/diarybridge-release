from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from diarybridge.data.link import (
    build_households,
    compute_raw_stats,
    derive_co_travelers,
)
from diarybridge.data.load import load_raw
from diarybridge.data.schema import (
    EncodingSpec,
    FieldSpec,
    Household,
    Person,
    Special,
    Trip,
    Value,
    Vehicle,
    build_spec,
    spec_from_json,
    spec_to_json,
)
from diarybridge.data.vocab import (
    Vocab,
    build_vocab,
    load_vocab,
    observe_values,
    save_vocab,
)

ROOT = Path(__file__).resolve().parents[3]

log = logging.getLogger(__name__)


def encode_household(h: Household, spec: EncodingSpec, vocab: Vocab) -> np.ndarray:
    if (
        len(h.vehicles) > spec.v_max
        or len(h.persons) > spec.p_max
        or any(len(p.trips) > spec.t_max for p in h.persons)
    ):
        raise ValueError("household exceeds caps; apply cap_policy before encoding")
    out = np.full(spec.length, vocab.pad_id, dtype=np.int32)
    idx = 0

    def write_block(
        fields: tuple[FieldSpec, ...], values: tuple[Value, ...] | None
    ) -> None:
        nonlocal idx
        for k, f in enumerate(fields):
            if values is not None:
                out[idx] = vocab.field_value_id(f, values[k])
            idx += 1

    write_block(spec.hh_fields, h.values)
    out[idx] = vocab.count_id(len(h.vehicles))
    idx += 1
    for j in range(spec.v_max):
        write_block(
            spec.vehicle_fields, h.vehicles[j].values if j < len(h.vehicles) else None
        )
    out[idx] = vocab.count_id(len(h.persons))
    idx += 1
    for i in range(spec.p_max):
        write_block(
            spec.person_fields, h.persons[i].values if i < len(h.persons) else None
        )
    for i in range(spec.p_max):
        person = h.persons[i] if i < len(h.persons) else None
        out[idx] = vocab.count_id(len(person.trips) if person is not None else 0)
        idx += 1
        for k in range(spec.t_max):
            trip = (
                person.trips[k]
                if person is not None and k < len(person.trips)
                else None
            )
            write_block(spec.trip_fields, trip.values if trip is not None else None)
    if idx != spec.length:
        raise AssertionError(f"encoded {idx} positions, expected {spec.length}")
    return out


def encode_all(
    households: list[Household], spec: EncodingSpec, vocab: Vocab
) -> np.ndarray:
    return np.stack([encode_household(h, spec, vocab) for h in households]).astype(
        np.int32
    )


def _read_count(tokens: np.ndarray, idx: int, cap: int, vocab: Vocab) -> int:
    kind, _, value = vocab.parse(int(tokens[idx]))
    if kind != "count" or not 0 <= int(value) <= cap:  # type: ignore[arg-type]
        raise ValueError(
            f"position {idx}: expected count token 0..{cap}, got {kind}={value}"
        )
    return int(value)  # type: ignore[arg-type]


def _read_field(
    tokens: np.ndarray, idx: int, f: FieldSpec, vocab: Vocab, strict: bool
) -> Value:
    token_id = int(tokens[idx])
    kind, key, value = vocab.parse(token_id)
    if kind == "field" and key == f.key:
        return int(value)  # type: ignore[arg-type]
    # strict mode accepts specials only where the legality mask does
    if kind == "special" and value == "[MISSING]" and (f.missing_codes or not strict):
        return Special.MISSING
    if (
        kind == "special"
        and value == "[NA]"
        and (f.na_rule_below is not None or not strict)
    ):
        return Special.NA
    if strict:
        raise ValueError(
            f"position {idx}: token {vocab.id_to_token[token_id]!r} invalid for {f.key}"
        )
    return Special.MISSING


def decode_household(
    tokens: np.ndarray, spec: EncodingSpec, vocab: Vocab, strict: bool = True
) -> Household:
    if tokens.shape != (spec.length,):
        raise ValueError(f"expected shape ({spec.length},), got {tokens.shape}")
    idx = 0

    def check_pad(n: int) -> None:
        nonlocal idx
        if strict and not (tokens[idx : idx + n] == vocab.pad_id).all():
            raise ValueError(f"positions {idx}..{idx + n - 1}: expected [PAD]")
        idx += n

    def read_block(fields: tuple[FieldSpec, ...]) -> tuple[Value, ...]:
        nonlocal idx
        values = []
        for f in fields:
            values.append(_read_field(tokens, idx, f, vocab, strict))
            idx += 1
        return tuple(values)

    hh_values = read_block(spec.hh_fields)
    n_v = _read_count(tokens, idx, spec.v_max, vocab)
    idx += 1
    vehicles = []
    for j in range(spec.v_max):
        if j < n_v:
            vehicles.append(Vehicle(values=read_block(spec.vehicle_fields)))
        else:
            check_pad(len(spec.vehicle_fields))
    n_p = _read_count(tokens, idx, spec.p_max, vocab)
    idx += 1
    person_values = []
    for i in range(spec.p_max):
        if i < n_p:
            person_values.append(read_block(spec.person_fields))
        else:
            check_pad(len(spec.person_fields))
    persons = []
    for i in range(spec.p_max):
        n_t = _read_count(tokens, idx, spec.t_max, vocab)
        idx += 1
        if i >= n_p and n_t != 0 and strict:
            raise ValueError(f"person slot {i} beyond c_P={n_p} has trip count {n_t}")
        trips = []
        for k in range(spec.t_max):
            if i < n_p and k < n_t:
                trips.append(Trip(values=read_block(spec.trip_fields)))
            else:
                check_pad(len(spec.trip_fields))
        if i < n_p:
            persons.append(Person(values=person_values[i], trips=tuple(trips)))
    return Household(values=hh_values, vehicles=tuple(vehicles), persons=tuple(persons))


def field_token_ids(f: FieldSpec, vocab: Vocab) -> list[int]:
    domain = range(f.n_values) if f.kind == "binned" else f.values
    return [vocab.field_value_id(f, v) for v in domain]


def build_legality_mask(spec: EncodingSpec, vocab: Vocab) -> np.ndarray:
    mask = np.zeros((spec.length, vocab.size), dtype=bool)
    caps = {"count_v": spec.v_max, "count_p": spec.p_max, "count_t": spec.t_max}
    for p in spec.positions():
        if p.kind in caps:
            legal = [vocab.count_id(n) for n in range(caps[p.kind] + 1)]
        else:
            f = p.field
            assert f is not None
            if f.kind == "bitmask":
                assert p.person_slot is not None
                # the position identifies the traveler: masks with the self-bit are illegal
                legal = [
                    vocab.field_value_id(f, v)
                    for v in f.values
                    if not (v >> p.person_slot) & 1
                ]
            else:
                legal = field_token_ids(f, vocab)
            if f.missing_codes:
                legal.append(vocab.missing_id)
            if f.na_rule_below is not None:
                legal.append(vocab.na_id)
            if p.kind != "hh_field":
                legal.append(vocab.pad_id)
        mask[p.index, legal] = True
    return mask


def make_splits(n: int, ratios: dict[str, float], seed: int) -> dict[str, list[int]]:
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["val"] * n))
    return {
        "train": sorted(int(i) for i in perm[:n_train]),
        "val": sorted(int(i) for i in perm[n_train : n_train + n_val]),
        "test": sorted(int(i) for i in perm[n_train + n_val :]),
    }


@dataclass(frozen=True)
class Artifacts:
    encoded: np.ndarray
    legality_mask: np.ndarray
    vocab: Vocab
    spec: EncodingSpec
    field_spec: dict[str, object]
    splits: dict[str, object]


def write_artifacts(
    processed_dir: Path,
    encoded: np.ndarray,
    legality_mask: np.ndarray,
    vocab: Vocab,
    spec: EncodingSpec,
    household_ids: list[int],
    splits: dict[str, list[int]],
    stats: dict[str, object],
    seed: int,
    ratios: dict[str, float],
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.save(processed_dir / "encoded.npy", encoded)
    np.save(processed_dir / "legality_mask.npy", legality_mask)
    save_vocab(vocab, spec, processed_dir / "vocab.json")
    (processed_dir / "field_spec.json").write_text(
        json.dumps(spec_to_json(spec, vocab), indent=1)
    )
    (processed_dir / "splits.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "ratios": ratios,
                "n": len(household_ids),
                "household_ids": household_ids,
                **splits,
            },
            indent=1,
        )
    )
    (processed_dir / "stats_report.json").write_text(json.dumps(stats, indent=1))


def load_artifacts(processed_dir: Path) -> Artifacts:
    if not (processed_dir / "encoded.npy").exists():
        raise FileNotFoundError(
            f"no artifacts in {processed_dir}; run `python -m diarybridge.data.encode` first"
        )
    field_spec = json.loads((processed_dir / "field_spec.json").read_text())
    return Artifacts(
        encoded=np.load(processed_dir / "encoded.npy"),
        legality_mask=np.load(processed_dir / "legality_mask.npy"),
        vocab=load_vocab(processed_dir / "vocab.json"),
        spec=spec_from_json(field_spec),
        field_spec=field_spec,
        splits=json.loads((processed_dir / "splits.json").read_text()),
    )


def missing_na_counts(
    encoded: np.ndarray, spec: EncodingSpec, vocab: Vocab
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for f in spec.all_fields():
        cols = [
            p.index
            for p in spec.positions()
            if p.field is not None and p.field.key == f.key
        ]
        block = encoded[:, cols]
        out[f.key] = {
            "missing": int((block == vocab.missing_id).sum()),
            "na": int((block == vocab.na_id).sum()),
        }
    return out


def run_pipeline(cfg: DictConfig) -> None:
    tables = load_raw(cfg.data, ROOT)
    # before derive_co_travelers mutates the tables; must describe the raw export
    raw_shapes = {b: list(df.shape) for b, df in tables.by_block().items()}
    features_cfg = cfg.features
    bitmask_features = [f for f in features_cfg.trip if str(f["kind"]) == "bitmask"]
    if len(bitmask_features) > 1:
        raise ValueError("at most one bitmask trip feature is supported")
    co_stats: dict[str, int | float] = {}
    if bitmask_features:
        trip, co_stats = derive_co_travelers(
            tables.trip,
            tables.person,
            cfg.data.columns,
            int(cfg.data.caps.persons),
            str(bitmask_features[0]["name"]),
            str(cfg.data.columns.co_member_prefix),
        )
        tables = dataclasses.replace(tables, trip=trip)
    observed = observe_values(tables.by_block(), features_cfg)
    spec = build_spec(features_cfg, cfg.data, observed)
    vocab = build_vocab(spec)
    legality_mask = build_legality_mask(spec, vocab)
    household_ids, households, link_stats = build_households(
        tables, spec, cfg.data.columns
    )
    encoded = encode_all(households, spec, vocab)

    rows_legal = legality_mask[np.arange(spec.length)[None, :], encoded].all()
    if not rows_legal:
        raise AssertionError("encoded token illegal at its position")
    if (encoded == vocab.mask_id).any():
        raise AssertionError("[MASK] appeared in encodings")

    ratios = {k: float(v) for k, v in cfg.data.split_ratios.items()}
    splits = make_splits(len(households), ratios, int(cfg.seed))
    stats: dict[str, object] = {
        "raw_shapes": raw_shapes,
        "raw_stats": compute_raw_stats(
            tables, cfg.data.columns, cfg.data.caps, int(cfg.data.percentile)
        ),
        "link": dataclasses.asdict(link_stats),
        "encoded": {
            "n": int(encoded.shape[0]),
            "length": int(encoded.shape[1]),
            "vocab_size": vocab.size,
            "mask_id": vocab.mask_id,
        },
        "missing_na_counts": missing_na_counts(encoded, spec, vocab),
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }
    if bitmask_features:
        co_field = next(f for f in spec.trip_fields if f.kind == "bitmask")
        stats["co_traveler_unmatched_rate"] = co_stats["unmatched_rate"]
        stats["co_traveler_named_refs"] = co_stats["named_refs"]
        stats["co_traveler_unmatched_refs"] = co_stats["unmatched_refs"]
        stats["co_traveler_observed_combinations"] = len(co_field.values)
    write_artifacts(
        ROOT / str(cfg.data.processed_dir),
        encoded,
        legality_mask,
        vocab,
        spec,
        household_ids,
        splits,
        stats,
        int(cfg.seed),
        ratios,
    )
    log.info(
        "wrote %d households (L=%d, V=%d) to %s",
        encoded.shape[0],
        encoded.shape[1],
        vocab.size,
        cfg.data.processed_dir,
    )


@hydra.main(config_path=str(ROOT / "configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
