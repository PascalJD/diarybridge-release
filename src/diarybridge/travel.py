from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from diarybridge.baselines.data_io import Artifacts, write_samples
from diarybridge.eval.canonicalize import canonicalize, read_counts, structure_mask

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("context", "members", "demand")
METHODS = ("donor", "bn", "ar", "md4_count_first", "md4_joint")
CONDITIONS = ("other_members_observed", "all_trips_masked")
LABELS = {
    "donor": "Diary donor",
    "bn": "BN",
    "ar": "AR",
    "md4_count_first": "DiaryBridge\ncount-first",
    "md4_joint": "DiaryBridge\njoint",
}
log = logging.getLogger(__name__)


def _hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(value), indent=2, allow_nan=False) + "\n")


def _data_hash(artifacts: Artifacts) -> str:
    return _json_hash(
        {
            "tokens": _hash(artifacts.tokens),
            "legality": _hash(artifacts.legality),
            "vocab": artifacts.vocab,
            "field_spec": artifacts.field_spec,
            "splits": artifacts.splits,
        }
    )


def _population_mask(
    experiment: str, rows: np.ndarray, artifacts: Artifacts
) -> np.ndarray:
    observed = np.ones(rows.shape, dtype=bool)
    positions = artifacts.trip_pos.reshape(-1)
    if experiment == "demand":
        observed[:, positions] = False
        observed[:, artifacts.count_t_pos] = False
    elif experiment == "context":
        active = structure_mask(read_counts(rows, artifacts), artifacts)
        observed[:, positions] = ~active[:, positions]
    else:
        raise ValueError(f"Unknown population experiment: {experiment}")
    return observed


def _member_cohort(
    artifacts: Artifacts, split: str, selection_seed: int, limit: int | None
) -> dict[str, np.ndarray]:
    all_rows = artifacts.split_tokens(split).astype(np.int32)
    n_persons = all_rows[:, artifacts.count_p_pos] - artifacts.count_base
    n_trips = all_rows[:, artifacts.count_t_pos] - artifacts.count_base
    active = np.arange(artifacts.caps["persons"])[None, :] < n_persons[:, None]
    travelers = active & (n_trips > 0)
    eligible = np.flatnonzero((n_persons >= 2) & travelers.any(axis=1))
    rng = np.random.default_rng(selection_seed)
    targets = np.asarray(
        [rng.choice(np.flatnonzero(travelers[index])) for index in eligible],
        dtype=np.int64,
    )
    indices = eligible[:limit]
    targets = targets[: len(indices)]
    rows = all_rows[indices]
    all_mask = np.ones(rows.shape, dtype=bool)
    target_mask = np.ones(rows.shape, dtype=bool)
    for row, (index, target) in enumerate(zip(indices, targets, strict=True)):
        for person in range(n_persons[index]):
            positions = artifacts.trip_pos[person, : n_trips[index, person]].reshape(-1)
            all_mask[row, positions] = False
            if person == target:
                target_mask[row, positions] = False
    order = artifacts.split_indices(split)[indices]
    return {
        "rows": rows,
        "split_row_indices": indices,
        "household_index_order": order,
        "household_ids": np.asarray(artifacts.splits["household_ids"])[order],
        "target_slots": targets,
        "observed_other_members_observed": target_mask,
        "observed_all_trips_masked": all_mask,
    }


def _cohort_info(
    cohort: dict[str, np.ndarray],
    split: str,
    selection_seed: int,
    limit: int | None,
    data_hash: str,
) -> dict[str, Any]:
    return {
        "split": split,
        "selection_seed": selection_seed,
        "limit": limit,
        "data_sha256": data_hash,
        "n": len(cohort["rows"]),
        "arrays": {key: _hash(value) for key, value in cohort.items()},
    }


def _check_cohort(path: Path, expected: dict[str, np.ndarray]) -> None:
    with np.load(path) as stored:
        if set(stored.files) != set(expected) or any(
            not np.array_equal(stored[key], value) for key, value in expected.items()
        ):
            raise ValueError(
                f"Member cohort differs; use a separate --out directory: {path}"
            )


def _save_cohort(
    out: Path, cohort: dict[str, np.ndarray], info: dict[str, Any]
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cohort.npz"
    metadata = out / "cohort.json"
    if path.exists():
        _check_cohort(path, cohort)
    if metadata.exists() and json.loads(metadata.read_text()) != info:
        raise ValueError(
            f"Member cohort settings differ; use a separate --out directory: {out}"
        )
    if not path.exists():
        import os

        temporary = out / f"cohort.{os.getpid()}.npz"
        np.savez_compressed(temporary, **cohort)
        temporary.replace(path)
    _write_json(metadata, info)


def _compose(model: str) -> Any:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name="config", overrides=[f"model={model}"])


def _checkpoint(template: str, seed: int, neural: bool) -> tuple[Path, dict[str, Any]]:
    root = Path(template.format(seed=seed)).expanduser().resolve()
    if neural:
        if (root / "best").is_dir():
            root = root / "best"
        steps = (
            sorted(
                int(path.name)
                for path in root.iterdir()
                if path.is_dir() and path.name.isdigit()
            )
            if root.is_dir()
            else []
        )
        if not steps:
            raise FileNotFoundError(
                f"No best checkpoint at {root}; train the model first"
            )
        selected = root / str(steps[-1])
    else:
        selected = root
    files = sorted(path for path in selected.rglob("*") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No checkpoint files at {selected}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(selected)).encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return root, {
        "path": str(selected),
        "sha256": digest.hexdigest(),
        "use_ema": neural,
    }


def _method_info(
    args: argparse.Namespace, wanted: list[str], seed: int
) -> dict[str, Any]:
    from omegaconf import OmegaConf

    info = {}
    for name in wanted:
        if name == "donor":
            info[name] = {"fit_split": "train", "neighbors": 10}
            continue
        neural = name != "bn"
        template = (
            args.diarybridge_root
            if name.startswith("md4")
            else getattr(args, f"{name}_root")
        )
        if name == "md4_joint" and "md4_count_first" in info:
            info[name] = dict(info["md4_count_first"])
            continue
        root, checkpoint = _checkpoint(template, seed, neural)
        info[name] = {"root": str(root), "checkpoint": checkpoint}
        if neural:
            cfg = _compose("selected" if name.startswith("md4") else "ar")
            info[name]["model"] = OmegaConf.to_container(cfg.model, resolve=True)
            info[name]["grid"] = str(cfg.sampling.grid)
    return info


def _build_methods(
    args: argparse.Namespace,
    artifacts: Artifacts,
    rows: np.ndarray,
    wanted: list[str],
    info: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    from diarybridge.baselines.donor import HouseholdDiaryDonor
    from diarybridge.eval.completion import (
        _restore,
        make_ar_method,
        make_bn_method,
        make_diarybridge_method,
    )
    from diarybridge.model.ar import build_ar_model
    from diarybridge.model.md4 import build_model
    from diarybridge.model.sampling import StructureSpec

    struct = StructureSpec.from_field_spec(artifacts.field_spec)
    methods = {}
    if any(name.startswith("md4") for name in wanted):
        cfg = _compose("selected")
        model = build_model(
            cfg.model,
            artifacts.vocab_size,
            struct.seq_len,
            artifacts.legality,
            struct.field_ids,
            struct.num_field_ids,
            sampling_grid_type=str(cfg.sampling.grid),
        )
        name = next(name for name in wanted if name.startswith("md4"))
        params = _restore(model, Path(info[name]["root"]), rows[:2], True)
        for name in ("md4_count_first", "md4_joint"):
            if name in wanted:
                methods[name] = make_diarybridge_method(
                    model,
                    params,
                    struct,
                    args.num_steps,
                    args.phase1_steps,
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                    mode=name.split("_", 1)[1],
                    suppress_missing=True,
                    missing_token=artifacts.missing_id,
                )
    if "ar" in wanted:
        cfg = _compose("ar")
        model = build_ar_model(
            cfg.model,
            artifacts.vocab_size,
            struct.seq_len,
            artifacts.legality,
            struct.field_ids,
            struct.num_field_ids,
        )
        params = _restore(model, Path(info["ar"]["root"]), rows[:2], True)
        methods["ar"] = make_ar_method(
            model,
            params,
            struct,
            artifacts.missing_id,
            batch_size=args.batch_size,
            temperature=args.temperature,
            suppress_missing=True,
        )
    if "bn" in wanted:
        from diarybridge.baselines.bn import BNSynthesizer

        synth = BNSynthesizer()
        synth.load(Path(info["bn"]["root"]))
        if synth.split != "train" or synth.fit_info.get("n_train") != len(
            artifacts.split_tokens("train")
        ):
            raise ValueError(
                "BN checkpoint must be fitted on the supplied training split"
            )
        methods["bn"] = make_bn_method(synth, decode_mode=False)
    if "donor" in wanted:
        donor = HouseholdDiaryDonor(artifacts)
        donor.fit()
        methods["donor"] = donor
    return methods, struct


def _selected(args: argparse.Namespace) -> dict[str, list[str]]:
    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    requested = args.methods.split(",") if args.methods else list(METHODS)
    if (
        not requested
        or len(set(requested)) != len(requested)
        or not set(requested) <= set(METHODS)
    ):
        raise ValueError(
            f"--methods must contain distinct names from {','.join(METHODS)}"
        )
    selected = {
        experiment: [
            name for name in requested if experiment != "members" or name != "md4_joint"
        ]
        for experiment in experiments
    }
    if args.experiment == "members" and "md4_joint" in requested and args.methods:
        raise ValueError("The member experiment supports donor,bn,ar,md4_count_first")
    return {experiment: names for experiment, names in selected.items() if names}


def _run_path(
    out: Path, experiment: str, seed: int, method: str, condition: str
) -> Path:
    base = out / experiment / f"s{seed}"
    return base / condition / method if experiment == "members" else base / method


def _run_design(
    experiment: str,
    rows: np.ndarray,
    indices: np.ndarray,
    observed: np.ndarray,
    split: str,
    condition: str,
    data_hash: str,
    seed: int,
    method: str,
) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "experiment": experiment,
        "condition": condition,
        "method": method,
        "seed": seed,
        "split": split,
        "n": len(rows),
        "household_index_order": indices.tolist(),
        "data_sha256": data_hash,
        "sha256_rows": _hash(rows),
        "sha256_mask": _hash(observed),
    }


def _checked_sample(
    path: Path,
    rows: np.ndarray,
    observed: np.ndarray,
    artifacts: Artifacts,
    design: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.load(path / "samples.npy")
    metadata = json.loads((path / "meta.json").read_text())
    for key, value in design.items():
        if metadata.get(key) != value:
            raise ValueError(f"{key} differs from the requested experiment at {path}")
    if raw.shape != rows.shape or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"Invalid sample shape or dtype at {path}")
    if metadata.get("sha256_samples") != _hash(raw):
        raise ValueError(f"Sample checksum differs at {path}")
    if not np.array_equal(raw[observed], rows[observed]):
        raise ValueError(f"Observed fields changed at {path}")
    if np.any(raw == artifacts.vocab_size):
        raise ValueError(f"Unfilled MASK tokens at {path}")
    canonical, repair = canonicalize(raw, artifacts)
    if not np.array_equal(canonical[observed], rows[observed]):
        raise ValueError(f"Canonicalization changed observed fields at {path}")
    return canonical, repair


def _check_settings(
    path: Path,
    method: str,
    seed: int,
    signatures: dict[str, Any],
    checkpoints: dict[tuple[str, int], Any],
) -> None:
    metadata = json.loads((path / "meta.json").read_text())
    settings = metadata["settings"]
    model = settings["model"]
    signature = {key: value for key, value in settings.items() if key != "model"}
    signature["model"] = {
        key: value for key, value in model.items() if key not in ("root", "checkpoint")
    }
    if method in signatures and signatures[method] != signature:
        raise ValueError(f"Sampling settings differ between runs for {method}: {path}")
    signatures[method] = signature
    key = method, seed
    checkpoint = model.get("checkpoint")
    if key in checkpoints and checkpoints[key] != checkpoint:
        raise ValueError(
            f"Paired arms use different checkpoints for {method}, seed {seed}: {path}"
        )
    checkpoints[key] = checkpoint


def generate(args: argparse.Namespace, artifacts: Artifacts, data_hash: str) -> None:
    from diarybridge.model.sampling import count_pad_violations

    selected = _selected(args)
    out = Path(args.out)
    population = artifacts.split_tokens(args.split).astype(np.int32)[: args.n]
    indices = artifacts.split_indices(args.split)[: len(population)]
    if not len(population):
        raise ValueError("The selected population is empty")
    tasks = []
    for experiment, names in selected.items():
        if experiment == "members":
            cohort = _member_cohort(artifacts, args.split, args.selection_seed, args.n)
            if not len(cohort["rows"]):
                raise ValueError("No eligible households for member recovery")
            info = _cohort_info(
                cohort, args.split, args.selection_seed, args.n, data_hash
            )
            _save_cohort(out / "members", cohort, info)
            for condition in CONDITIONS:
                tasks.append(
                    (
                        experiment,
                        condition,
                        cohort["rows"],
                        cohort["household_index_order"],
                        cohort[f"observed_{condition}"],
                        names,
                    )
                )
        else:
            condition = (
                "trips_given_counts" if experiment == "context" else "trips_full"
            )
            tasks.append(
                (
                    experiment,
                    condition,
                    population,
                    indices,
                    _population_mask(experiment, population, artifacts),
                    names,
                )
            )
    wanted = list(dict.fromkeys(name for names in selected.values() for name in names))
    for seed in args.seeds:
        method_info = _method_info(args, wanted, seed)
        pending = []
        for experiment, condition, rows, order, observed, names in tasks:
            for name in names:
                path = _run_path(out, experiment, seed, name, condition)
                design = _run_design(
                    experiment,
                    rows,
                    order,
                    observed,
                    args.split,
                    condition,
                    data_hash,
                    seed,
                    name,
                )
                settings = {
                    "num_steps": args.num_steps,
                    "phase1_steps": args.phase1_steps,
                    "batch_size": args.batch_size,
                    "temperature": args.temperature,
                    "suppress_missing": name.startswith("md4") or name == "ar",
                    "model": method_info[name],
                }
                if experiment == "members":
                    settings["selection_seed"] = args.selection_seed
                    design["target_slots"] = cohort["target_slots"].tolist()
                exists = (path / "samples.npy").exists() or (
                    path / "meta.json"
                ).exists()
                if exists and not args.force:
                    _checked_sample(
                        path,
                        rows,
                        observed,
                        artifacts,
                        {**design, "settings": settings},
                    )
                    log.info("Reuse %s", path)
                else:
                    pending.append((path, rows, observed, name, design, settings))
        if not pending:
            continue
        needed = list(dict.fromkeys(item[3] for item in pending))
        methods, struct = _build_methods(
            args, artifacts, population, needed, method_info
        )
        for path, rows, observed, name, design, settings in pending:
            started = time.perf_counter()
            tokens = methods[name].complete(rows, observed, seed).astype(np.int32)
            elapsed = time.perf_counter() - started
            if tokens.shape != rows.shape or not np.array_equal(
                tokens[observed], rows[observed]
            ):
                raise RuntimeError(
                    f"Completion changed observed fields or shape: {path}"
                )
            if np.any(tokens == artifacts.vocab_size):
                raise RuntimeError(f"Completion left MASK tokens: {path}")
            violation = float(np.asarray(count_pad_violations(struct, tokens)).mean())
            if name != "md4_joint" and violation != 0:
                raise RuntimeError(f"Completion has count/PAD violations: {path}")
            metadata = {
                **design,
                "settings": settings,
                "sha256_samples": _hash(tokens),
                "observed_preserved": True,
                "count_pad_violation_rate": violation,
                "sample_seconds": elapsed,
            }
            if name == "donor":
                metadata["fit_info"] = methods[name].fit_info
                metadata["diagnostics"] = methods[name].last_diagnostics
            write_samples(path, tokens, metadata)
            log.info("Generated %s: %d households in %.1fs", path, len(rows), elapsed)
        del methods


def _aggregate(records: list[dict[str, Any]], groups: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    metrics = [
        key
        for key in frame.select_dtypes(include=[np.number]).columns
        if key not in {"seed", *groups}
    ]
    result = []
    for key, part in frame.groupby(groups, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, key, strict=True))
        row["n_seeds"] = int(part.seed.nunique())
        for metric in metrics:
            row[metric] = part[metric].mean()
            row[f"{metric}_sd"] = part[metric].std(ddof=1) if len(part) > 1 else 0.0
        result.append(row)
    return pd.DataFrame(result)


def _population_reference(
    path: Path, artifacts: Artifacts
) -> tuple[np.ndarray, np.ndarray, str]:
    metadata = json.loads((path / "meta.json").read_text())
    split = metadata["split"]
    if split not in ("val", "test"):
        raise ValueError(f"Invalid reference split at {path}")
    order = np.asarray(metadata["household_index_order"], dtype=np.int64)
    if not len(order) or not np.array_equal(
        order, artifacts.split_indices(split)[: len(order)]
    ):
        raise ValueError(f"Household order does not match the selected split at {path}")
    return artifacts.tokens[order].astype(np.int32), order, split


def _score_population(
    args: argparse.Namespace,
    artifacts: Artifacts,
    data_hash: str,
    experiment: str,
    methods: list[str],
) -> None:
    from diarybridge.eval.transport import population_statistics

    out = Path(args.out)
    results = out / "results"
    condition = "trips_given_counts" if experiment == "context" else "trips_full"
    first = _run_path(out, experiment, args.seeds[0], methods[0], condition)
    rows, order, split = _population_reference(first, artifacts)
    observed = _population_mask(experiment, rows, artifacts)
    reference, _ = population_statistics(rows, rows, artifacts)
    records = []
    signatures, checkpoints = {}, {}
    for method in methods:
        for seed in args.seeds:
            path = _run_path(out, experiment, seed, method, condition)
            _check_settings(path, method, seed, signatures, checkpoints)
            design = _run_design(
                experiment,
                rows,
                order,
                observed,
                split,
                condition,
                data_hash,
                seed,
                method,
            )
            tokens, repair = _checked_sample(path, rows, observed, artifacts, design)
            values, arrays = population_statistics(rows, tokens, artifacts)
            if experiment == "context":
                for key in ("mode_resource", "purpose_employment"):
                    if not np.array_equal(
                        arrays[f"generated_{key}"].sum(-1),
                        arrays[f"real_{key}"].sum(-1),
                    ):
                        raise ValueError(f"Observed trip totals changed at {path}")
            values["repaired_households_pct"] = (
                100 * repair["rows_repaired"] / len(rows)
            )
            values["repair_cell_pct"] = 100 * repair["cell_change_rate"]
            records.append({"method": method, "seed": seed, **values})
    summary = _aggregate(records, ["method"])
    real = {
        "method": "real",
        "n_seeds": 1,
        **reference,
        "repaired_households_pct": 0.0,
        "repair_cell_pct": 0.0,
    }
    real.update({f"{key}_sd": 0.0 for key in real if key not in ("method", "n_seeds")})
    summary = pd.concat([pd.DataFrame([real]), summary], ignore_index=True)
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(results / f"{experiment}_by_seed.csv", index=False)
    summary.to_csv(results / f"{experiment}_summary.csv", index=False)
    _write_json(
        results / f"{experiment}_reference.json",
        {
            "split": split,
            "households": len(rows),
            "data_sha256": data_hash,
            "real_values": reference,
        },
    )
    log.info("Scored %s: %d runs", experiment, len(records))


def _plot_members(summary: pd.DataFrame, reference: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = summary.method.drop_duplicates().tolist()
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(max(5, 2 * len(methods)), 3.8))
    for offset, condition, color, label in (
        (-0.18, "all_trips_masked", "#a8b5c2", "Without peer trips"),
        (0.18, "other_members_observed", "#176b87", "With peer trips"),
    ):
        part = (
            summary[summary.condition == condition].set_index("method").reindex(methods)
        )
        ax.bar(
            x + offset, part.incoming_recovery_pct, width=0.34, color=color, label=label
        )
        ax.errorbar(
            x + offset,
            part.incoming_recovery_pct,
            yerr=part.incoming_recovery_pct_sd,
            fmt="none",
            color="#253342",
            capsize=3,
            linewidth=1,
        )
    if np.isfinite(reference):
        ax.axhline(
            reference,
            color="#6b7280",
            linestyle="--",
            linewidth=1,
            label=f"Real diary replay ({reference:.1f}%)",
        )
    ax.set(
        xticks=x,
        xticklabels=[LABELS[name] for name in methods],
        ylabel="Real incoming references recovered (%)",
        ylim=(0, 105),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.94))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _score_members(
    args: argparse.Namespace,
    artifacts: Artifacts,
    data_hash: str,
    methods: list[str],
) -> None:
    from diarybridge.eval.transport import (
        paired_recovery_gain,
        score_member_joint_completion,
    )

    out = Path(args.out)
    results = out / "results"
    info = json.loads((out / "members/cohort.json").read_text())
    cohort = _member_cohort(
        artifacts, info["split"], info["selection_seed"], info["limit"]
    )
    expected = _cohort_info(
        cohort, info["split"], info["selection_seed"], info["limit"], data_hash
    )
    if info != expected:
        raise ValueError(
            "Member cohort metadata does not match the supplied processed data"
        )
    _check_cohort(out / "members/cohort.npz", cohort)
    rows, targets = cohort["rows"], cohort["target_slots"]
    replay = score_member_joint_completion(rows, rows, targets, artifacts)
    records, details = [], {}
    signatures, checkpoints = {}, {}
    for method in methods:
        for condition in CONDITIONS:
            observed = cohort[f"observed_{condition}"]
            for seed in args.seeds:
                path = _run_path(out, "members", seed, method, condition)
                _check_settings(path, method, seed, signatures, checkpoints)
                design = _run_design(
                    "members",
                    rows,
                    cohort["household_index_order"],
                    observed,
                    info["split"],
                    condition,
                    data_hash,
                    seed,
                    method,
                )
                design["target_slots"] = targets.tolist()
                tokens, repair = _checked_sample(
                    path, rows, observed, artifacts, design
                )
                if repair["rows_repaired"]:
                    raise ValueError(
                        f"Member completion requires canonicalization repairs: {path}"
                    )
                detail = score_member_joint_completion(tokens, rows, targets, artifacts)
                details[(method, condition, seed)] = detail
                sums = {
                    key: int(detail[key].sum())
                    for key in (
                        "incoming_reference_total",
                        "incoming_reference_matched",
                        "generated_target_references",
                        "generated_target_references_matched",
                        "generated_target_missing_cells",
                        "generated_target_cells",
                    )
                }
                incoming, claims, cells = (
                    sums["incoming_reference_total"],
                    sums["generated_target_references"],
                    sums["generated_target_cells"],
                )
                records.append(
                    {
                        "method": method,
                        "condition": condition,
                        "seed": seed,
                        "n_households": len(rows),
                        **sums,
                        "incoming_recovery_pct": 100
                        * sums["incoming_reference_matched"]
                        / incoming
                        if incoming
                        else np.nan,
                        "claimed_reference_precision_pct": 100
                        * sums["generated_target_references_matched"]
                        / claims
                        if claims
                        else np.nan,
                        "target_missing_cell_pct": 100
                        * sums["generated_target_missing_cells"]
                        / cells
                        if cells
                        else np.nan,
                        "repaired_households_pct": 100
                        * repair["rows_repaired"]
                        / len(rows),
                    }
                )
    summary = _aggregate(records, ["method", "condition"])
    gains = []
    for method in methods:
        off, on = [
            np.stack(
                [
                    details[(method, condition, seed)]["incoming_reference_matched"]
                    for seed in args.seeds
                ]
            )
            for condition in ("all_trips_masked", "other_members_observed")
        ]
        gains.append(
            {
                "method": method,
                "n_seeds": len(args.seeds),
                **paired_recovery_gain(off, on, replay["incoming_reference_total"]),
            }
        )
    incoming = int(replay["incoming_reference_total"].sum())
    supported = int(replay["real_incoming_reference_matched"].sum())
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(results / "member_by_seed.csv", index=False)
    summary.to_csv(results / "member_summary.csv", index=False)
    pd.DataFrame(gains).to_csv(results / "member_paired_gain.csv", index=False)
    _write_json(
        results / "member_reference.json",
        {
            "households": len(rows),
            "incoming_references": incoming,
            "incoming_supported_real": supported,
            "households_with_incoming": int(
                (replay["incoming_reference_total"] > 0).sum()
            ),
        },
    )
    _plot_members(
        summary,
        100 * supported / incoming if incoming else np.nan,
        results / "member_evidence",
    )
    log.info("Scored members: %d runs", len(records))


def score(args: argparse.Namespace, artifacts: Artifacts, data_hash: str) -> None:
    selected = _selected(args)
    missing = []
    for experiment, methods in selected.items():
        conditions = CONDITIONS if experiment == "members" else ("",)
        for condition in conditions:
            for method in methods:
                for seed in args.seeds:
                    path = _run_path(
                        Path(args.out), experiment, seed, method, condition
                    )
                    if (
                        not (path / "samples.npy").is_file()
                        or not (path / "meta.json").is_file()
                    ):
                        missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Missing requested runs; generate them first:\n" + "\n".join(missing)
        )
    for experiment, methods in selected.items():
        if experiment == "members":
            _score_members(args, artifacts, data_hash, methods)
        else:
            _score_population(args, artifacts, data_hash, experiment, methods)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and score the manuscript's three travel experiments."
    )
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("generate", "score"):
        stage = stages.add_parser(name)
        stage.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
        stage.add_argument("--processed", default="data/processed/bmc_drop_t30")
        stage.add_argument("--out", default="outputs/travel")
        stage.add_argument(
            "--seeds", default="0,1,2,3,4", help="Comma-separated model/sampler seeds"
        )
        stage.add_argument(
            "--methods", help="Comma-separated names: " + ",".join(METHODS)
        )
        if name == "generate":
            stage.add_argument(
                "--diarybridge-root", default="outputs/finals/seed{seed}"
            )
            stage.add_argument("--ar-root", default="outputs/finals_ar/seed{seed}")
            stage.add_argument(
                "--bn-root", default="outputs/baseline_finals/seed{seed}/baselines/bn"
            )
            stage.add_argument("--split", choices=("val", "test"), default="test")
            stage.add_argument(
                "--n",
                type=int,
                help="Limit households; member targets are selected before limiting",
            )
            stage.add_argument("--num-steps", type=int, default=512)
            stage.add_argument("--phase1-steps", type=int, default=64)
            stage.add_argument("--batch-size", type=int, default=205)
            stage.add_argument("--temperature", type=float, default=1.0)
            stage.add_argument("--selection-seed", type=int, default=271828)
            stage.add_argument(
                "--force", action="store_true", help="Regenerate existing samples"
            )
    args = parser.parse_args(argv)
    try:
        args.seeds = [int(seed) for seed in args.seeds.split(",")]
        if (
            not args.seeds
            or len(set(args.seeds)) != len(args.seeds)
            or min(args.seeds) < 0
        ):
            raise ValueError("--seeds must contain distinct nonnegative integers")
        _selected(args)
        if args.stage == "generate":
            for key in ("n", "num_steps", "phase1_steps", "batch_size"):
                value = getattr(args, key)
                if value is not None and value <= 0:
                    raise ValueError(f"--{key.replace('_', '-')} must be positive")
            if (
                not np.isfinite(args.temperature)
                or args.temperature <= 0
                or args.selection_seed < 0
            ):
                raise ValueError(
                    "Temperature must be finite and positive; selection seed must be nonnegative"
                )
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    artifacts = Artifacts.load(Path(args.processed).expanduser())
    data_hash = _data_hash(artifacts)
    if args.stage == "generate":
        generate(args, artifacts, data_hash)
    else:
        score(args, artifacts, data_hash)


if __name__ == "__main__":
    main()
