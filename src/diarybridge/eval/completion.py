from __future__ import annotations

import argparse
import csv
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diarybridge.baselines.data_io import Artifacts
from diarybridge.eval.canonicalize import read_counts, structure_mask
from diarybridge.model.ar import ARModel, make_ar_sampler
from diarybridge.model.md4 import MD4
from diarybridge.model.sampling import StructureSpec, make_sampler_fns, sample
from diarybridge.model.schedule import MaskingSchedule

ROOT = Path(__file__).resolve().parents[3]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompletionMethod:
    name: str
    complete: Callable[[np.ndarray, np.ndarray, int], np.ndarray]
    nll: Callable[[np.ndarray, np.ndarray], dict[str, Any] | None]
    note: str
    # additional decodes scored as "<name>[<label>]" rows; -1 cells mean the decode
    # is undefined there (excluded from accuracy, counted in meta)
    extra_decodes: dict[str, Callable[[np.ndarray, np.ndarray, int], np.ndarray]] = (
        field(default_factory=dict)
    )


def _count_position_mask(artifacts: Artifacts) -> np.ndarray:
    counts = np.zeros(artifacts.length, dtype=bool)
    counts[artifacts.count_v_pos] = True
    counts[artifacts.count_p_pos] = True
    counts[artifacts.count_t_pos] = True
    return counts


def active_field_positions(tokens: np.ndarray, artifacts: Artifacts) -> np.ndarray:
    active = structure_mask(read_counts(tokens, artifacts), artifacts)
    return active & ~_count_position_mask(artifacts)[None, :]


def pattern_mask(
    name: str, tokens: np.ndarray, artifacts: Artifacts, rng: np.random.Generator
) -> np.ndarray:
    observed = np.ones(tokens.shape, dtype=bool)
    if name == "trips_full":
        observed[:, artifacts.count_t_pos] = False
        observed[:, artifacts.trip_pos.reshape(-1)] = False
    elif name == "person_attrs":
        observed[:, artifacts.person_pos.reshape(-1)] = False
    elif name.startswith("mar_"):
        rate = int(name.split("_", 1)[1]) / 100.0
        maskable = active_field_positions(tokens, artifacts)
        observed &= ~(maskable & (rng.random(tokens.shape) < rate))
    else:
        raise ValueError(f"unknown completion pattern {name!r}")
    return observed


def make_diarybridge_method(
    model: MD4,
    params: Any,
    struct: StructureSpec,
    num_steps: int,
    phase1_steps: int,
    batch_size: int = 256,
    temperature: float = 1.0,
) -> CompletionMethod:
    fns = make_sampler_fns(model)

    def make_complete(
        temp: float,
    ) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
        def complete(
            rows: np.ndarray, observed_mask: np.ndarray, seed: int
        ) -> np.ndarray:
            chunks = []
            rng = jax.random.PRNGKey(seed)
            for b in range(math.ceil(rows.shape[0] / batch_size)):
                sl = slice(b * batch_size, (b + 1) * batch_size)
                z = sample(
                    fns,
                    struct,
                    params,
                    jax.random.fold_in(rng, b),
                    jnp.asarray(rows[sl]),
                    jnp.asarray(observed_mask[sl]),
                    "count_first",
                    num_steps,
                    phase1_steps,
                    temp,
                )
                chunks.append(np.asarray(z))
            return np.concatenate(chunks).astype(np.int32)

        return complete

    complete = make_complete(temperature)

    def _oneshot_logits(rows: np.ndarray, observed_mask: np.ndarray) -> jax.Array:
        # one forward pass on the clamped-and-masked sequence; the diffusion time is
        # chosen so the schedule's expected masked fraction equals the row's actual
        # masked fraction (inverting alpha, not assuming a linear schedule)
        mask_id = struct.vocab_size
        schedule = MaskingSchedule(model.schedule_type, model.schedule_eps)
        z = jnp.where(jnp.asarray(observed_mask), jnp.asarray(rows), mask_id).astype(
            jnp.int32
        )
        t = schedule.time_from_mask_rate(1.0 - jnp.asarray(observed_mask).mean(axis=1))
        return fns.predict(params, z, t, jnp.zeros(struct.vocab_size, dtype=bool))

    def nll(rows: np.ndarray, observed_mask: np.ndarray) -> dict[str, Any]:
        log_p = jax.nn.log_softmax(_oneshot_logits(rows, observed_mask), axis=-1)
        nll_pp = -np.asarray(
            jnp.take_along_axis(log_p, jnp.asarray(rows)[..., None], axis=-1)[..., 0]
        )
        return {
            "nll_per_position": nll_pp,
            "note": "one-shot masked predictive, t solves alpha(t) = 1 - mask fraction",
        }

    def complete_argmax(
        rows: np.ndarray, observed_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        # Bayes decision rule for exact-match loss: per-position argmax of the SAME
        # one-shot predictive the NLL reports — one decode, no new inference machinery
        pred = np.asarray(jnp.argmax(_oneshot_logits(rows, observed_mask), axis=-1))
        return np.where(observed_mask, rows, pred).astype(np.int32)

    return CompletionMethod(
        name="diarybridge",
        complete=complete,
        nll=nll,
        note=(
            "count-first conditional completion (any-order: uses all observed evidence); "
            f"accuracy decode at temperature {temperature:g}"
        ),
        extra_decodes={"sampled": make_complete(1.0), "argmax": complete_argmax},
    )


def make_ar_method(
    model: ARModel,
    params: Any,
    struct: StructureSpec,
    missing_id: int,
    batch_size: int = 256,
    temperature: float = 1.0,
) -> CompletionMethod:
    sampler = make_ar_sampler(model, struct, missing_id)

    def make_complete(
        temp: float,
    ) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
        def complete(
            rows: np.ndarray, observed_mask: np.ndarray, seed: int
        ) -> np.ndarray:
            chunks = []
            rng = jax.random.PRNGKey(seed)
            for b in range(math.ceil(rows.shape[0] / batch_size)):
                sl = slice(b * batch_size, (b + 1) * batch_size)
                z = sampler(
                    params,
                    jax.random.fold_in(rng, b),
                    jnp.asarray(rows[sl]),
                    jnp.asarray(observed_mask[sl]),
                    temp,
                )
                chunks.append(np.asarray(z))
            return np.concatenate(chunks).astype(np.int32)

        return complete

    complete = make_complete(temperature)

    def nll(rows: np.ndarray, observed_mask: np.ndarray) -> dict[str, Any]:
        nll_pp = np.asarray(
            model.apply(
                {"params": params}, jnp.asarray(rows), method=ARModel.nll_per_position
            )
        )
        return {
            "nll_per_position": nll_pp,
            "note": "chain-rule NLL, full ground-truth prefix teacher-forced (no right context)",
        }

    return CompletionMethod(
        name="ar",
        complete=complete,
        nll=nll,
        note=(
            "BIASED left-to-right heuristic: each masked position conditions only on "
            "observed evidence to its left; observed right context is ignored. "
            "Marginal-argmax column: not defined under a left-to-right factorization"
        ),
        extra_decodes={"sampled": make_complete(1.0)},
    )


def make_bn_method(synth: Any, decode_mode: bool = False) -> CompletionMethod:
    def complete(rows: np.ndarray, observed_mask: np.ndarray, seed: int) -> np.ndarray:
        return synth.complete(rows, observed_mask, seed, decode_mode=decode_mode)

    def complete_sampled(
        rows: np.ndarray, observed_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        return synth.complete(rows, observed_mask, seed, decode_mode=False)

    def complete_argmax(
        rows: np.ndarray, observed_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        return synth.complete_marginal_argmax(rows, observed_mask)

    def nll(rows: np.ndarray, observed_mask: np.ndarray) -> dict[str, Any]:
        return synth.conditional_nll(rows, observed_mask)

    return CompletionMethod(
        name="bn",
        complete=complete,
        nll=nll,
        note=(
            "forward ancestral conditioning in the hierarchical factorization; evidence "
            "on descendants (e.g. observed trip content) never informs ancestors — "
            "recorded gap, no posterior inference. Marginal-argmax defined only where "
            "every conditioning value is observed; undefined cells recorded"
        ),
        extra_decodes={"sampled": complete_sampled, "argmax": complete_argmax},
    )


def make_nn_method(
    train_tokens: np.ndarray,
    match_positions: np.ndarray | None = None,
    name: str = "nn",
) -> CompletionMethod:
    def complete(rows: np.ndarray, observed_mask: np.ndarray, seed: int) -> np.ndarray:
        out = rows.copy()
        for r in range(rows.shape[0]):
            row_match = observed_mask[r]
            if match_positions is not None:
                row_match = row_match & match_positions
            cols = np.nonzero(row_match)[0]
            distance = (train_tokens[:, cols] != rows[r, cols][None, :]).sum(axis=1)
            neighbor = train_tokens[int(np.argmin(distance))]
            masked = ~observed_mask[r]
            out[r, masked] = neighbor[masked]
        return out.astype(np.int32)

    def nll(rows: np.ndarray, observed_mask: np.ndarray) -> None:
        return None

    return CompletionMethod(
        name=name,
        complete=complete,
        nll=nll,
        note=(
            "memorize-and-look-up reference: masked fields copied from the Hamming-"
            "nearest training household on the observed positions; no probabilistic "
            "model, structural consistency not guaranteed"
        ),
    )


def _position_keys(artifacts: Artifacts) -> tuple[list[str], list[str]]:
    keys = [""] * artifacts.length
    blocks = [""] * artifacts.length
    for i, key in enumerate(artifacts.hh_keys):
        keys[artifacts.hh_pos[i]] = key
        blocks[artifacts.hh_pos[i]] = "household"
    for slot in range(artifacts.caps["vehicles"]):
        for j, key in enumerate(artifacts.veh_keys):
            keys[artifacts.veh_pos[slot, j]] = key
            blocks[artifacts.veh_pos[slot, j]] = "vehicle"
    for slot in range(artifacts.caps["persons"]):
        for j, key in enumerate(artifacts.person_keys):
            keys[artifacts.person_pos[slot, j]] = key
            blocks[artifacts.person_pos[slot, j]] = "person"
        for t in range(artifacts.caps["trips"]):
            for j, key in enumerate(artifacts.trip_keys):
                keys[artifacts.trip_pos[slot, t, j]] = key
                blocks[artifacts.trip_pos[slot, t, j]] = "trip"
    keys[artifacts.count_v_pos] = "count_v"
    blocks[artifacts.count_v_pos] = "counts"
    keys[artifacts.count_p_pos] = "count_p"
    blocks[artifacts.count_p_pos] = "counts"
    for pos in artifacts.count_t_pos:
        keys[pos] = "count_t"
        blocks[pos] = "counts"
    return keys, blocks


def completion_metrics(
    truth: np.ndarray,
    completed: np.ndarray,
    observed_mask: np.ndarray,
    artifacts: Artifacts,
) -> dict[str, Any]:
    keys, blocks = _position_keys(artifacts)
    masked = ~observed_mask
    # PAD-truth cells are structurally determined once counts are known; scoring them
    # would swamp trips_full accuracy with trivial matches. Structure inference is
    # scored by the counts block instead; PAD-truth cells get their own bucket.
    scoring = masked & (truth != artifacts.missing_id) & (truth != artifacts.pad_id)
    match = completed == truth

    def rate(sel: np.ndarray) -> float | None:
        n = int(sel.sum())
        return float(match[sel].mean()) if n else None

    by_field: dict[str, float | None] = {}
    for key in dict.fromkeys(k for k in keys if k):
        sel = scoring & np.asarray([k == key for k in keys])[None, :]
        value = rate(sel)
        if value is not None:
            by_field[key] = value
    by_block: dict[str, float | None] = {}
    for block in ("household", "vehicle", "person", "trip", "counts"):
        sel = scoring & np.asarray([b == block for b in blocks])[None, :]
        value = rate(sel)
        if value is not None:
            by_block[block] = value

    missing_sel = masked & (truth == artifacts.missing_id)
    pad_sel = masked & (truth == artifacts.pad_id)
    return {
        "overall": rate(scoring),
        "by_field": by_field,
        "by_block": by_block,
        "n_scored": int(scoring.sum()),
        "n_missing_truth": int(missing_sel.sum()),
        "missing_truth_match": (
            float((completed[missing_sel] == artifacts.missing_id).mean())
            if missing_sel.any()
            else None
        ),
        "n_pad_truth": int(pad_sel.sum()),
        "pad_truth_match": (
            float((completed[pad_sel] == artifacts.pad_id).mean())
            if pad_sel.any()
            else None
        ),
        "observed_preserved": bool(match[observed_mask].all()),
    }


def _positional_nll_summary(
    nll_pp: np.ndarray,
    truth: np.ndarray,
    observed_mask: np.ndarray,
    missing_id: int,
    pad_id: int,
) -> tuple[float | None, int]:
    sel = ~observed_mask & (truth != missing_id) & (truth != pad_id)
    n = int(sel.sum())
    return (float(nll_pp[sel].mean()) if n else None, n)


def run_completion(
    artifacts: Artifacts,
    methods: list[CompletionMethod],
    patterns: list[str],
    rows: np.ndarray,
    seed: int,
    out_dir: Path,
    eval_split: str = "test",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # run-scope row makes the CSV self-labeling: downstream consumers (compare's
    # completion.tex) print the split instead of assuming it
    records: list[dict[str, Any]] = [
        {
            "pattern": "",
            "method": "",
            "scope": "run",
            "name": "eval_split",
            "value": eval_split,
        }
    ]
    results: dict[tuple[str, str], dict[str, Any]] = {}

    for p_idx, pattern in enumerate(patterns):
        mask_rng = np.random.default_rng([seed, p_idx])
        observed_mask = pattern_mask(pattern, rows, artifacts, mask_rng)
        for method in methods:
            log.info("pattern %s, method %s", pattern, method.name)
            completed = method.complete(rows, observed_mask, seed)
            metrics = completion_metrics(rows, completed, observed_mask, artifacts)
            nll_out = method.nll(rows, observed_mask)
            if nll_out is None:
                metrics["nll"] = None
                metrics["nll_n"] = 0
                metrics["nll_note"] = "not defined for this method (recorded as such)"
            elif "nll_per_position" in nll_out:
                value, n = _positional_nll_summary(
                    nll_out["nll_per_position"],
                    rows,
                    observed_mask,
                    artifacts.missing_id,
                    artifacts.pad_id,
                )
                metrics["nll"] = value
                metrics["nll_n"] = n
                metrics["nll_note"] = nll_out["note"]
            else:
                metrics["nll"] = nll_out["nll"]
                metrics["nll_n"] = nll_out["n_scored"]
                metrics["nll_note"] = (
                    f"{nll_out['note']}; skipped {nll_out['n_skipped']}, "
                    f"deterministic {nll_out['n_deterministic']}"
                )
            results[(pattern, method.name)] = metrics

            for label, decode_fn in method.extra_decodes.items():
                decoded = decode_fn(rows, observed_mask, seed)
                undefined = decoded == -1
                n_undefined = int(undefined[~observed_mask].sum())
                adj_mask = observed_mask | undefined
                decoded = np.where(undefined, rows, decoded).astype(np.int32)
                d_metrics = completion_metrics(rows, decoded, adj_mask, artifacts)
                d_name = f"{method.name}[{label}]"
                records.append(
                    {
                        "pattern": pattern,
                        "method": d_name,
                        "scope": "overall",
                        "name": "accuracy",
                        "value": d_metrics["overall"],
                    }
                )
                for key, value in d_metrics["by_field"].items():
                    records.append(
                        {
                            "pattern": pattern,
                            "method": d_name,
                            "scope": "field",
                            "name": key,
                            "value": value,
                        }
                    )
                records.append(
                    {
                        "pattern": pattern,
                        "method": d_name,
                        "scope": "meta",
                        "name": "undefined_cells",
                        "value": n_undefined,
                    }
                )
                records.append(
                    {
                        "pattern": pattern,
                        "method": d_name,
                        "scope": "meta",
                        "name": "n_scored",
                        "value": d_metrics["n_scored"],
                    }
                )

            records.append(
                {
                    "pattern": pattern,
                    "method": method.name,
                    "scope": "overall",
                    "name": "accuracy",
                    "value": metrics["overall"],
                }
            )
            for key, value in metrics["by_field"].items():
                records.append(
                    {
                        "pattern": pattern,
                        "method": method.name,
                        "scope": "field",
                        "name": key,
                        "value": value,
                    }
                )
            for block, value in metrics["by_block"].items():
                records.append(
                    {
                        "pattern": pattern,
                        "method": method.name,
                        "scope": "block",
                        "name": block,
                        "value": value,
                    }
                )
            for name in (
                "nll",
                "nll_n",
                "n_scored",
                "n_missing_truth",
                "missing_truth_match",
                "n_pad_truth",
                "pad_truth_match",
                "observed_preserved",
            ):
                records.append(
                    {
                        "pattern": pattern,
                        "method": method.name,
                        "scope": "meta",
                        "name": name,
                        "value": metrics[name],
                    }
                )

    csv_path = out_dir / "completion.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pattern", "method", "scope", "name", "value"]
        )
        writer.writeheader()
        for record in records:
            value = record["value"]
            record["value"] = "" if value is None else value
            writer.writerow(record)

    report = _write_report(
        out_dir / "report.md", results, methods, patterns, rows.shape[0], eval_split
    )
    return report


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_report(
    path: Path,
    results: dict[tuple[str, str], dict[str, Any]],
    methods: list[CompletionMethod],
    patterns: list[str],
    n_rows: int,
    eval_split: str,
) -> Path:
    names = [m.name for m in methods]
    lines = [
        "# Conditional completion report",
        "",
        f"{n_rows} held-out {eval_split} households per pattern; a single seeded completion per "
        "method. Exact-match accuracy is computed over masked positions whose ground "
        "truth is neither `[MISSING]` nor `[PAD]`: `[MISSING]`-truth positions are a "
        "separate bucket, and `[PAD]`-truth positions (slots structurally ruled out by "
        "the counts) are excluded so trips_full is not swamped by trivial matches — "
        "structure inference is scored by the counts block. NLL supports differ by "
        "method (see notes) and are comparable across patterns within a method, not "
        "across methods.",
        "",
        "Decode columns (the paper reports sampled / argmax / NLL): `<method>` rows use "
        "the configured decode (greedy-ancestral under `decode: mode`); "
        "`<method>[sampled]` is a temperature-1.0 posterior draw, bounded near the "
        "conditional-entropy floor by construction; `<method>[argmax]` is the "
        "per-position marginal argmax of the one-shot predictive — the Bayes decision "
        "rule for exact-match loss. The AR baseline has no `[argmax]` rows: a one-shot "
        "joint-masked marginal is not defined under a fixed left-to-right "
        "factorization (its deterministic decode remains greedy left-to-right). BN "
        "`[argmax]` cells are defined only where every conditioning value is observed; "
        "undefined cells are excluded and counted in `meta/undefined_cells`.",
        "",
    ]
    for pattern in patterns:
        lines += [f"## {pattern}", ""]
        if pattern == "trips_full":
            lines += [
                "All trip fields **and** all per-person trip counts are masked; the "
                "method must infer how many trips each person makes before it can fill "
                "them.",
                "",
            ]
        if pattern == "person_attrs":
            lines += [
                "All person attribute fields are masked; counts, household, vehicles and "
                "**trips** are observed. The observed trips sit to the *right* of the "
                "masked person fields, so the biased left-to-right AR heuristic cannot "
                "use them, while DiaryBridge conditions on them directly. BN uses trip "
                "evidence only where its factorization lets it flow forward (the "
                "observed per-person trip count when the learned DAG orients it as an "
                "ancestor of an attribute); observed trip *content* never reaches the "
                "attributes — a recorded gap of forward-only conditioning. This is the "
                "discriminating pattern for the AR baseline.",
                "",
            ]
        header = ["metric", *names]
        table = [header, ["---"] * len(header)]
        blocks = sorted(
            {b for m in names for b in results[(pattern, m)]["by_block"]},
        )
        table.append(
            [
                "accuracy (overall)",
                *(_fmt(results[(pattern, m)]["overall"]) for m in names),
            ]
        )
        for block in blocks:
            table.append(
                [
                    f"accuracy ({block})",
                    *(
                        _fmt(results[(pattern, m)]["by_block"].get(block))
                        for m in names
                    ),
                ]
            )
        table.append(
            ["one-shot NLL", *(_fmt(results[(pattern, m)]["nll"]) for m in names)]
        )
        table.append(["NLL n", *(_fmt(results[(pattern, m)]["nll_n"]) for m in names)])
        table.append(
            [
                "masked [MISSING]-truth positions",
                *(_fmt(results[(pattern, m)]["n_missing_truth"]) for m in names),
            ]
        )
        table.append(
            [
                "[MISSING] reproduced there",
                *(_fmt(results[(pattern, m)]["missing_truth_match"]) for m in names),
            ]
        )
        lines += ["| " + " | ".join(row) + " |" for row in table]
        lines.append("")

    lines += ["## Method notes", ""]
    for method in methods:
        lines.append(f"- **{method.name}**: {method.note}")
    lines += [
        "",
        "## NLL definitions",
        "",
        "- **diarybridge**: with observed positions clamped and every masked position "
        "still `[MASK]`, one forward pass at the diffusion time t solving "
        "alpha(t) = 1 - per-row masked fraction (the schedule's expected corruption "
        "level) yields a per-position predictive; reported value is the mean NLL of "
        "the ground-truth token over masked positions whose truth is neither "
        "`[MISSING]` nor `[PAD]`.",
        "- **ar**: chain-rule NLL of the ground truth over masked positions, with the "
        "full ground-truth prefix teacher-forced; observed evidence to the right of a "
        "position never contributes (the honest analogue of the biased heuristic).",
        "- **bn**: CPD log-probabilities of the ground truth where the factorization "
        "defines them, conditions teacher-forced on truth; deterministic o(k+1):=d(k) "
        "cells and undefined conditionals are skipped and counted.",
        "- **nn**: no probabilistic model; NLL not defined (recorded as such).",
        "",
    ]
    path.write_text("\n".join(lines))
    return path


def _restore(
    model: Any, ckpt_dir: Path, sample_batch: np.ndarray, use_ema: bool
) -> Any:
    import orbax.checkpoint as ocp

    if (ckpt_dir / "best").exists():
        ckpt_dir = ckpt_dir / "best"
    mgr = ocp.CheckpointManager(ckpt_dir)
    step = mgr.latest_step()
    if step is None:
        raise FileNotFoundError(f"no checkpoint under {ckpt_dir}")

    def init() -> Any:
        return model.init(
            {"params": jax.random.PRNGKey(0), "sample": jax.random.PRNGKey(0)},
            jnp.asarray(sample_batch),
            train=False,
        )

    abstract = jax.eval_shape(init)["params"]
    restored = mgr.restore(
        step,
        args=ocp.args.StandardRestore(
            {"params": abstract, "ema_params": abstract, "step": 0}
        ),
    )
    return restored["ema_params" if use_ema else "params"]


def main() -> None:
    import hydra
    from hydra import compose, initialize_config_dir

    from diarybridge.baselines.bn import BNSynthesizer
    from diarybridge.model.ar import build_ar_model
    from diarybridge.model.md4 import build_model

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", type=Path, default=None, help="diarybridge workdir or ckpt dir"
    )
    parser.add_argument(
        "--ar-ckpt", type=Path, default=None, help="AR workdir or ckpt dir"
    )
    parser.add_argument("--bn-ckpt", type=Path, default=None, help="BN checkpoint dir")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/completion"))
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    def _anchor(p: Path | None) -> Path | None:
        return None if p is None else (p if p.is_absolute() else ROOT / p)

    args.ckpt = _anchor(args.ckpt)
    args.ar_ckpt = _anchor(args.ar_ckpt)
    args.bn_ckpt = _anchor(args.bn_ckpt)

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(
            config_name="config", overrides=["eval=completion", *args.override]
        )

    ccfg = cfg.eval.completion
    # accuracy decode protocol: "mode" scores a deterministic (mode-seeking)
    # completion — argmax CPDs for BN, near-zero temperature for the transformers;
    # "sample" preserves the temperature-1.0 draw. NLL definitions are unaffected.
    decode = str(ccfg.get("decode", "mode"))
    if decode not in ("mode", "sample"):
        raise ValueError(f"unknown completion decode {decode!r}")
    decode_temperature = (
        float(ccfg.get("decode_temperature", 1.0e-3)) if decode == "mode" else 1.0
    )
    artifacts = Artifacts.load(ROOT / str(cfg.paths.processed_dir))
    struct = StructureSpec.from_field_spec(artifacts.field_spec)
    eval_split = str(ccfg.get("eval_split", "test"))
    test_rows = artifacts.split_tokens(eval_split)
    n = int(args.n) if args.n is not None else int(ccfg.households)
    rows = test_rows[:n].astype(np.int32)

    methods: list[CompletionMethod] = []
    if args.ckpt is not None:
        model = build_model(
            cfg.model,
            artifacts.vocab_size,
            struct.seq_len,
            artifacts.legality,
            struct.field_ids,
            struct.num_field_ids,
            sampling_grid_type=str(cfg.sampling.grid),
        )
        params = _restore(model, args.ckpt, rows[:2], bool(cfg.sampling.use_ema))
        methods.append(
            make_diarybridge_method(
                model,
                params,
                struct,
                int(ccfg.num_steps),
                int(ccfg.phase1_steps),
                temperature=decode_temperature,
            )
        )
    if args.ar_ckpt is not None:
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            ar_cfg = compose(
                config_name="config",
                overrides=["eval=completion", "model=ar", *args.override],
            )
        ar_model = build_ar_model(
            ar_cfg.model,
            artifacts.vocab_size,
            struct.seq_len,
            artifacts.legality,
            struct.field_ids,
            struct.num_field_ids,
        )
        ar_params = _restore(
            ar_model, args.ar_ckpt, rows[:2], bool(cfg.sampling.use_ema)
        )
        methods.append(
            make_ar_method(
                ar_model,
                ar_params,
                struct,
                artifacts.missing_id,
                temperature=decode_temperature,
            )
        )
    if args.bn_ckpt is not None:
        synth = BNSynthesizer()
        synth.load(args.bn_ckpt)
        bn_artifacts = synth._artifacts
        if (
            bn_artifacts is None
            or bn_artifacts.length != artifacts.length
            or bn_artifacts.vocab_size != artifacts.vocab_size
        ):
            raise RuntimeError(
                f"BN checkpoint {args.bn_ckpt} was fitted on different artifacts than "
                f"{cfg.paths.processed_dir} (length/vocab mismatch)"
            )
        methods.append(make_bn_method(synth, decode_mode=decode == "mode"))
    methods.append(make_nn_method(artifacts.split_tokens("train")))

    patterns = [str(p) for p in ccfg.patterns]
    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    report = run_completion(
        artifacts,
        methods,
        patterns,
        rows,
        int(ccfg.seed),
        out_dir,
        eval_split=eval_split,
    )
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
