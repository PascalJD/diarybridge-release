from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from omegaconf import DictConfig

from diarybridge.baselines.data_io import write_samples
from diarybridge.data.encode import Artifacts, decode_household, load_artifacts
from diarybridge.data.schema import EncodingSpec, Household, household_to_json
from diarybridge.model.ar import build_ar_model, make_ar_sampler
from diarybridge.model.md4 import MD4, build_model
from diarybridge.model.sampling import (
    SamplerFns,
    StructureSpec,
    count_pad_violations,
    make_sampler_fns,
    phantom_cotraveler_violations,
    sample,
)

ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger(__name__)


def build_from_artifacts(
    cfg: DictConfig, artifacts: Artifacts
) -> tuple[MD4, StructureSpec]:
    struct = StructureSpec.from_field_spec(artifacts.field_spec)
    model = build_model(
        cfg.model,
        artifacts.vocab.size,
        struct.seq_len,
        artifacts.legality_mask,
        struct.field_ids,
        struct.num_field_ids,
        sampling_grid_type=str(cfg.sampling.grid),
    )
    return model, struct


def _find_checkpoint_dir(cfg: DictConfig) -> Path:
    if cfg.sampling.checkpoint_dir is not None:
        return (ROOT / str(cfg.sampling.checkpoint_dir)).resolve()
    preferred = (ROOT / str(cfg.training.workdir) / "checkpoints").resolve()
    if preferred.exists() and any(preferred.iterdir()):
        return preferred
    candidates = [
        d
        for d in (ROOT / str(cfg.paths.output_dir)).glob("*/checkpoints")
        if any(d.iterdir())
    ]
    if not candidates:
        raise FileNotFoundError(
            f"no checkpoints under {preferred} or {cfg.paths.output_dir}/*/checkpoints;"
            " run `python -m diarybridge.train` first"
        )
    return max(candidates, key=lambda d: d.stat().st_mtime).resolve()


def restore_params(
    cfg: DictConfig, model: MD4, sample_batch: np.ndarray
) -> tuple[Any, int]:
    ckpt_path = _find_checkpoint_dir(cfg)
    mgr = ocp.CheckpointManager(ckpt_path)
    step = mgr.latest_step()
    if step is None:
        raise FileNotFoundError(
            f"no checkpoint in {ckpt_path}; run `python -m diarybridge.train` first"
        )

    def init() -> Any:
        return model.init(
            {"params": jax.random.PRNGKey(0), "sample": jax.random.PRNGKey(0)},
            jnp.asarray(sample_batch),
            train=False,
        )

    abstract_params = jax.eval_shape(init)["params"]
    restored = mgr.restore(
        step,
        args=ocp.args.StandardRestore(
            {"params": abstract_params, "ema_params": abstract_params, "step": 0}
        ),
    )
    which = "ema_params" if bool(cfg.sampling.use_ema) else "params"
    log.info("restored %s from step %d at %s", which, step, ckpt_path)
    return restored[which], int(step)


def generate_tokens(
    fns: SamplerFns,
    struct: StructureSpec,
    params: Any,
    rng: jax.Array,
    mode: str,
    num_samples: int,
    batch_size: int,
    num_steps: int,
    phase1_steps: int,
    temperature: float = 1.0,
    suppress_missing: bool = False,
    missing_token: int = -1,
) -> np.ndarray:
    observed = jnp.zeros((batch_size, struct.seq_len), dtype=jnp.int32)
    observed_mask = jnp.zeros((batch_size, struct.seq_len), dtype=bool)
    chunks = []
    for b in range(math.ceil(num_samples / batch_size)):
        z = sample(
            fns,
            struct,
            params,
            jax.random.fold_in(rng, b),
            observed,
            observed_mask,
            mode,
            num_steps,
            phase1_steps,
            temperature,
            suppress_missing,
            missing_token,
        )
        chunks.append(np.asarray(z))
        log.info(
            "%s: %d/%d samples",
            mode,
            min((b + 1) * batch_size, num_samples),
            num_samples,
        )
    return np.concatenate(chunks)[:num_samples]


def flat_frames(
    households: list[Household], spec: EncodingSpec
) -> dict[str, pd.DataFrame]:
    hh_rows: list[dict[str, object]] = []
    veh_rows: list[dict[str, object]] = []
    per_rows: list[dict[str, object]] = []
    trip_rows: list[dict[str, object]] = []

    # parquet needs homogeneous columns; field values mix ints with "[MISSING]"
    def as_str(block: dict[str, object]) -> dict[str, str]:
        return {k: str(v) for k, v in block.items()}

    for hid, h in enumerate(households):
        d = household_to_json(h, spec)
        hh_rows.append(
            {
                "household_id": hid,
                **as_str(d["household"]),  # type: ignore[arg-type]
                "n_vehicles": len(h.vehicles),
                "n_persons": len(h.persons),
            }
        )
        for j, veh in enumerate(d["vehicles"]):  # type: ignore[union-attr]
            veh_rows.append({"household_id": hid, "vehicle_index": j, **as_str(veh)})
        for i, per in enumerate(d["persons"]):  # type: ignore[union-attr]
            per_rows.append(
                {
                    "household_id": hid,
                    "person_index": i,
                    **as_str(per["person"]),
                    "n_trips": len(per["trips"]),
                }
            )
            for k, trip in enumerate(per["trips"]):
                trip_rows.append(
                    {
                        "household_id": hid,
                        "person_index": i,
                        "trip_index": k,
                        **as_str(trip),
                    }
                )
    return {
        "households": pd.DataFrame(hh_rows),
        "vehicles": pd.DataFrame(veh_rows),
        "persons": pd.DataFrame(per_rows),
        "trips": pd.DataFrame(trip_rows),
    }


def run_mode(
    cfg: DictConfig,
    artifacts: Artifacts,
    struct: StructureSpec,
    fns: SamplerFns,
    params: Any,
    mode: str,
    checkpoint_step: int,
) -> None:
    scfg = cfg.sampling
    method = f"md4_{mode}"
    mode_index = {"count_first": 0, "joint": 1}[mode]
    rng = jax.random.fold_in(jax.random.PRNGKey(int(cfg.seed)), mode_index)
    t0 = time.monotonic()
    tokens = generate_tokens(
        fns,
        struct,
        params,
        rng,
        mode,
        int(scfg.num_samples),
        int(scfg.batch_size),
        int(scfg.num_steps),
        int(scfg.phase1_steps),
        float(scfg.temperature),
        bool(scfg.get("suppress_missing", False)),
        artifacts.vocab.missing_id,
    )
    sample_seconds = time.monotonic() - t0
    meta = {
        "method": method,
        "n": int(tokens.shape[0]),
        "seed": int(cfg.seed),
        "split": "unconditional",
        "fit_seconds": None,
        "sample_seconds": sample_seconds,
        "notes": f"MD4 {mode} sampling, {int(scfg.num_steps)} steps",
        "fit_info": {
            "mode": mode,
            "num_steps": int(scfg.num_steps),
            "phase1_steps": int(scfg.phase1_steps),
            "checkpoint_step": checkpoint_step,
            "use_ema": bool(scfg.use_ema),
        },
    }
    write_sample_outputs(cfg, artifacts, struct, tokens, method, meta)


def write_sample_outputs(
    cfg: DictConfig,
    artifacts: Artifacts,
    struct: StructureSpec,
    tokens: np.ndarray,
    out_name: str,
    meta: dict[str, Any],
) -> Path:
    violations = count_pad_violations(struct, tokens)
    phantom = phantom_cotraveler_violations(struct, tokens)
    log.info("%s: count/PAD violation rate %.4f", out_name, float(violations.mean()))
    log.info("%s: phantom co-traveler row rate %.4f", out_name, float(phantom.mean()))

    out_dir = (ROOT / str(cfg.paths.output_dir) / "samples" / out_name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "samples_tokens.npy", tokens)
    # legality-off/raw ablation samples can carry out-of-range tokens that even
    # strict=False decoding rejects; the JSON/parquet views skip those rows and the
    # count goes into meta — the token arrays above keep every row for eval
    households = []
    undecodable = 0
    for row in tokens:
        try:
            households.append(
                decode_household(row, artifacts.spec, artifacts.vocab, strict=False)
            )
        except ValueError:
            undecodable += 1
    if undecodable:
        log.info(
            "%s: %d/%d rows undecodable for JSON/parquet",
            out_name,
            undecodable,
            len(tokens),
        )
    meta = {**meta, "undecodable_rows": undecodable}
    # samples.npy + meta.json is the eval-harness contract (eval.compare discovery)
    write_samples(out_dir, tokens, meta)
    payload = [household_to_json(h, artifacts.spec) for h in households]
    (out_dir / "samples.json").write_text(json.dumps(payload, indent=1))
    for name, frame in flat_frames(households, artifacts.spec).items():
        if not frame.empty:
            frame.to_parquet(out_dir / f"{name}.parquet")
    log.info("%s: wrote %d households to %s", out_name, len(households), out_dir)
    for example in payload[: int(cfg.sampling.print_examples)]:
        print(json.dumps(example, indent=2))
    return out_dir


def run_ar(cfg: DictConfig, artifacts: Artifacts) -> None:
    scfg = cfg.sampling
    struct = StructureSpec.from_field_spec(artifacts.field_spec)
    model = build_ar_model(
        cfg.model,
        artifacts.vocab.size,
        struct.seq_len,
        artifacts.legality_mask,
        struct.field_ids,
        struct.num_field_ids,
    )
    params, checkpoint_step = restore_params(cfg, model, artifacts.encoded[:2])
    sampler = make_ar_sampler(
        model,
        struct,
        artifacts.vocab.missing_id,
        bool(scfg.get("suppress_missing", False)),
    )
    num_samples = int(scfg.num_samples)
    batch_size = int(scfg.batch_size)
    observed = jnp.zeros((batch_size, struct.seq_len), dtype=jnp.int32)
    observed_mask = jnp.zeros((batch_size, struct.seq_len), dtype=bool)
    rng = jax.random.fold_in(jax.random.PRNGKey(int(cfg.seed)), 2)
    t0 = time.monotonic()
    chunks = []
    for b in range(math.ceil(num_samples / batch_size)):
        z = sampler(
            params,
            jax.random.fold_in(rng, b),
            observed,
            observed_mask,
            float(scfg.temperature),
        )
        chunks.append(np.asarray(z))
        log.info(
            "ar: %d/%d samples", min((b + 1) * batch_size, num_samples), num_samples
        )
    tokens = np.concatenate(chunks)[:num_samples]
    meta = {
        "method": "ar",
        "n": int(tokens.shape[0]),
        "seed": int(cfg.seed),
        "split": "unconditional",
        "fit_seconds": None,
        "sample_seconds": time.monotonic() - t0,
        "notes": "left-to-right AR baseline; structure enforced by construction",
        "fit_info": {
            "objective": "ar",
            "checkpoint_step": checkpoint_step,
            "use_ema": bool(scfg.use_ema),
            "temperature": float(scfg.temperature),
            "suppress_missing": bool(scfg.get("suppress_missing", False)),
            "completion_mode": "biased left-to-right heuristic (observed-left context only)",
        },
    }
    write_sample_outputs(cfg, artifacts, struct, tokens, "ar", meta)


def run(cfg: DictConfig) -> None:
    artifacts = load_artifacts(ROOT / str(cfg.paths.processed_dir))
    if str(cfg.model.get("objective", "diffusion")) == "ar":
        run_ar(cfg, artifacts)
        return
    model, struct = build_from_artifacts(cfg, artifacts)
    params, checkpoint_step = restore_params(cfg, model, artifacts.encoded[:2])
    fns = make_sampler_fns(model)
    modes = (
        ["count_first", "joint"]
        if str(cfg.sampling.mode) == "both"
        else [str(cfg.sampling.mode)]
    )
    for mode in modes:
        run_mode(cfg, artifacts, struct, fns, params, mode, checkpoint_step)


@hydra.main(config_path=str(ROOT / "configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run(cfg)


if __name__ == "__main__":
    main()
