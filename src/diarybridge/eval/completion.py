from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diarybridge.model.ar import ARModel, make_ar_sampler
from diarybridge.model.md4 import MD4
from diarybridge.model.sampling import StructureSpec, make_sampler_fns, sample


@dataclass(frozen=True)
class CompletionMethod:
    complete: Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def make_diarybridge_method(
    model: MD4,
    params: Any,
    struct: StructureSpec,
    num_steps: int,
    phase1_steps: int,
    batch_size: int = 256,
    temperature: float = 1.0,
    mode: str = "count_first",
    suppress_missing: bool = False,
    missing_token: int = -1,
) -> CompletionMethod:
    if mode not in ("count_first", "joint"):
        raise ValueError(f"unknown sampling mode {mode!r}")
    fns = make_sampler_fns(model)

    def complete(rows: np.ndarray, observed_mask: np.ndarray, seed: int) -> np.ndarray:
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
                mode,
                num_steps,
                phase1_steps,
                temperature,
                suppress_missing,
                missing_token,
            )
            chunks.append(np.asarray(z))
        return np.concatenate(chunks).astype(np.int32)

    return CompletionMethod(complete)


def make_ar_method(
    model: ARModel,
    params: Any,
    struct: StructureSpec,
    missing_id: int,
    batch_size: int = 256,
    temperature: float = 1.0,
    suppress_missing: bool = False,
) -> CompletionMethod:
    sampler = make_ar_sampler(model, struct, missing_id, suppress_missing)

    def complete(rows: np.ndarray, observed_mask: np.ndarray, seed: int) -> np.ndarray:
        chunks = []
        rng = jax.random.PRNGKey(seed)
        for b in range(math.ceil(rows.shape[0] / batch_size)):
            sl = slice(b * batch_size, (b + 1) * batch_size)
            z = sampler(
                params,
                jax.random.fold_in(rng, b),
                jnp.asarray(rows[sl]),
                jnp.asarray(observed_mask[sl]),
                temperature,
            )
            chunks.append(np.asarray(z))
        return np.concatenate(chunks).astype(np.int32)

    return CompletionMethod(complete)


def make_bn_method(synth: Any, decode_mode: bool = False) -> CompletionMethod:
    def complete(rows: np.ndarray, observed_mask: np.ndarray, seed: int) -> np.ndarray:
        return synth.complete(rows, observed_mask, seed, decode_mode=decode_mode)

    return CompletionMethod(complete)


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
