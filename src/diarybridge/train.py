from __future__ import annotations

import csv
import functools
import json
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import flax.struct
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from omegaconf import DictConfig

from diarybridge.data.encode import Artifacts, load_artifacts
from diarybridge.model.ar import ARModel, build_ar_model
from diarybridge.model.md4 import MD4, build_model
from diarybridge.model.sampling import StructureSpec

Model = MD4 | ARModel

ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger(__name__)

CSV_FIELDS = (
    "step",
    "split",
    "loss",
    "loss_diff",
    "loss_prior",
    "loss_recon",
    "masked_acc",
    "gap",
    "learning_rate",
    "seconds",
)


@flax.struct.dataclass
class TrainState:
    step: jax.Array
    params: Any
    ema_params: Any
    opt_state: optax.OptState
    rng: jax.Array


def load_arrays(cfg: DictConfig) -> tuple[Artifacts, StructureSpec]:
    artifacts = load_artifacts(ROOT / str(cfg.paths.processed_dir))
    return artifacts, StructureSpec.from_field_spec(artifacts.field_spec)


def batch_iterator(
    tokens: np.ndarray, batch_size: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    n = tokens.shape[0]
    if n < batch_size:
        raise ValueError(f"dataset has {n} rows < batch_size {batch_size}")
    while True:
        perm = rng.permutation(n)
        for start in range(0, n - batch_size + 1, batch_size):
            yield tokens[perm[start : start + batch_size]]


def make_lr_schedule(training_cfg: DictConfig) -> optax.Schedule:
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(training_cfg.learning_rate),
        warmup_steps=int(training_cfg.warmup_steps),
        decay_steps=int(training_cfg.num_steps),
        end_value=0.0,
    )


def make_optimizer(
    training_cfg: DictConfig, schedule: optax.Schedule
) -> optax.GradientTransformation:
    clip = float(training_cfg.grad_clip)
    return optax.chain(
        optax.clip(clip) if clip > 0.0 else optax.identity(),
        optax.adamw(
            schedule,
            b1=0.9,
            b2=float(training_cfg.b2),
            weight_decay=float(training_cfg.weight_decay),
        ),
    )


def build_objective_model(
    cfg: DictConfig, artifacts: Artifacts, struct: StructureSpec
) -> Model:
    objective = str(cfg.model.get("objective", "diffusion"))
    if objective == "ar":
        return build_ar_model(
            cfg.model,
            artifacts.vocab.size,
            struct.seq_len,
            artifacts.legality_mask,
            struct.field_ids,
            struct.num_field_ids,
        )
    if objective == "diffusion":
        return build_model(
            cfg.model,
            artifacts.vocab.size,
            struct.seq_len,
            artifacts.legality_mask,
            struct.field_ids,
            struct.num_field_ids,
            sampling_grid_type=str(cfg.sampling.grid),
        )
    raise ValueError(f"unknown model objective {objective!r}")


def create_train_state(
    model: Model,
    optimizer: optax.GradientTransformation,
    rng: jax.Array,
    sample_batch: np.ndarray,
) -> TrainState:
    init_rng, sample_rng, state_rng = jax.random.split(rng, 3)
    variables = model.init(
        {"params": init_rng, "sample": sample_rng},
        jnp.asarray(sample_batch),
        train=False,
    )
    params = variables["params"]
    return TrainState(
        step=jnp.array(0, dtype=jnp.int32),
        params=params,
        ema_params=jax.tree.map(jnp.copy, params),
        opt_state=optimizer.init(params),
        rng=state_rng,
    )


def make_train_step(
    model: Model, optimizer: optax.GradientTransformation, ema_rate: float
) -> Callable[[TrainState, jax.Array], tuple[TrainState, dict[str, jax.Array]]]:
    @functools.partial(jax.jit, donate_argnums=(0,))
    def train_step(
        state: TrainState, batch: jax.Array
    ) -> tuple[TrainState, dict[str, jax.Array]]:
        step_rng = jax.random.fold_in(state.rng, state.step)
        sample_rng, dropout_rng = jax.random.split(step_rng)

        def loss_fn(params: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
            stats = model.apply(
                {"params": params},
                batch,
                train=True,
                rngs={"sample": sample_rng, "dropout": dropout_rng},
            )
            return stats["loss"], stats

        (_, stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        updates, opt_state = optimizer.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        ema_params = jax.tree.map(
            lambda e, p: e + (1.0 - ema_rate) * (p - e), state.ema_params, params
        )
        new_state = TrainState(
            step=state.step + 1,
            params=params,
            ema_params=ema_params,
            opt_state=opt_state,
            rng=state.rng,
        )
        return new_state, stats

    return train_step


def make_eval_step(
    model: Model,
) -> Callable[[Any, jax.Array, jax.Array], dict[str, jax.Array]]:
    @jax.jit
    def eval_step(
        params: Any, rng: jax.Array, batch: jax.Array
    ) -> dict[str, jax.Array]:
        return model.apply({"params": params}, batch, train=False, rngs={"sample": rng})

    return eval_step


def evaluate_split(
    eval_step: Callable[[Any, jax.Array, jax.Array], dict[str, jax.Array]],
    params: Any,
    rng: jax.Array,
    tokens: np.ndarray,
    batch_size: int,
) -> dict[str, float]:
    total: dict[str, float] = {}
    n_rows = 0
    total_correct = 0.0
    total_masked = 0.0
    for start in range(0, tokens.shape[0], batch_size):
        batch = tokens[start : start + batch_size]
        stats = eval_step(params, jax.random.fold_in(rng, start), jnp.asarray(batch))
        n = batch.shape[0]
        n_rows += n
        masked = float(stats["masked_count"])
        total_correct += float(stats["masked_acc"]) * masked
        total_masked += masked
        for key in ("loss", "loss_diff", "loss_prior", "loss_recon"):
            total[key] = total.get(key, 0.0) + float(stats[key]) * n
    out = {k: v / n_rows for k, v in total.items()}
    out["masked_acc"] = total_correct / max(total_masked, 1.0)
    return out


class MetricsLogger:
    def __init__(self, csv_path: Path) -> None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = csv_path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()

    def write(
        self, step: int, split: str, metrics: dict[str, float], lr: float, secs: float
    ) -> None:
        row = {k: f"{v:.6f}" for k, v in metrics.items() if k in CSV_FIELDS}
        row.update(
            step=str(step),
            split=split,
            learning_rate=f"{lr:.8f}",
            seconds=f"{secs:.2f}",
        )
        self._writer.writerow(row)
        self._file.flush()
        shown = " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k in CSV_FIELDS)
        log.info("step %d [%s] %s lr=%.2e (%.1fs)", step, split, shown, lr, secs)

    def close(self) -> None:
        self._file.close()


def save_checkpoint(mgr: ocp.CheckpointManager, state: TrainState) -> None:
    mgr.save(
        int(state.step),
        args=ocp.args.StandardSave(
            {
                "params": jax.tree.map(np.asarray, state.params),
                "ema_params": jax.tree.map(np.asarray, state.ema_params),
                "step": int(state.step),
            }
        ),
    )


def train(cfg: DictConfig) -> Path:
    artifacts, struct = load_arrays(cfg)
    tcfg = cfg.training
    workdir = (ROOT / str(tcfg.workdir)).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    train_idx = np.asarray(artifacts.splits["train"], dtype=np.int64)
    val_idx = np.asarray(artifacts.splits["val"], dtype=np.int64)
    train_tokens = artifacts.encoded[train_idx]
    val_tokens = artifacts.encoded[val_idx]

    model = build_objective_model(cfg, artifacts, struct)
    schedule = make_lr_schedule(tcfg)
    optimizer = make_optimizer(tcfg, schedule)

    rng = jax.random.PRNGKey(int(cfg.seed))
    state_rng, eval_rng = jax.random.split(rng)
    batch_size = int(tcfg.batch_size)
    state = create_train_state(model, optimizer, state_rng, train_tokens[:batch_size])
    train_step = make_train_step(model, optimizer, float(tcfg.ema_rate))
    eval_step = make_eval_step(model)

    mgr = ocp.CheckpointManager(
        workdir / "checkpoints",
        options=ocp.CheckpointManagerOptions(
            max_to_keep=int(tcfg.max_to_keep), create=True
        ),
    )
    metrics_logger = MetricsLogger(workdir / "metrics.csv")
    batches = batch_iterator(
        train_tokens, batch_size, np.random.default_rng(int(cfg.seed))
    )

    es_cfg = tcfg.get("early_stopping")
    es_enabled = es_cfg is not None and bool(es_cfg.enabled)
    eval_every = int(es_cfg.eval_every_steps) if es_enabled else int(tcfg.eval_every)
    patience = int(es_cfg.patience_evals) if es_enabled else 0
    min_delta = float(es_cfg.min_delta) if es_cfg is not None else 0.0

    num_steps = int(tcfg.num_steps)
    window: dict[str, float] = {}
    window_n = 0
    t_last = time.monotonic()
    t_start = time.monotonic()
    best_val = float("inf")
    best_step = 0
    best_host: dict[str, Any] | None = None
    evals_since_best = 0
    last_train_loss: float | None = None
    stopped_step = num_steps
    triggered = False
    param_count = sum(int(np.prod(p.shape)) for p in jax.tree.leaves(state.params))
    log.info(
        "training %d steps on %d rows (val %d), %d params",
        num_steps,
        train_tokens.shape[0],
        val_tokens.shape[0],
        param_count,
    )
    for step in range(1, num_steps + 1):
        state, stats = train_step(state, jnp.asarray(next(batches)))
        window_n += 1
        for key in ("loss", "loss_diff", "loss_prior", "loss_recon", "masked_acc"):
            window[key] = window.get(key, 0.0) + float(stats[key])
        # the update applied at loop step k used optax's pre-increment count k-1
        applied_lr = float(schedule(step - 1))
        if step % int(tcfg.log_every) == 0 or step == num_steps:
            now = time.monotonic()
            averaged = {k: v / window_n for k, v in window.items()}
            last_train_loss = averaged["loss"]
            metrics_logger.write(step, "train", averaged, applied_lr, now - t_last)
            window, window_n, t_last = {}, 0, now
        if step % eval_every == 0 or step == num_steps:
            t0 = time.monotonic()
            val_metrics = evaluate_split(
                eval_step,
                state.ema_params,
                eval_rng,
                val_tokens,
                int(tcfg.eval_batch_size),
            )
            if last_train_loss is not None:
                val_metrics["gap"] = val_metrics["loss"] - last_train_loss
            metrics_logger.write(
                step, "val", val_metrics, applied_lr, time.monotonic() - t0
            )
            if val_metrics["loss"] < best_val - min_delta:
                best_val = val_metrics["loss"]
                best_step = step
                best_host = {
                    "params": jax.tree.map(np.asarray, state.params),
                    "ema_params": jax.tree.map(np.asarray, state.ema_params),
                    "step": step,
                }
                evals_since_best = 0
            else:
                evals_since_best += 1
            if es_enabled and evals_since_best >= patience:
                triggered = True
                stopped_step = step
                log.info(
                    "early stopping at step %d: no val improvement > %g bits/token "
                    "for %d evals (best %.6f at step %d)",
                    step,
                    min_delta,
                    patience,
                    best_val,
                    best_step,
                )
        if step % int(tcfg.checkpoint_every) == 0 or step == num_steps or triggered:
            save_checkpoint(mgr, state)
        if triggered:
            break
    mgr.wait_until_finished()
    if best_host is None:
        best_val = float("nan")
        best_step = int(state.step)
        best_host = {
            "params": jax.tree.map(np.asarray, state.params),
            "ema_params": jax.tree.map(np.asarray, state.ema_params),
            "step": best_step,
        }
    best_mgr = ocp.CheckpointManager(
        workdir / "best",
        options=ocp.CheckpointManagerOptions(max_to_keep=1, create=True),
    )
    best_mgr.save(best_step, args=ocp.args.StandardSave(best_host))
    best_mgr.wait_until_finished()
    (workdir / "best_info.json").write_text(
        json.dumps(
            {
                "best_step": best_step,
                "best_val_loss": best_val,
                "stopped_step": int(stopped_step),
                "early_stopping_triggered": triggered,
                "wallclock_seconds": time.monotonic() - t_start,
                "param_count": param_count,
            },
            indent=1,
        )
    )
    metrics_logger.close()
    log.info(
        "done; best val %.6f at step %d, checkpoints in %s",
        best_val,
        best_step,
        workdir / "checkpoints",
    )
    return workdir


@hydra.main(config_path=str(ROOT / "configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    train(cfg)


if __name__ == "__main__":
    main()
