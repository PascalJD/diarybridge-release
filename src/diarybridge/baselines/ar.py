from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from omegaconf import DictConfig, OmegaConf

from diarybridge.baselines.data_io import Artifacts
from diarybridge.data.encode import load_artifacts
from diarybridge.model.ar import ARModel, build_ar_model, make_ar_sampler
from diarybridge.model.sampling import StructureSpec
from diarybridge.train import train as run_training

ROOT = Path(__file__).resolve().parents[3]


def restore_best(
    model: ARModel, workdir: Path, sample_batch: np.ndarray, use_ema: bool
) -> tuple[Any, int]:
    best_dir = workdir / "best"
    mgr = ocp.CheckpointManager(best_dir)
    step = mgr.latest_step()
    if step is None:
        raise FileNotFoundError(f"no best checkpoint in {best_dir}; fit() first")

    def init() -> Any:
        return model.init({"params": jax.random.PRNGKey(0)}, jnp.asarray(sample_batch))

    abstract_params = jax.eval_shape(init)["params"]
    restored = mgr.restore(
        step,
        args=ocp.args.StandardRestore(
            {"params": abstract_params, "ema_params": abstract_params, "step": 0}
        ),
    )
    return restored["ema_params" if use_ema else "params"], int(step)


class ARSynthesizer:
    def __init__(
        self,
        model: Any,
        training: Any,
        sampling: Any,
        processed_dir: str,
        workdir: str,
        seed: int = 0,
    ) -> None:
        self._model_cfg = OmegaConf.create(OmegaConf.to_container(model, resolve=True))
        self._training_cfg = OmegaConf.create(
            OmegaConf.to_container(training, resolve=True)
        )
        self._sampling_cfg = OmegaConf.create(
            OmegaConf.to_container(sampling, resolve=True)
        )
        self._processed_dir = str(processed_dir)
        self._workdir = str(workdir)
        self._seed = int(seed)
        self._trained_workdir: Path | None = None
        self.fit_info: dict[str, Any] = {}
        if str(self._model_cfg.get("objective", "diffusion")) != "ar":
            raise ValueError("ARSynthesizer requires a model config with objective: ar")

    def _train_cfg(self) -> DictConfig:
        training = OmegaConf.to_container(self._training_cfg, resolve=True)
        training["workdir"] = self._workdir
        return OmegaConf.create(
            {
                "seed": self._seed,
                "paths": {"processed_dir": self._processed_dir},
                "model": OmegaConf.to_container(self._model_cfg, resolve=True),
                "training": training,
                "sampling": OmegaConf.to_container(self._sampling_cfg, resolve=True),
            }
        )

    def fit(self, artifacts: Artifacts, split: str) -> None:
        if split != "train":
            raise ValueError(
                "ARSynthesizer trains on the train split via diarybridge.train"
            )
        spec_path = (ROOT / self._processed_dir) / "field_spec.json"
        length = int(json.loads(spec_path.read_text())["length"])
        if length != artifacts.length:
            raise ValueError(
                f"processed_dir {self._processed_dir} has length {length}, "
                f"but artifacts have {artifacts.length}"
            )
        cfg = self._train_cfg()
        self._trained_workdir = run_training(cfg)
        info = json.loads((self._trained_workdir / "best_info.json").read_text())
        self.fit_info = {
            "method": "ar",
            "objective": "ar",
            "split": split,
            "n_train": len(artifacts.split_indices(split)),
            "best_step": info["best_step"],
            "best_val_loss": info["best_val_loss"],
            "param_count": info["param_count"],
            "early_stopping_triggered": info["early_stopping_triggered"],
            "structural_consistency": "by_construction",
            "notes": (
                "left-to-right AR over the canonical encoding, capacity-matched to "
                "model=selected; completion mode is the biased observed-left heuristic"
            ),
        }

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._trained_workdir is None:
            raise RuntimeError("fit() or load() before sample()")
        artifacts = load_artifacts(ROOT / self._processed_dir)
        struct = StructureSpec.from_field_spec(artifacts.field_spec)
        model = build_ar_model(
            self._model_cfg,
            artifacts.vocab.size,
            struct.seq_len,
            artifacts.legality_mask,
            struct.field_ids,
            struct.num_field_ids,
        )
        params, step = restore_best(
            model,
            self._trained_workdir,
            artifacts.encoded[:2],
            bool(self._sampling_cfg.get("use_ema", True)),
        )
        sampler = make_ar_sampler(
            model,
            struct,
            artifacts.vocab.missing_id,
            bool(self._sampling_cfg.get("suppress_missing", False)),
        )
        batch_size = min(int(self._sampling_cfg.get("batch_size", 256)), n)
        temperature = float(self._sampling_cfg.get("temperature", 1.0))
        observed = jnp.zeros((batch_size, struct.seq_len), dtype=jnp.int32)
        observed_mask = jnp.zeros((batch_size, struct.seq_len), dtype=bool)
        rng = jax.random.PRNGKey(int(seed))
        chunks = []
        for b in range(math.ceil(n / batch_size)):
            z = sampler(
                params, jax.random.fold_in(rng, b), observed, observed_mask, temperature
            )
            chunks.append(np.asarray(z))
        self.fit_info = {**self.fit_info, "checkpoint_step": step}
        return np.concatenate(chunks)[:n].astype(np.int32)

    def save(self, path: Path) -> None:
        if self._trained_workdir is None:
            raise RuntimeError("nothing to save; fit() first")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "workdir": str(self._trained_workdir),
            "model": OmegaConf.to_container(self._model_cfg, resolve=True),
            "training": OmegaConf.to_container(self._training_cfg, resolve=True),
            "sampling": OmegaConf.to_container(self._sampling_cfg, resolve=True),
            "processed_dir": self._processed_dir,
            "seed": self._seed,
            "fit_info": self.fit_info,
        }
        (path / "ar_info.json").write_text(json.dumps(payload, indent=1))

    def load(self, path: Path) -> None:
        payload = json.loads((Path(path) / "ar_info.json").read_text())
        self._model_cfg = OmegaConf.create(payload["model"])
        self._training_cfg = OmegaConf.create(payload["training"])
        self._sampling_cfg = OmegaConf.create(payload["sampling"])
        self._processed_dir = str(payload["processed_dir"])
        self._seed = int(payload["seed"])
        self._trained_workdir = Path(payload["workdir"])
        self.fit_info = dict(payload["fit_info"])
