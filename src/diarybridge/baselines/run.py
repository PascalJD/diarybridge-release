from __future__ import annotations

import logging
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from diarybridge.baselines.data_io import Artifacts, write_samples
from diarybridge.baselines.protocol import Synthesizer

ROOT = Path(__file__).resolve().parents[3]


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def run(cfg: DictConfig) -> Path:
    if cfg.action not in ("fit", "sample", "fit_sample"):
        raise ValueError(f"unknown action: {cfg.action!r}")

    artifacts = Artifacts.load(_resolve(cfg.processed_dir))
    synth = hydra.utils.instantiate(cfg.baseline.impl)
    if not isinstance(synth, Synthesizer):
        raise TypeError(f"{type(synth)!r} does not implement Synthesizer")

    ckpt_dir = _resolve(cfg.output_dir) / "baselines" / cfg.baseline.name
    sample_dir = _resolve(cfg.output_dir) / "samples" / cfg.baseline.name

    fit_seconds: float | None = None
    sample_seconds: float | None = None

    if cfg.action in ("fit", "fit_sample"):
        start = time.perf_counter()
        synth.fit(artifacts, cfg.split)
        fit_seconds = time.perf_counter() - start
        synth.save(ckpt_dir)

    if cfg.action in ("sample", "fit_sample"):
        if cfg.action == "sample":
            synth.load(ckpt_dir)
        start = time.perf_counter()
        tokens = synth.sample(int(cfg.n_samples), int(cfg.seed))
        sample_seconds = time.perf_counter() - start
        assert tokens.shape == (int(cfg.n_samples), artifacts.length)
        assert tokens.dtype == np.int32

        fit_info = getattr(synth, "fit_info", {})
        meta = {
            "method": cfg.baseline.name,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "n": int(cfg.n_samples),
            "seed": int(cfg.seed),
            "split": cfg.split,
            "fit_seconds": fit_seconds,
            "sample_seconds": sample_seconds,
            "notes": fit_info.get("notes", ""),
            "fit_info": fit_info,
        }
        write_samples(sample_dir, tokens, meta)

    logging.getLogger(__name__).info(
        "baseline=%s action=%s n=%d seed=%d fit_seconds=%s sample_seconds=%s",
        cfg.baseline.name,
        cfg.action,
        int(cfg.n_samples),
        int(cfg.seed),
        fit_seconds,
        sample_seconds,
    )

    return sample_dir


@hydra.main(
    version_base=None, config_path=str(ROOT / "configs"), config_name="baselines"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
