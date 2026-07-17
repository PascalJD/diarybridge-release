from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from diarybridge.baselines.data_io import Artifacts

_MAX_CONSTANT_DISPLAY = 50


def _import_ctgan() -> tuple[Any, Any]:
    try:
        import ctgan as ctgan_pkg
        import torch as torch_pkg
    except ImportError as e:
        raise ImportError(
            "ctgan is required for the ctgan baseline: uv sync --extra baselines"
        ) from e
    return ctgan_pkg, torch_pkg


def _tokens_to_frame(tokens: np.ndarray, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(tokens.astype(str), columns=columns).astype(object)


def _drop_constants(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    constants: dict[str, str] = {}
    for col in df.columns:
        if df[col].nunique(dropna=False) == 1:
            constants[col] = df[col].iloc[0]
    if len(constants) == len(df.columns):
        raise RuntimeError("all columns are constant; cannot fit CTGAN")
    dropped = df.drop(columns=list(constants))
    return dropped, constants


def _restore_constants(
    df: pd.DataFrame, constants: dict[str, str], columns: list[str]
) -> pd.DataFrame:
    out = df.copy()
    for col, value in constants.items():
        out[col] = value
    return out[columns]


class CTGANSynthesizer:
    def __init__(
        self,
        *,
        epochs: int = 100,
        batch_size: int = 500,
        embedding_dim: int = 128,
        generator_dim: list[int] | None = None,
        discriminator_dim: list[int] | None = None,
        pac: int = 10,
        cuda: bool = False,
        drop_constant_columns: bool = True,
        verbose: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_size % pac != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be a multiple of pac ({pac}): "
                "CTGAN's discriminator packs rows in groups of size pac within each "
                "batch, and a non-multiple batch_size fails deep inside training with "
                "a bare assertion instead of a clear error"
            )
        self.epochs = epochs
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        self.generator_dim = (
            list(generator_dim) if generator_dim is not None else [256, 256]
        )
        self.discriminator_dim = (
            list(discriminator_dim) if discriminator_dim is not None else [256, 256]
        )
        self.pac = pac
        self.cuda = cuda
        self.drop_constant_columns = drop_constant_columns
        self.verbose = verbose
        self.seed = seed

        self._model: Any = None
        self._columns: list[str] | None = None
        self._constants: dict[str, str] = {}
        self._ctgan_version = "unknown"
        self._torch_version = "unknown"
        self.fit_info: dict[str, object] = {}

    def _config(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "embedding_dim": self.embedding_dim,
            "generator_dim": list(self.generator_dim),
            "discriminator_dim": list(self.discriminator_dim),
            "pac": self.pac,
            "cuda": self.cuda,
            "drop_constant_columns": self.drop_constant_columns,
            "verbose": self.verbose,
            "seed": self.seed,
            "columns": list(self._columns) if self._columns is not None else [],
            "constants": dict(self._constants),
            "ctgan_version": self._ctgan_version,
            "torch_version": self._torch_version,
        }

    def fit(self, artifacts: Artifacts, split: str) -> None:
        ctgan_pkg, torch_pkg = _import_ctgan()

        tokens = artifacts.split_tokens(split)
        n_train, length = tokens.shape
        columns = [f"p{i:03d}" for i in range(length)]
        df = _tokens_to_frame(tokens, columns)

        if self.drop_constant_columns:
            fit_df, constants = _drop_constants(df)
        else:
            fit_df, constants = df, {}

        # Seed torch first (generator/discriminator weight init happens on
        # CTGAN() construction and reads the global torch RNG), then hand the
        # model its own generator via set_random_state for the training loop.
        torch_pkg.manual_seed(self.seed)

        # `cuda=` is the kwarg name our own config surface commits to; installed
        # ctgan 0.11.1 accepts it only as a deprecated alias for `enable_gpu` and
        # warns on every call. Filtered narrowly by exact message so any other
        # FutureWarning still surfaces.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*`cuda` parameter is deprecated.*",
                category=FutureWarning,
            )
            model = ctgan_pkg.CTGAN(
                embedding_dim=self.embedding_dim,
                generator_dim=tuple(self.generator_dim),
                discriminator_dim=tuple(self.discriminator_dim),
                batch_size=self.batch_size,
                epochs=self.epochs,
                pac=self.pac,
                cuda=self.cuda,
                verbose=self.verbose,
            )

        if hasattr(model, "set_random_state"):
            model.set_random_state(self.seed)
            seed_path = "set_random_state"
        else:
            np.random.seed(self.seed)
            seed_path = "np.random.seed"

        model.fit(fit_df, discrete_columns=list(fit_df.columns))

        self._model = model
        self._columns = columns
        self._constants = constants
        self._ctgan_version = getattr(ctgan_pkg, "__version__", "unknown")
        self._torch_version = getattr(torch_pkg, "__version__", "unknown")

        last_losses: list[dict[str, float]] | None = None
        loss_values = getattr(model, "loss_values", None)
        if loss_values is not None and len(loss_values):
            last_losses = [
                {str(k): float(v) for k, v in row.items()}
                for row in loss_values.tail(5).to_dict(orient="records")
            ]

        self.fit_info = {
            "method": "ctgan",
            "n_train": int(n_train),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "pac": self.pac,
            "embedding_dim": self.embedding_dim,
            "n_columns": length,
            "n_constant_columns": len(constants),
            "constant_columns": list(constants.keys())[:_MAX_CONSTANT_DISPLAY],
            "ctgan_version": self._ctgan_version,
            "torch_version": self._torch_version,
            "cuda": self.cuda,
            "seed_path": seed_path,
            "notes": (
                f"flat-vector baseline: {length} independent categorical columns under "
                "aggressive caps — the configuration the paper critiques"
            ),
        }
        if last_losses is not None:
            self.fit_info["last_losses"] = last_losses

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._model is None or self._columns is None:
            raise RuntimeError("not fitted")
        _, torch_pkg = _import_ctgan()

        if hasattr(self._model, "set_random_state"):
            self._model.set_random_state(seed)
        else:
            torch_pkg.manual_seed(seed)

        out = self._model.sample(n)
        out = _restore_constants(out, self._constants, self._columns)
        return out.astype(np.int64).to_numpy().astype(np.int32)

    def save(self, path: Path) -> None:
        if self._model is None or self._columns is None:
            raise RuntimeError("not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._model.save(str(path / "ctgan.pt"))
        (path / "config.json").write_text(json.dumps(self._config()))
        (path / "fit_info.json").write_text(json.dumps(self.fit_info))

    def load(self, path: Path) -> None:
        ctgan_pkg, torch_pkg = _import_ctgan()
        path = Path(path)
        config = json.loads((path / "config.json").read_text())

        self.epochs = int(config["epochs"])
        self.batch_size = int(config["batch_size"])
        self.embedding_dim = int(config["embedding_dim"])
        self.generator_dim = list(config["generator_dim"])
        self.discriminator_dim = list(config["discriminator_dim"])
        self.pac = int(config["pac"])
        self.cuda = bool(config["cuda"])
        self.drop_constant_columns = bool(config["drop_constant_columns"])
        self.verbose = bool(config["verbose"])
        self.seed = int(config["seed"])

        self._columns = list(config["columns"])
        self._constants = dict(config["constants"])
        self._ctgan_version = config.get("ctgan_version", "unknown")
        self._torch_version = config.get("torch_version", "unknown")

        installed_version = getattr(ctgan_pkg, "__version__", "unknown")
        if self._ctgan_version != installed_version:
            warnings.warn(
                f"checkpoint was saved with ctgan=={self._ctgan_version}, but "
                f"ctgan=={installed_version} is installed; sampling behavior may differ",
                stacklevel=2,
            )

        model = ctgan_pkg.CTGAN.load(str(path / "ctgan.pt"))
        # CTGAN.load() always re-probes for a GPU/MPS device regardless of the
        # enable_gpu/cuda setting baked into the saved model, so a checkpoint
        # fit with cuda=False on a machine with an available MPS/CUDA device
        # would silently resume on that device. Force it back to match our
        # own cuda config for reproducible sampling.
        if not self.cuda:
            model.set_device(torch_pkg.device("cpu"))
        self._model = model

        self.fit_info = json.loads((path / "fit_info.json").read_text())
