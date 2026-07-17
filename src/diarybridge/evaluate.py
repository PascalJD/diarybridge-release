from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import hydra
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from omegaconf import DictConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from diarybridge.baselines.data_io import Artifacts as IoArtifacts  # noqa: E402
from diarybridge.data.encode import Artifacts, load_artifacts  # noqa: E402
from diarybridge.eval.canonicalize import read_counts, structure_mask  # noqa: E402
from diarybridge.eval.metrics import (  # noqa: E402
    EvalConfig,
    compute_all,
    count_distribution,
    field_distribution,
)
from diarybridge.model.sampling import (  # noqa: E402
    StructureSpec,
    make_sampler_fns,
    sample,
)
from diarybridge.sample import build_from_artifacts, restore_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger(__name__)

TEST_COLOR = "#2a78d6"
GEN_COLOR = "#1baf7a"

OVERVIEW_KEYS = (
    "meta.n_samples",
    "feasibility.count_pad_row_rate",
    "feasibility.illegal_token_rate",
    "feasibility.phantom_cotraveler_rate",
    "fit.tvd_mean.overall",
    "fit.srmse_mean",
    "joint.travel_consistency",
    "diversity.novelty",
    "diversity.unique_rate",
    "privacy.dcr_p5",
)

REPAIR_KEYS = (
    "repair.rows_repaired",
    "repair.count_clamped",
    "repair.count_invalid",
    "repair.count_t_orphan",
    "repair.pad_written",
    "repair.to_missing",
    "repair.cell_change_rate",
)


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)


def compare_bars(
    path: Path, labels: list[str], p_test: np.ndarray, p_gen: np.ndarray, title: str
) -> None:
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(4.0, 0.5 * len(labels) + 2.0), 3.2), dpi=150)
    ax.bar(x - 0.21, p_test, width=0.38, color=TEST_COLOR, label="test")
    ax.bar(x + 0.21, p_gen, width=0.38, color=GEN_COLOR, label="generated")
    ax.set_xticks(x, labels, rotation=45 if len(labels) > 10 else 0, fontsize=8)
    ax.set_ylabel("share")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def compare_steps(
    path: Path, p_test: np.ndarray, p_gen: np.ndarray, title: str, xlabel: str
) -> None:
    x = np.arange(len(p_test))
    fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=150)
    ax.step(x, p_test, where="mid", color=TEST_COLOR, linewidth=2, label="test")
    ax.step(x, p_gen, where="mid", color=GEN_COLOR, linewidth=2, label="generated")
    ax.set_xticks(
        x[::8], [f"{int(v * 24 / len(p_test)):02d}:00" for v in x[::8]], fontsize=8
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load_generated(cfg: DictConfig, mode: str) -> np.ndarray:
    base = ROOT / str(cfg.paths.output_dir) / "samples"
    for name in (f"md4_{mode}", mode):
        path = base / name / "samples_tokens.npy"
        if path.exists():
            return np.load(path)
    raise FileNotFoundError(
        f"no samples for mode {mode!r} under {base}; run "
        f"`python -m diarybridge.sample sampling.mode={mode}`"
    )


def completion_demo(
    cfg: DictConfig,
    core_artifacts: Artifacts,
    io_artifacts: IoArtifacts,
    struct: StructureSpec,
    test_tokens: np.ndarray,
) -> dict[str, float]:
    model, _ = build_from_artifacts(cfg, core_artifacts)
    params, _ = restore_params(cfg, model, core_artifacts.encoded[:2])
    fns = make_sampler_fns(model)
    n = min(int(cfg.eval.completion_households), test_tokens.shape[0])
    rows = test_tokens[:n]
    trip_section = np.zeros(io_artifacts.length, dtype=bool)
    trip_section[io_artifacts.trip_pos.reshape(-1)] = True
    trip_section[io_artifacts.count_t_pos] = True
    batch_size = min(int(cfg.sampling.batch_size), n)
    num_steps = int(cfg.eval.completion_num_steps)
    completed = []
    rng = jax.random.fold_in(jax.random.PRNGKey(int(cfg.seed)), 2)
    for b in range(math.ceil(n / batch_size)):
        chunk = rows[b * batch_size : (b + 1) * batch_size]
        pad_rows = np.zeros(
            (batch_size - chunk.shape[0], chunk.shape[1]), dtype=chunk.dtype
        )
        batch = np.concatenate([chunk, pad_rows]) if pad_rows.shape[0] else chunk
        observed_mask = np.broadcast_to(~trip_section, batch.shape)
        z = sample(
            fns,
            struct,
            params,
            jax.random.fold_in(rng, b),
            jnp.asarray(batch),
            jnp.asarray(observed_mask),
            "count_first",
            num_steps,
            int(cfg.sampling.phase1_steps),
        )
        completed.append(np.asarray(z)[: chunk.shape[0]])
    done = np.concatenate(completed)
    orig_active = structure_mask(read_counts(rows, io_artifacts), io_artifacts)
    out: dict[str, float] = {}
    for j, key in enumerate(io_artifacts.trip_keys):
        cols = io_artifacts.trip_pos[:, :, j].reshape(-1)
        realized = orig_active[:, cols]
        matches = (done[:, cols] == rows[:, cols])[realized]
        out[key] = float(matches.mean()) if matches.size else float("nan")
    ct = io_artifacts.count_t_pos
    out["trip_counts_exact"] = float((done[:, ct] == rows[:, ct]).all(axis=1).mean())
    return out


def _fmt(v: Any, decimals: int = 4) -> str:
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def _metric_table(
    results: dict[str, dict[str, Any]], keys: tuple[str, ...], modes: list[str]
) -> list[str]:
    lines = ["| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for key in keys:
        lines.append(
            f"| {key} | "
            + " | ".join(_fmt(results[m].get(key, "")) for m in modes)
            + " |"
        )
    return lines


def run(cfg: DictConfig) -> None:
    core_artifacts = load_artifacts(ROOT / str(cfg.paths.processed_dir))
    io_artifacts = IoArtifacts.load(ROOT / str(cfg.paths.processed_dir))
    struct = StructureSpec.from_field_spec(core_artifacts.field_spec)
    ecfg = EvalConfig.from_mapping(cfg.eval.metrics)
    test_tokens = io_artifacts.split_tokens("test")

    modes = [str(m) for m in cfg.eval.test_modes]
    generated = {mode: load_generated(cfg, mode) for mode in modes}
    primary = modes[0]

    results = {
        mode: compute_all(gen, io_artifacts, ecfg) for mode, gen in generated.items()
    }
    for mode in modes:
        rate = float(results[mode]["feasibility.count_pad_row_rate"])
        log.info("%s: count/PAD row violation rate %.4f", mode, rate)
        if mode == "count_first" and rate != 0.0:
            raise AssertionError(f"count_first violation rate {rate} != 0")
        if mode == "count_first" and int(results[mode]["repair.rows_repaired"]) != 0:
            log.warning(
                "count_first samples required canonicalization repairs: %s",
                {k: results[mode][k] for k in REPAIR_KEYS},
            )

    out_dir = (ROOT / str(cfg.paths.output_dir) / "eval").resolve()
    figs = out_dir / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    lines = ["# DiaryBridge evaluation", ""]
    lines += [
        f"Test households: {test_tokens.shape[0]}. "
        f"Metrics via `diarybridge.eval.metrics.compute_all` "
        f"(shared with `diarybridge.eval.compare`).",
        "",
    ]

    lines += ["## Overview", ""]
    lines += _metric_table(results, OVERVIEW_KEYS, modes)
    lines += [""]

    lines += ["## Per-field marginal total variation distance", ""]
    field_keys = (
        io_artifacts.hh_keys
        + io_artifacts.veh_keys
        + io_artifacts.person_keys
        + io_artifacts.trip_keys
    )
    lines += ["| field | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    tvd_rows = [
        (key, [float(results[m][f"fit.tvd.{key}"]) for m in modes])
        for key in field_keys
    ]
    for key, row in sorted(tvd_rows, key=lambda r: -max(r[1])):
        lines += [f"| {key} | " + " | ".join(_fmt(v) for v in row) + " |"]
    lines += [
        "| **mean** | "
        + " | ".join(
            f"**{_fmt(float(results[m]['fit.tvd_mean.overall']))}**" for m in modes
        )
        + " |",
        "",
    ]

    lines += ["## Structure distributions", ""]
    for which in ("n_persons", "n_vehicles", "n_trips"):
        support, p_t = count_distribution(test_tokens, io_artifacts, which)
        _, p_g = count_distribution(generated[primary], io_artifacts, which)
        name = f"{which}_distribution"
        compare_bars(
            figs / f"{name}.png",
            [str(int(v)) for v in support],
            p_t,
            p_g,
            f"{which} (test vs {primary})",
        )
        lines += [
            f"  ![{name}](figs/{name}.png)",
        ]
    lines += [""]

    dep_key = "trip.departure_time_hhmm"
    n_bins = io_artifacts.field_ids[dep_key].shape[0]
    _, p_t = field_distribution(test_tokens, io_artifacts, dep_key)
    _, p_g = field_distribution(generated[primary], io_artifacts, dep_key)
    compare_steps(
        figs / "departure_time.png",
        p_t[:n_bins],
        p_g[:n_bins],
        f"departure time (test vs {primary})",
        "time of day",
    )
    lines += [
        "## Departure-time distribution",
        "",
        "![departure_time](figs/departure_time.png)",
        "",
    ]

    lines += ["## Bivariate SRMSE", ""]
    srmse_keys = tuple(
        f"fit.srmse.{'__x__'.join(cell_set)}" for cell_set in ecfg.srmse_cells
    )
    lines += _metric_table(results, srmse_keys, modes)
    lines += [""]

    lines += ["## Diversity, privacy, repair", ""]
    lines += _metric_table(
        results,
        (
            "diversity.novelty",
            "diversity.unique_rate",
            "diversity.sampling_zero_recovery",
            "privacy.dcr_mean",
            "privacy.dcr_p5",
        )
        + REPAIR_KEYS,
        modes,
    )
    lines += [""]

    lines += ["## Conditional completion (all trip blocks masked)", ""]
    completion = completion_demo(cfg, core_artifacts, io_artifacts, struct, test_tokens)
    lines += ["| metric | value |", "|---|---|"]
    for key, value in completion.items():
        lines += [f"| {key} | {_fmt(value)} |"]
    lines += [""]

    report = out_dir / "report.md"
    report.write_text("\n".join(lines) + "\n")
    log.info("wrote %s", report)


@hydra.main(config_path=str(ROOT / "configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run(cfg)


if __name__ == "__main__":
    main()
