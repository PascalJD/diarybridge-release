from __future__ import annotations

import csv
import dataclasses
import datetime
import glob
import hashlib
import json
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import numpy as np
from omegaconf import DictConfig, OmegaConf

from diarybridge.baselines.data_io import Artifacts
from diarybridge.eval.metrics import (
    EvalConfig,
    compute_all,
    dcr,
    joint_travel_consistency,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]

SECTION_ORDER = (
    "meta",
    "feasibility",
    "fit",
    "joint",
    "diversity",
    "privacy",
    "repair",
)

_OVERVIEW_KEYS = (
    "feasibility.count_pad_row_rate",
    "feasibility.illegal_token_rate",
    "fit.tvd_mean.overall",
    "fit.srmse_mean",
    "diversity.novelty",
    "privacy.dcr_p5",
)

_FEASIBILITY_KEYS = (
    "feasibility.count_pad_row_rate",
    "feasibility.count_pad_row_rate_n",
    "feasibility.illegal_token_rate",
    "feasibility.illegal_token_rate_n",
    "feasibility.chronology_violation_rate",
    "feasibility.chronology_violation_rate_n",
    "feasibility.od_chain_violation_rate",
    "feasibility.od_chain_violation_rate_n",
    "feasibility.phantom_cotraveler_rate",
    "feasibility.phantom_cotraveler_rate_n",
)

_DIVERSITY_PRIVACY_KEYS = (
    "diversity.novelty",
    "diversity.unique_rate",
    "diversity.sampling_zero_recovery",
    "diversity.sampling_zero_n",
    "privacy.dcr_mean",
    "privacy.dcr_p5",
    "privacy.dcr_min",
    "privacy.dcr_n",
)

_REPAIR_KEYS = (
    "repair.rows",
    "repair.rows_repaired",
    "repair.count_clamped",
    "repair.count_invalid",
    "repair.count_t_orphan",
    "repair.pad_written",
    "repair.to_missing",
    "repair.cells_changed",
    "repair.cell_change_rate",
)

_VIOLATION_RATE_KEYS = (
    "feasibility.count_pad_row_rate",
    "feasibility.illegal_token_rate",
    "feasibility.chronology_violation_rate",
    "feasibility.od_chain_violation_rate",
    "feasibility.phantom_cotraveler_rate",
)

_META_NOTE_KEYS = (
    "method",
    "n",
    "seed",
    "split",
    "fit_seconds",
    "sample_seconds",
    "notes",
)


@dataclass(frozen=True)
class MethodRun:
    name: str
    samples: np.ndarray
    meta: dict[str, Any]


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def discover_runs(glob_pattern: str) -> list[MethodRun]:
    runs: list[MethodRun] = []
    for d in sorted(glob.glob(glob_pattern)):
        p = Path(d)
        if not p.is_dir():
            warnings.warn(f"skipping {d}: not a directory", stacklevel=2)
            continue

        samples_path = p / "samples.npy"
        if not samples_path.exists():
            warnings.warn(f"skipping {d}: missing samples.npy", stacklevel=2)
            continue
        try:
            samples = np.load(samples_path)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"skipping {d}: failed to load samples.npy ({exc})", stacklevel=2
            )
            continue

        if not np.issubdtype(samples.dtype, np.integer):
            warnings.warn(f"skipping {d}: samples.npy is not int-typed", stacklevel=2)
            continue
        if samples.ndim != 2:
            warnings.warn(f"skipping {d}: samples.npy is not 2D", stacklevel=2)
            continue
        if samples.shape[0] < 1:
            warnings.warn(f"skipping {d}: samples.npy has zero rows", stacklevel=2)
            continue

        meta_path = p / "meta.json"
        if not meta_path.exists():
            warnings.warn(f"skipping {d}: missing meta.json", stacklevel=2)
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"skipping {d}: failed to parse meta.json ({exc})", stacklevel=2
            )
            continue
        if not isinstance(meta, dict):
            warnings.warn(
                f"skipping {d}: meta.json does not contain an object", stacklevel=2
            )
            continue

        runs.append(MethodRun(name=p.name, samples=samples, meta=meta))
    return runs


def _section(key: str) -> str:
    return key.split(".", 1)[0]


def leaderboard_columns(results: dict[str, dict[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for row in results.values():
        for k, v in row.items():
            if k == "privacy.dcr_hist" or isinstance(v, dict):
                continue
            keys.add(k)

    def _sort_key(k: str) -> tuple[int, str]:
        section = _section(k)
        idx = (
            SECTION_ORDER.index(section)
            if section in SECTION_ORDER
            else len(SECTION_ORDER)
        )
        return (idx, k)

    return sorted(keys, key=_sort_key)


def _format_value(v: Any, decimals: int) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def write_leaderboard(
    path: Path, results: dict[str, dict[str, Any]], decimals: int
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = leaderboard_columns(results)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *columns])
        for name in sorted(results):
            row = results[name]
            writer.writerow(
                [name, *(_format_value(row.get(col), decimals) for col in columns)]
            )


def _histogram_density(hist: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(hist["edges"], dtype=np.float64)
    counts = np.asarray(hist["counts"], dtype=np.float64)
    widths = np.diff(edges)
    total = counts.sum()
    if total > 0:
        density = counts / (total * widths)
    else:
        density = counts
    return edges[:-1], density


def make_figures(
    results: dict[str, dict[str, Any]],
    ref_hist: dict[str, list[float]],
    fig_dir: Path,
    ref_split: str = "test",
) -> list[Path]:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods = sorted(results)
    paths: list[Path] = []

    fig, ax = plt.subplots()
    scatter_methods: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    for m in methods:
        x = float(results[m].get("fit.tvd_mean.overall", float("nan")))
        y = float(results[m].get("diversity.novelty", float("nan")))
        if np.isnan(x) or np.isnan(y):
            continue
        scatter_methods.append(m)
        xs.append(x)
        ys.append(y)
    ax.scatter(xs, ys)
    for x, y, m in zip(xs, ys, scatter_methods, strict=True):
        ax.annotate(m, (x, y))
    ax.set_xlabel("fit.tvd_mean.overall")
    ax.set_ylabel("diversity.novelty")
    ax.set_ylim(-0.02, 1.05)
    p = fig_dir / "fit_vs_novelty.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots()
    n_bars = len(_VIOLATION_RATE_KEYS)
    x = np.arange(len(methods), dtype=np.float64)
    width = 0.8 / n_bars
    for i, key in enumerate(_VIOLATION_RATE_KEYS):
        vals = [float(results[m].get(key, 0.0)) for m in methods]
        ax.bar(x + i * width, vals, width, label=key.split(".", 1)[1])
    ax.set_xticks(x + width * (n_bars - 1) / 2)
    ax.set_xticklabels(methods)
    ax.set_ylabel("rate")
    ax.legend()
    p = fig_dir / "violation_rates.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots()
    for m in methods:
        hist = results[m].get("privacy.dcr_hist")
        if not hist:
            continue
        edges, density = _histogram_density(hist)
        ax.step(edges, density, where="post", label=m)
    ref_edges, ref_density = _histogram_density(ref_hist)
    ax.step(
        ref_edges,
        ref_density,
        where="post",
        color="black",
        linestyle="--",
        label=f"{ref_split} (reference)",
    )
    ax.set_xlabel("min normalized Hamming distance to train")
    ax.legend()
    p = fig_dir / "dcr_hist.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    return paths


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [_md_row(header), "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend(_md_row(r) for r in rows)
    return lines


def write_report(
    path: Path,
    results: dict[str, dict[str, Any]],
    metas: dict[str, dict[str, Any]],
    fig_paths: list[Path],
    ref: dict[str, float],
    artifacts: Artifacts,
    ref_split: str = "test",
    downstream_split: str | None = None,
) -> None:
    path = Path(path)
    methods = sorted(results)
    decimals = 4
    lines: list[str] = ["# Baseline comparison report", ""]

    lines.append("## Overview")
    lines.append("")
    header = ["method", "n", *(k.split(".", 1)[1] for k in _OVERVIEW_KEYS)]
    rows = []
    for m in methods:
        r = results[m]
        row = [m, _format_value(r.get("meta.n_samples"), decimals)]
        row.extend(_format_value(r.get(k), decimals) for k in _OVERVIEW_KEYS)
        rows.append(row)
    lines.extend(_md_table(header, rows))
    lines.append("")

    lines.append("## Per-field TVD")
    lines.append("")
    field_keys = (
        artifacts.hh_keys
        + artifacts.veh_keys
        + artifacts.person_keys
        + artifacts.trip_keys
    )
    header = ["field", *methods]
    rows = [
        [
            key,
            *(
                _format_value(results[m].get(f"fit.tvd.{key}"), decimals)
                for m in methods
            ),
        ]
        for key in field_keys
    ]
    lines.extend(_md_table(header, rows))
    lines.append("")

    lines.append("## Feasibility")
    lines.append("")
    header = ["metric", *methods]
    rows = [
        [key, *(_format_value(results[m].get(key), decimals) for m in methods)]
        for key in _FEASIBILITY_KEYS
    ]
    lines.extend(_md_table(header, rows))
    lines.append("")

    lines.append("## Diversity & privacy")
    lines.append("")
    header = ["metric", *methods, f"{ref_split}->train (reference)"]
    ref_cell = {"privacy.dcr_mean": ref.get("mean"), "privacy.dcr_p5": ref.get("p5")}
    rows = [
        [
            key,
            *(_format_value(results[m].get(key), decimals) for m in methods),
            _format_value(ref_cell.get(key), decimals),
        ]
        for key in _DIVERSITY_PRIVACY_KEYS
    ]
    lines.extend(_md_table(header, rows))
    lines.append("")

    if any(key in results[m] for m in methods for key in _DOWNSTREAM_KEYS):
        lines.append("## Downstream utility (TSTR)")
        lines.append("")
        lines.append(
            "Fit HistGradientBoostingClassifier on each method's samples, evaluate on the "
            f"real {downstream_split or ref_split} split; trtr rows are the "
            "fit-on-real-train reference and ratio rows are tstr/trtr."
        )
        lines.append("")
        header = ["metric", *methods]
        rows = [
            [key, *(_format_value(results[m].get(key), decimals) for m in methods)]
            for key in _DOWNSTREAM_KEYS
        ]
        lines.extend(_md_table(header, rows))
        lines.append("")

    lines.append("## Repair counts")
    lines.append("")
    header = ["metric", *methods]
    rows = [
        [key, *(_format_value(results[m].get(key), decimals) for m in methods)]
        for key in _REPAIR_KEYS
    ]
    lines.extend(_md_table(header, rows))
    lines.append("")

    lines.append("## Figures")
    lines.append("")
    for fp in fig_paths:
        name = Path(fp).name
        lines.append(f"![{Path(fp).stem}](figs/{name})")
    lines.append("")

    lines.append("## Method notes")
    lines.append("")
    for m in methods:
        meta = metas[m]
        lines.append(f"### {m}")
        lines.append("")
        for key in _META_NOTE_KEYS:
            lines.append(f"- **{key}**: {_format_value(meta.get(key), decimals)}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(meta.get("fit_info", {}), indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def aggregate_metric_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # multi-seed aggregation: identical values pass through, numeric ones become the
    # mean with a companion <key>_std column (sample std over seeds)
    out: dict[str, Any] = {}
    keys: dict[str, None] = {}
    for row in rows:
        keys.update(dict.fromkeys(row))
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if any(isinstance(v, dict) for v in values):
            out[key] = values[0]
            continue
        if all(v == values[0] for v in values):
            out[key] = values[0]
            continue
        numeric = [float(v) for v in values if isinstance(v, bool | int | float)]
        if len(numeric) != len(values):
            out[key] = values[0]
            continue
        out[key] = float(np.mean(numeric))
        out[f"{key}_std"] = float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0
    return out


_LATEX_SPECIALS = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def latex_escape(text: str) -> str:
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in str(text))


def _latex_cell(row: dict[str, Any], key: str, decimals: int = 4) -> str:
    value = row.get(key)
    if value is None:
        return "--"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        std = row.get(f"{key}_std")
        if isinstance(std, float):
            return f"${value:.{decimals}f} \\pm {std:.{decimals}f}$"
        return f"{value:.{decimals}f}"
    return latex_escape(str(value))


def _latex_fragment(
    header: list[str], rows: list[list[str]], provenance: str, note: str | None = None
) -> str:
    spec = "l" + "r" * (len(header) - 1)
    lines = [
        provenance,
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule"]
    if note:
        # self-labeling table note: the fragment carries its own provenance facts
        # (reference split, ceiling value) so they survive copy into the paper
        lines.append(
            f"\\multicolumn{{{len(header)}}}{{l}}{{\\footnotesize {note}}} \\\\"
        )
    lines += ["\\end{tabular}"]
    return "\n".join(lines) + "\n"


_LATEX_DIVERSITY_KEYS = (
    "diversity.novelty",
    "diversity.unique_rate",
    "diversity.sampling_zero_recovery",
    "privacy.dcr_mean",
    "privacy.dcr_p5",
    "privacy.dcr_min",
)

_DOWNSTREAM_KEYS = (
    "downstream.trip_mode_tstr_acc",
    "downstream.trip_mode_tstr_f1",
    "downstream.trip_mode_trtr_acc",
    "downstream.trip_mode_trtr_f1",
    "downstream.trip_mode_ratio_acc",
    "downstream.trip_mode_ratio_f1",
    "downstream.vehicle_count_tstr_acc",
    "downstream.vehicle_count_tstr_f1",
    "downstream.vehicle_count_trtr_acc",
    "downstream.vehicle_count_trtr_f1",
    "downstream.vehicle_count_ratio_acc",
    "downstream.vehicle_count_ratio_f1",
)

_LATEX_DOWNSTREAM_KEYS = (
    "downstream.trip_mode_tstr_acc",
    "downstream.trip_mode_tstr_f1",
    "downstream.trip_mode_trtr_acc",
    "downstream.trip_mode_ratio_acc",
    "downstream.vehicle_count_tstr_acc",
    "downstream.vehicle_count_tstr_f1",
    "downstream.vehicle_count_trtr_acc",
    "downstream.vehicle_count_ratio_acc",
)


def _provenance_comment(cfg: DictConfig) -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    payload = json.dumps(
        OmegaConf.to_container(cfg.compare, resolve=True), sort_keys=True
    )
    config_hash = hashlib.sha256(payload.encode()).hexdigest()[:12]
    stamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    return (
        f"% generated by diarybridge.eval.compare at {stamp}\n"
        f"% git {sha}, compare-config sha256:{config_hash}"
    )


def _metric_rows_fragment(
    results: dict[str, dict[str, Any]],
    keys: tuple[str, ...],
    provenance: str,
    note: str | None = None,
) -> str:
    methods = sorted(results)
    header = ["metric", *(latex_escape(m) for m in methods)]
    rows = [
        [latex_escape(key), *(_latex_cell(results[m], key) for m in methods)]
        for key in keys
    ]
    return _latex_fragment(header, rows, provenance, note=note)


def _completion_fragment(completion_csv: Path, provenance: str) -> str | None:
    # completion_csv may be a glob, incl. in directory components (per-seed CSVs
    # live at .../completion/seed*/completion.csv): cells that vary across seeds
    # render as mean +/- sample std, shared-fit rows (bn, nn — identical masks and
    # fits per run) collapse to a plain value
    if any(ch in str(completion_csv) for ch in "*?["):
        paths = [Path(p) for p in sorted(glob.glob(str(completion_csv)))]
    else:
        paths = [completion_csv] if completion_csv.exists() else []
    if not paths:
        warnings.warn(
            f"{completion_csv} missing; completion .tex fragment skipped "
            "(run python -m diarybridge.eval.completion first)",
            stacklevel=2,
        )
        return None
    acc: dict[tuple[str, str], list[float]] = {}
    nll: dict[tuple[str, str], list[float]] = {}
    scored: dict[tuple[str, str], list[float]] = {}
    patterns: dict[str, None] = {}
    methods: dict[str, None] = {}
    splits: dict[str, None] = {}
    for path in paths:
        with path.open() as f:
            records = list(csv.DictReader(f))
        split = next(
            (
                r["value"]
                for r in records
                if r["scope"] == "run" and r["name"] == "eval_split"
            ),
            None,
        )
        splits.setdefault(split or "UNRECORDED (pre-labeling CSV)")
        for r in records:
            if r["scope"] == "run":
                continue
            patterns.setdefault(r["pattern"])
            base = r["method"].split("[", 1)[0]
            if base != "nn" or "[" not in r["method"]:
                methods.setdefault(base)
            key = (r["pattern"], r["method"])
            if r["scope"] == "overall" and r["name"] == "accuracy" and r["value"]:
                acc.setdefault(key, []).append(float(r["value"]))
            if r["scope"] == "meta" and r["name"] == "nll" and r["value"]:
                nll.setdefault(key, []).append(float(r["value"]))
            if r["scope"] == "meta" and r["name"] == "n_scored" and r["value"]:
                scored.setdefault(key, []).append(float(r["value"]))

    def agg(values: list[float] | None) -> str:
        if not values:
            return "--"
        if len(values) == 1 or all(v == values[0] for v in values):
            return f"{values[0]:.4f}"
        return f"${np.mean(values):.4f} \\pm {np.std(values, ddof=1):.4f}$"

    def argmax_cell(p: str, m: str) -> str:
        key = (p, f"{m}[argmax]")
        if key not in acc:
            return "--"
        base_n = scored.get((p, m))
        arg_n = scored.get(key)
        cell = agg(acc.get(key))
        if base_n and arg_n and np.mean(arg_n) < np.mean(base_n):
            # partial-support marginal (e.g. BN): annotate coverage so the cell is
            # never read as a full-support accuracy
            return f"{cell} ({100.0 * np.mean(arg_n) / np.mean(base_n):.0f}\\%)"
        return cell

    # the paper table: sampled / marginal-argmax / NLL per method; the AR argmax
    # column stays "--" by construction (footnoted in the report template)
    header = ["pattern"]
    for m in methods:
        header += [
            f"{latex_escape(m)} sampled",
            f"{latex_escape(m)} argmax",
            f"{latex_escape(m)} NLL",
        ]
    rows = []
    for p in patterns:
        row = [latex_escape(p)]
        for m in methods:
            sampled_key = (
                (p, f"{m}[sampled]") if (p, f"{m}[sampled]") in acc else (p, m)
            )
            row += [
                agg(acc.get(sampled_key)),
                argmax_cell(p, m),
                agg(nll.get((p, m))),
            ]
        rows.append(row)
    seeds = (
        f"; mean $\\pm$ std over {len(paths)} seed runs where cells vary"
        if len(paths) > 1
        else ""
    )
    note = (
        f"Scored on the {'/'.join(splits)} split{seeds}. "
        "argmax = per-position marginal argmax of the one-shot predictive; "
        "partial-support cells show (coverage); AR argmax undefined by construction."
    )
    return _latex_fragment(header, rows, provenance, note=note)


def write_latex_tables(
    results: dict[str, dict[str, Any]],
    tables_dir: Path,
    completion_csv: Path,
    provenance: str,
    ref_split: str = "test",
    ref: dict[str, float] | None = None,
    downstream_split: str | None = None,
) -> list[Path]:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    dcr_note = None
    if ref is not None:
        dcr_note = (
            f"DCR reference ({ref_split}$\\to$train): "
            f"mean {float(ref['mean']):.4f}, p5 {float(ref['p5']):.4f}."
        )
    fragments = {
        "feasibility.tex": _metric_rows_fragment(
            results, _VIOLATION_RATE_KEYS, provenance
        ),
        "diversity_privacy.tex": _metric_rows_fragment(
            results, _LATEX_DIVERSITY_KEYS, provenance, note=dcr_note
        ),
    }
    completion = _completion_fragment(completion_csv, provenance)
    if completion is not None:
        fragments["completion.tex"] = completion
    if any(k in row for row in results.values() for k in _LATEX_DOWNSTREAM_KEYS):
        fragments["downstream.tex"] = _metric_rows_fragment(
            results,
            _LATEX_DOWNSTREAM_KEYS,
            provenance,
            note=(
                f"TSTR evaluated on the real {downstream_split or ref_split} split; "
                "ratio = TSTR/TRTR."
            ),
        )
    paths = []
    for name, text in fragments.items():
        path = tables_dir / name
        path.write_text(text)
        paths.append(path)
    return paths


def add_joint_ceiling(
    results: dict[str, dict[str, Any]],
    artifacts: Artifacts,
    ecfg: EvalConfig,
    ref_split: str = "test",
) -> dict[str, Any]:
    # ceiling from the real reference split under the configured rule: ratios are
    # never mixed across rules because both sides are scored in the same run
    jt = ecfg.joint_travel
    ceiling, ceiling_n = joint_travel_consistency(
        artifacts.split_tokens(ref_split),
        artifacts,
        jt.require_reciprocal,
        jt.mode_equal,
        jt.time_tolerance_bins,
    )
    for row in results.values():
        raw = row.get("joint.travel_consistency")
        row["joint.ceiling_test"] = ceiling
        row["joint.ceiling_test_n"] = ceiling_n
        row["joint.ceiling_split"] = ref_split
        row["joint.rule_require_reciprocal"] = jt.require_reciprocal
        row["joint.rule_mode_equal"] = jt.mode_equal
        row["joint.rule_time_tolerance_bins"] = jt.time_tolerance_bins
        row["joint.travel_consistency_ratio"] = (
            float(raw) / ceiling
            # ceiling_n == 0 means the (1.0, 0) sentinel: no measured ceiling, no ratio
            if isinstance(raw, int | float) and ceiling > 0 and ceiling_n > 0
            else None
        )
    return {
        "value": ceiling,
        "n": ceiling_n,
        "split": ref_split,
        "require_reciprocal": jt.require_reciprocal,
        "mode_equal": jt.mode_equal,
        "time_tolerance_bins": jt.time_tolerance_bins,
    }


def run_compare(cfg: DictConfig) -> Path:
    artifacts = Artifacts.load(_resolve(cfg.processed_dir))
    ref_split = str(cfg.compare.get("ref_split", "test"))

    pattern = str(_resolve(cfg.compare.samples_glob))
    all_runs = discover_runs(pattern)

    runs: list[MethodRun] = []
    for run in all_runs:
        if run.samples.shape[1] != artifacts.length:
            warnings.warn(
                f"skipping {run.name}: length mismatch (got {run.samples.shape[1]}, "
                f"expected {artifacts.length})",
                stacklevel=2,
            )
            continue
        runs.append(run)

    if not runs:
        raise RuntimeError(f"no valid sample runs found for pattern {pattern!r}")

    ecfg = EvalConfig.from_mapping(cfg.compare.metrics)

    ds_node = cfg.compare.get("downstream", None)
    dcfg = ds_ref = None
    downstream_metrics = None
    if ds_node is not None and bool(ds_node.get("enabled", False)):
        # scikit-learn lives in the optional baselines dependency group
        from diarybridge.eval.downstream import (
            DownstreamConfig,
            downstream_metrics,
            trtr_reference,
        )

        dcfg = DownstreamConfig.from_mapping(ds_node)
        if "eval_split" not in ds_node:
            dcfg = dataclasses.replace(dcfg, eval_split=ref_split)
        ds_ref = trtr_reference(artifacts, dcfg)

    ref = dcr(
        artifacts.split_tokens(ref_split),
        artifacts.split_tokens("train"),
        artifacts,
        ecfg.dcr_max_rows,
        ecfg.dcr_block_bytes,
        ecfg.seed,
        ecfg.dcr_bins,
    )

    results: dict[str, dict[str, Any]] = {}
    metas: dict[str, dict[str, Any]] = {}
    if bool(cfg.compare.get("multi_seed", False)):
        grouped: dict[str, list[MethodRun]] = {}
        for run in runs:
            grouped.setdefault(run.name, []).append(run)
        for name in sorted(grouped):
            group = grouped[name]
            per_seed = [
                compute_all(run.samples, artifacts, ecfg, ref_split=ref_split)
                for run in group
            ]
            if dcfg is not None:
                for r, run in zip(per_seed, group, strict=True):
                    r.update(downstream_metrics(run.samples, artifacts, dcfg, ds_ref))
            results[name] = aggregate_metric_dicts(per_seed)
            results[name]["meta.n_seeds"] = len(group)
            hists = [r.get("privacy.dcr_hist") for r in per_seed]
            if all(isinstance(h, dict) for h in hists) and all(
                h["edges"] == hists[0]["edges"] for h in hists
            ):
                results[name]["privacy.dcr_hist"] = {
                    "edges": hists[0]["edges"],
                    "counts": [
                        int(sum(c))
                        for c in zip(*(h["counts"] for h in hists), strict=True)
                    ],
                }
            metas[name] = {**group[0].meta, "n_seeds": len(group)}
    else:
        names = [run.name for run in runs]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise RuntimeError(
                f"duplicate sample dir basenames {duplicates} under {pattern!r}; "
                "set compare.multi_seed=true to aggregate seed runs instead of "
                "silently keeping the last one"
            )
        for run in sorted(runs, key=lambda r: r.name):
            results[run.name] = compute_all(
                run.samples, artifacts, ecfg, ref_split=ref_split
            )
            if dcfg is not None:
                results[run.name].update(
                    downstream_metrics(run.samples, artifacts, dcfg, ds_ref)
                )
            metas[run.name] = run.meta

    add_joint_ceiling(results, artifacts, ecfg, ref_split=ref_split)

    eval_dir = _resolve(cfg.compare.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    write_leaderboard(
        eval_dir / "leaderboard.csv", results, int(cfg.compare.round_decimals)
    )

    ref_edges = np.linspace(0.0, 1.0, ecfg.dcr_bins + 1)
    ref_hist = {
        "edges": [float(e) for e in ref_edges],
        "counts": [int(c) for c in ref.hist],
    }
    fig_paths = make_figures(results, ref_hist, eval_dir / "figs", ref_split=ref_split)

    downstream_split = dcfg.eval_split if dcfg is not None else None
    write_report(
        eval_dir / "report.md",
        results,
        metas,
        fig_paths,
        {"mean": ref.mean, "p5": ref.p5},
        artifacts,
        ref_split=ref_split,
        downstream_split=downstream_split,
    )

    if bool(cfg.compare.get("latex", False)):
        write_latex_tables(
            results,
            _resolve(str(cfg.compare.get("tables_dir", "outputs/eval/tables"))),
            _resolve(
                str(
                    cfg.compare.get(
                        "completion_csv", "outputs/completion/completion.csv"
                    )
                )
            ),
            _provenance_comment(cfg),
            ref_split=ref_split,
            ref={"mean": ref.mean, "p5": ref.p5},
            downstream_split=downstream_split,
        )

    return eval_dir


@hydra.main(
    version_base=None, config_path=str(ROOT / "configs"), config_name="baselines"
)
def main(cfg: DictConfig) -> None:
    run_compare(cfg)


if __name__ == "__main__":
    main()
