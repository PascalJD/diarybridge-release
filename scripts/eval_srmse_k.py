from __future__ import annotations

import argparse
import csv
import datetime
import glob as globmod
import hashlib
import logging
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from diarybridge.baselines.data_io import Artifacts, read_samples
from diarybridge.eval.canonicalize import canonicalize
from diarybridge.eval.compare import _latex_fragment, latex_escape
from diarybridge.eval.metrics import SRMSE_K_CAP, srmse_k

ROOT = Path(__file__).resolve().parents[1]

log = logging.getLogger(__name__)

PANEL_COLUMNS = (
    ("household", 1),
    ("household", 2),
    ("household", 3),
    ("household", 4),
    ("person", 1),
    ("person", 2),
    ("person", 3),
    ("person", 4),
    ("trip", 1),
    ("trip", 2),
    ("trip", 4),
)

# manuscript tab:srmse rows; ipf/ipu (train-controls) merge after bit-identity check
FRAGMENT_ROWS = (
    ("resample", ("resample",)),
    ("IPF/IPU (train controls)", ("ipf", "ipu")),
    ("BN", ("bn",)),
    ("VAE", ("vae",)),
    ("CTGAN", ("ctgan",)),
    ("AR", ("ar",)),
    ("DiaryBridge", ("md4_count_first",)),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--glob", default="outputs/samples/*", help="sample dirs (basename = method)"
    )
    p.add_argument("--ref-split", required=True, choices=("val", "test"))
    p.add_argument("--out", required=True)
    p.add_argument("--processed", default="data/processed/bmc_drop_t30")
    p.add_argument("--cap", type=int, default=SRMSE_K_CAP)
    p.add_argument(
        "--merge-leaderboard", default=None, help="add per-k columns to this CSV"
    )
    p.add_argument("--tex", action="store_true")
    p.add_argument(
        "--validate", action="store_true", help="run the val-split sanity checks"
    )
    return p.parse_args()


def sample_dirs(pattern: str) -> list[Path]:
    dirs = [Path(d) for d in sorted(globmod.glob(str(ROOT / pattern)))]
    return [d for d in dirs if (d / "samples.npy").exists()]


def compute_matrix(
    dirs: list[Path], artifacts: Artifacts, ref: np.ndarray, cap: int
) -> tuple[
    list[dict[str, object]], list[tuple[str, str, int]], dict[tuple[str, int], bytes]
]:
    rows: list[dict[str, object]] = []
    all_skips: list[tuple[str, str, int]] = []
    hashes: dict[tuple[str, int], bytes] = {}
    for d in dirs:
        method = d.name
        tokens, meta = read_samples(d)
        seed = int(meta.get("seed", -1))
        hashes[(method, seed)] = hashlib.sha256(
            np.ascontiguousarray(tokens).tobytes()
        ).digest()
        canon, _ = canonicalize(tokens, artifacts)
        per_subset, means, skips = srmse_k(canon, ref, artifacts, cap)
        # skips depend only on supports and the cap, so they are identical per dir
        all_skips = skips
        for key, value in per_subset.items():
            panel, k_tag, subset = key.split(".", 2)
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "panel": panel,
                    "k": int(k_tag[1:]),
                    "subset": subset,
                    "srmse": value,
                }
            )
        for panel_k, value in means.items():
            panel, k_tag = panel_k.split(".")
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "panel": panel,
                    "k": int(k_tag[1:]),
                    "subset": "__mean__",
                    "srmse": value,
                }
            )
        log.info(
            "%s seed %d: %d subsets, %d skipped",
            method,
            seed,
            len(per_subset),
            len(skips),
        )
    return rows, all_skips, hashes


def aggregate(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str, int], tuple[float, float]]:
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for r in rows:
        if r["subset"] != "__mean__":
            continue
        grouped[(str(r["method"]), str(r["panel"]), int(r["k"]))].append(
            float(r["srmse"])
        )
    return {
        key: (
            float(np.mean(vals)),
            float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        )
        for key, vals in grouped.items()
    }


def validate_val(
    agg: dict[tuple[str, str, int], tuple[float, float]],
    hashes: dict[tuple[str, int], bytes],
) -> list[str]:
    outcomes: list[str] = []
    ok = True
    for panel, ks in (
        ("household", (1, 2, 3, 4)),
        ("person", (1, 2, 3, 4)),
        ("trip", (1, 2)),
    ):
        means = [agg[("resample", panel, k)][0] for k in ks]
        monotone = all(a < b for a, b in zip(means, means[1:], strict=False))
        ok &= monotone
        outcomes.append(
            f"(a) resample {panel}: "
            + " < ".join(f"k{k}={m:.4f}" for k, m in zip(ks, means, strict=True))
            + (" MONOTONE" if monotone else " NOT MONOTONE — FAIL")
        )
    seeds = sorted({s for (m, s) in hashes if m == "ipf"})
    identical = bool(seeds) and all(
        hashes[("ipf", s)] == hashes[("ipu", s)] for s in seeds
    )
    ok &= identical
    outcomes.append(
        f"(b) ipf==ipu bit-identity over seeds {seeds}: {'PASS' if identical else 'FAIL'}"
    )
    if not ok:
        raise SystemExit("validation FAILED:\n" + "\n".join(outcomes))
    return outcomes


def fragment(
    agg: dict[tuple[str, str, int], tuple[float, float]],
    hashes: dict[tuple[str, int], bytes],
    ref_split: str,
    cap: int,
    skips: list[tuple[str, str, int]],
    provenance: str,
) -> str:
    seeds = sorted({s for (m, s) in hashes if m == "ipf"})
    if not all(hashes[("ipf", s)] == hashes[("ipu", s)] for s in seeds):
        raise SystemExit(
            "ipf/ipu train-controls samples are not bit-identical; refusing to merge"
        )
    header = ["method"] + [
        f"{panel.capitalize()} $k{{=}}{k}$" for panel, k in PANEL_COLUMNS
    ]
    rows = []
    present = {m for (m, _, _) in agg}
    for label, methods in FRAGMENT_ROWS:
        if methods[0] not in present:
            continue
        cells = [latex_escape(label)]
        for panel, k in PANEL_COLUMNS:
            got = agg.get((methods[0], panel, k))
            if got is None:
                cells.append("--")
            else:
                mean, std = got
                cells.append(
                    f"${mean:.3f} \\pm {std:.3f}$" if std > 0 else f"{mean:.3f}"
                )
        rows.append(cells)
    skip_txt = (
        "; skipped (cap): " + ", ".join(f"{p}:{s} ({c} cells)" for p, s, c in skips)
        if skips
        else "; no subset skipped"
    )
    note = (
        f"SRMSE over all size-$k$ attribute subsets per panel, full product cell space, "
        f"{ref_split} split, mean $\\pm$ std over 5 seeds; comparable within a column only. "
        f"Cell-count cap {cap}{skip_txt}. IPF/IPU merged (bit-identical under train controls)."
    )
    return _latex_fragment(header, rows, provenance, note=note)


def merge_leaderboard(
    path: Path, agg: dict[tuple[str, str, int], tuple[float, float]], decimals: int = 4
) -> None:
    with path.open(newline="") as f:
        table = list(csv.reader(f))
    header, data = table[0], table[1:]
    new_cols: list[str] = []
    for panel, k in PANEL_COLUMNS:
        new_cols += [f"fit.srmse_k.{panel}.k{k}", f"fit.srmse_k.{panel}.k{k}_std"]
    fresh = [c for c in new_cols if c not in header]
    out_rows = []
    for row in data:
        method = row[0]
        cells = dict(zip(header, row, strict=True))
        extras: list[str] = []
        for panel, k in PANEL_COLUMNS:
            got = agg.get((method, panel, k))
            pair = (
                ["", ""]
                if got is None
                else [f"{got[0]:.{decimals}f}", f"{got[1]:.{decimals}f}"]
            )
            base = f"fit.srmse_k.{panel}.k{k}"
            for col, value in zip((base, f"{base}_std"), pair, strict=True):
                if col in header:
                    # existing exported cells must be byte-unchanged: verify, never clobber
                    if cells[col] != value:
                        raise SystemExit(
                            f"{path}: {method} {col} {cells[col]!r} != {value!r}"
                        )
                else:
                    extras.append(value)
        out_rows.append(row + extras)
    if not fresh:
        return
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header + fresh)
        w.writerows(out_rows)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = parse_args()
    artifacts = Artifacts.load(ROOT / args.processed)
    ref = artifacts.split_tokens(args.ref_split)
    dirs = sample_dirs(args.glob)
    if not dirs:
        raise SystemExit(f"no sample dirs under {args.glob}")
    rows, skips, hashes = compute_matrix(dirs, artifacts, ref, args.cap)
    agg = aggregate(rows)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "srmse_k_per_subset.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["method", "seed", "panel", "k", "subset", "srmse"]
        )
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "skipped_subsets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "subset", "cells"])
        w.writerows(skips)
    log.info("per-subset CSV written; %d skipped subsets recorded", len(skips))

    if args.validate:
        outcomes = validate_val(agg, hashes)
        (out_dir / "validation.txt").write_text("\n".join(outcomes) + "\n")
        for line in outcomes:
            log.info("%s", line)

    if args.tex:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        stamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        provenance = (
            f"% generated by scripts/eval_srmse_k.py at {stamp}\n"
            f"% git {sha}, ref_split={args.ref_split}, cap={args.cap}"
        )
        (out_dir / "srmse_k.tex").write_text(
            fragment(agg, hashes, args.ref_split, args.cap, skips, provenance)
        )
        log.info("fragment written to %s", out_dir / "srmse_k.tex")

    if args.merge_leaderboard is not None:
        merge_leaderboard(ROOT / args.merge_leaderboard, agg)
        log.info("leaderboard columns merged into %s", args.merge_leaderboard)


if __name__ == "__main__":
    main()
