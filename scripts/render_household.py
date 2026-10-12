from __future__ import annotations

import argparse
import datetime
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from hydra import compose, initialize_config_dir

import diarybridge  # noqa: F401  (registers the variant_tag/intdiv resolvers)
from diarybridge.data.encode import decode_household, load_artifacts
from diarybridge.data.render import (
    bin_start_hhmm,
    load_label_maps,
    reciprocal_joint_pairs,
)
from diarybridge.data.schema import (
    EncodingSpec,
    FieldSpec,
    Household,
    Special,
    Value,
    bin_label,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

LEGEND_MD = "_— marks a [MISSING] or [NA] survey value._"
LEGEND_TEX = (
    r"\par\smallskip\noindent\footnotesize --- marks a [MISSING] or [NA] survey value."
)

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


def _co_j(spec: EncodingSpec) -> int:
    return [f.name for f in spec.trip_fields].index("co_travelers")


def _dep_j(spec: EncodingSpec) -> int:
    return [f.name for f in spec.trip_fields].index("departure_time_hhmm")


def co_labels(mask: Value) -> str:
    if isinstance(mask, Special):
        return "—"
    if mask == 0:
        return "none"
    return ", ".join(f"P{b + 1}" for b in range(mask.bit_length()) if (mask >> b) & 1)


def fmt(
    field: FieldSpec, v: Value, maps: dict[str, dict[int, str]], tex: bool = False
) -> str:
    if isinstance(v, Special):
        return "---" if tex else "—"
    if field.kind == "binned":
        text = bin_label(field, v)
    else:
        text = maps.get(f"{field.block}.{field.name}", {}).get(v, str(v))
    return latex_escape(text) if tex else text


def _trip_cells(
    spec: EncodingSpec, trip, maps: dict[str, dict[int, str]], tex: bool
) -> list[str]:
    dep = trip.values[_dep_j(spec)]
    dep_txt = (
        bin_start_hhmm(bin_label(spec.trip_fields[_dep_j(spec)], dep))
        if isinstance(dep, int)
        else ("---" if tex else "—")
    )
    o = fmt(spec.trip_fields[0], trip.values[0], maps, tex)
    d = fmt(spec.trip_fields[1], trip.values[1], maps, tex)
    mode = fmt(spec.trip_fields[2], trip.values[2], maps, tex)
    co = co_labels(trip.values[_co_j(spec)])
    if tex and co == "—":
        co = "---"
    arrow = r"$\to$" if tex else "→"
    return [dep_txt, f"{o} {arrow} {d}", mode, co]


def card_markdown(
    h: Household, spec: EncodingSpec, maps: dict[str, dict[int, str]], title: str
) -> str:
    lines = [f"# {title}", "", "## Household", ""]
    lines.append("| " + " | ".join(f.name for f in spec.hh_fields) + " |")
    lines.append("|" + "---|" * len(spec.hh_fields))
    lines.append(
        "| "
        + " | ".join(
            fmt(f, v, maps) for f, v in zip(spec.hh_fields, h.values, strict=True)
        )
        + " |"
    )
    lines += ["", "## Vehicles", ""]
    if h.vehicles:
        lines.append("| # | " + " | ".join(f.name for f in spec.vehicle_fields) + " |")
        lines.append("|---|" + "---|" * len(spec.vehicle_fields))
        for i, veh in enumerate(h.vehicles):
            cells = [
                fmt(f, v, maps)
                for f, v in zip(spec.vehicle_fields, veh.values, strict=True)
            ]
            lines.append(f"| {i + 1} | " + " | ".join(cells) + " |")
    else:
        lines.append("none")
    for i, p in enumerate(h.persons):
        attrs = ", ".join(
            f"{f.name} {fmt(f, v, maps)}"
            for f, v in zip(spec.person_fields, p.values, strict=True)
        )
        lines += ["", f"## Person {i + 1} — {attrs}", ""]
        if not p.trips:
            lines.append("no trips")
            continue
        lines.append("| # | departs | from → to | mode | co-travelers |")
        lines.append("|---|---|---|---|---|")
        for k, t in enumerate(p.trips):
            lines.append(
                f"| {k + 1} | " + " | ".join(_trip_cells(spec, t, maps, False)) + " |"
            )
    lines += ["", LEGEND_MD, ""]
    return "\n".join(lines)


def _tabular(header: list[str], rows: list[list[str]], colspec: str) -> list[str]:
    out = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    out.append(" & ".join(header) + r" \\")
    out.append(r"\midrule")
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def card_latex(
    h: Household,
    spec: EncodingSpec,
    maps: dict[str, dict[int, str]],
    title: str,
    provenance: str,
) -> str:
    lines = [
        provenance,
        rf"\noindent\textbf{{{latex_escape(title)}}}",
        r"\par\smallskip",
    ]
    lines += _tabular(
        [latex_escape(f.name.replace("_", " ")) for f in spec.hh_fields],
        [
            [
                fmt(f, v, maps, tex=True)
                for f, v in zip(spec.hh_fields, h.values, strict=True)
            ]
        ],
        "l" * len(spec.hh_fields),
    )
    if h.vehicles:
        lines += [r"\par\smallskip", r"\noindent\textbf{Vehicles}", r"\par"]
        lines += _tabular(
            ["\\#", *(latex_escape(f.name) for f in spec.vehicle_fields)],
            [
                [str(i + 1)]
                + [
                    fmt(f, v, maps, tex=True)
                    for f, v in zip(spec.vehicle_fields, veh.values, strict=True)
                ]
                for i, veh in enumerate(h.vehicles)
            ],
            "r" + "l" * len(spec.vehicle_fields),
        )
    for i, p in enumerate(h.persons):
        attrs = ", ".join(
            f"{latex_escape(f.name.replace('_', ' '))} {fmt(f, v, maps, tex=True)}"
            for f, v in zip(spec.person_fields, p.values, strict=True)
        )
        lines += [
            r"\par\smallskip",
            rf"\noindent\textbf{{Person {i + 1}}} ({attrs})",
            r"\par",
        ]
        if not p.trips:
            lines.append("no trips")
            continue
        lines += _tabular(
            ["\\#", "departs", r"from $\to$ to", "mode", "co-travelers"],
            [
                [str(k + 1), *_trip_cells(spec, t, maps, True)]
                for k, t in enumerate(p.trips)
            ],
            "rllll",
        )
    lines += [LEGEND_TEX, ""]
    return "\n".join(lines)


def render_timeline(
    h: Household, spec: EncodingSpec, out_path: Path, title: str
) -> None:
    dep_j, co_j = _dep_j(spec), _co_j(spec)
    dep_field = spec.trip_fields[dep_j]
    edges = [0.0, *dep_field.bin_edges, 1440.0]

    def dep_minutes(v: Value) -> float | None:
        if isinstance(v, Special):
            return None
        return (edges[v] + edges[v + 1]) / 2

    fig, ax = plt.subplots(figsize=(5.5, 0.6 + 0.5 * len(h.persons)))
    points: dict[tuple[int, int], tuple[float, float]] = {}
    for i, p in enumerate(h.persons):
        y = len(h.persons) - 1 - i
        ax.axhline(y, color="#e0e0e0", linewidth=0.8, zorder=1)
        for k, t in enumerate(p.trips):
            m = dep_minutes(t.values[dep_j])
            if m is None:
                continue
            points[(i, k)] = (m / 60.0, y)
            ax.plot(m / 60.0, y, "o", color="#1f3a6e", markersize=5, zorder=3)
    # link each reciprocal reference to the counterpart's time-nearest reciprocating trip
    for i, p in enumerate(h.persons):
        for k, t in enumerate(p.trips):
            m = t.values[co_j]
            if not isinstance(m, int) or m <= 0 or (i, k) not in points:
                continue
            for j in range(i + 1, len(h.persons)):
                if not (m >> j) & 1:
                    continue
                cands = [
                    length
                    for length, t2 in enumerate(h.persons[j].trips)
                    if isinstance(t2.values[co_j], int)
                    and (t2.values[co_j] >> i) & 1
                    and (j, length) in points
                ]
                if not cands:
                    continue
                length = min(
                    cands, key=lambda c: abs(points[(j, c)][0] - points[(i, k)][0])
                )
                (xa, ya), (xb, yb) = points[(i, k)], points[(j, length)]
                ax.plot(
                    [xa, xb],
                    [ya, yb],
                    color="#0e7c86",
                    linewidth=1.4,
                    linestyle=(0, (4, 2)),
                    zorder=2,
                )
                ax.plot(
                    [xa, xb], [ya, yb], "o", color="#0e7c86", markersize=5, zorder=3
                )
    ax.set_yticks(range(len(h.persons)))
    ax.set_yticklabels([f"P{len(h.persons) - int(y)}" for y in range(len(h.persons))])
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("departure time (h)", fontsize=8)
    ax.set_title(f"{title} — joint trips linked", fontsize=8)
    ax.tick_params(labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def select_index(households: list[Household], pick: str, seed: int, co_j: int) -> int:
    if pick == "joint":
        cands = [
            i
            for i, h in enumerate(households)
            if len(h.persons) >= 2 and reciprocal_joint_pairs(h, co_j)
        ]
    elif pick == "large":
        sizes = [
            (len(h.persons), sum(len(p.trips) for p in h.persons), len(h.vehicles))
            for h in households
        ]
        top = max(sizes)
        cands = [i for i, s in enumerate(sizes) if s == top]
    elif pick == "typical":
        keys = [
            (len(h.vehicles), len(h.persons), sum(len(p.trips) for p in h.persons))
            for h in households
        ]
        modal = Counter(keys).most_common(1)[0][0]
        cands = [i for i, k in enumerate(keys) if k == modal]
    else:
        raise ValueError(f"unknown pick: {pick!r}")
    if not cands:
        raise SystemExit(f"no household matches --pick {pick}")
    return int(np.random.default_rng(seed).choice(np.array(cands)))


def _provenance() -> str:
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
    stamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    return f"% generated by scripts/render_household.py at {stamp}\n% git {sha}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--idx", type=int, default=None)
    parser.add_argument(
        "--pick", choices=("joint", "large", "typical"), default="joint"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeline", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/household_cards"))
    args = parser.parse_args()

    if args.data is None:
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            cfg = compose(config_name="config")
        data_dir = ROOT / str(cfg.paths.processed_dir)
    else:
        data_dir = args.data if args.data.is_absolute() else ROOT / args.data
    art = load_artifacts(data_dir)

    if args.samples is not None:
        samples_dir = (
            args.samples if args.samples.is_absolute() else ROOT / args.samples
        )
        tokens = np.load(samples_dir / "samples.npy")
        source, strict = f"sample from {samples_dir.name}", False
    else:
        tokens = art.encoded
        source, strict = "survey row", True
    if tokens.shape[1] != art.spec.length:
        raise SystemExit(
            f"token length {tokens.shape[1]} != spec length {art.spec.length}"
        )

    households = [
        decode_household(row, art.spec, art.vocab, strict=strict) for row in tokens
    ]
    idx = (
        args.idx
        if args.idx is not None
        else select_index(households, args.pick, args.seed, _co_j(art.spec))
    )
    h = households[idx]
    title = f"Household — {source} {idx}"
    if args.samples is None:
        title = f"Household {art.splits['household_ids'][idx]} ({source} {idx})"

    dictionary = ROOT / "data/raw/RTS_Public_File_data_dictionary.xlsx"
    maps = load_label_maps(dictionary, art.spec) if dictionary.exists() else {}

    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"household_{idx}"
    (out_dir / f"{stem}.md").write_text(card_markdown(h, art.spec, maps, title))
    (out_dir / f"{stem}.tex").write_text(
        card_latex(h, art.spec, maps, title, _provenance())
    )
    written = [out_dir / f"{stem}.md", out_dir / f"{stem}.tex"]
    if args.timeline:
        render_timeline(h, art.spec, out_dir / f"{stem}_timeline.pdf", title)
        written.append(out_dir / f"{stem}_timeline.pdf")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
