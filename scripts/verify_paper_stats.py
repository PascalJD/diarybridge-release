from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

from diarybridge.data.link import compute_raw_stats
from diarybridge.data.load import load_raw

ROOT = Path(__file__).resolve().parents[1]


def encoded_length(cfg: DictConfig) -> int:
    n_hh = len(cfg.features.household)
    n_veh = len(cfg.features.vehicle)
    n_per = len(cfg.features.person)
    n_trip = len(cfg.features.trip)
    v_max, p_max, t_max = (
        int(cfg.data.caps.vehicles),
        int(cfg.data.caps.persons),
        int(cfg.data.caps.trips),
    )
    return n_hh + 1 + v_max * n_veh + 1 + p_max * n_per + p_max * (1 + t_max * n_trip)


def compare(computed: float, expected: object, decimals: int) -> tuple[bool, object]:
    if isinstance(expected, float):
        shown = round(computed, decimals)
        return abs(shown - expected) < 1e-9, shown
    shown = int(round(computed))
    return shown == int(expected), shown  # type: ignore[arg-type]


@hydra.main(config_path=str(ROOT / "configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if str(cfg.data.cap_policy) != "drop" or int(cfg.data.time_bin_minutes) != 30:
        sys.exit(
            "verify_paper_stats validates only the default variant "
            "(cap_policy=drop, time_bin_minutes=30); the paper's Section-3 statistics "
            f"are undefined for {cfg.paths.processed_dir}"
        )
    tables = load_raw(cfg.data, ROOT)
    computed: dict[str, float | int] = dict(
        compute_raw_stats(
            tables, cfg.data.columns, cfg.data.caps, int(cfg.data.percentile)
        )
    )
    computed["encoded_length"] = encoded_length(cfg)

    decimals = int(cfg.data.mean_round_decimals)
    failures = 0
    header = f"{'statistic':<28} {'computed':>10} {'expected':>10}  result"
    print(header)
    print("-" * len(header))
    for name, expected in cfg.data.expected_stats.items():
        ok, shown = compare(float(computed[name]), expected, decimals)
        failures += 0 if ok else 1
        print(f"{name:<28} {shown!s:>10} {expected!s:>10}  {'PASS' if ok else 'FAIL'}")
    print("-" * len(header))
    print(f"{failures} failure(s)")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
