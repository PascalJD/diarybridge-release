from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig


@dataclass(frozen=True)
class RawTables:
    household: pd.DataFrame
    person: pd.DataFrame
    vehicle: pd.DataFrame
    trip: pd.DataFrame

    def by_block(self) -> dict[str, pd.DataFrame]:
        return {
            "household": self.household,
            "person": self.person,
            "vehicle": self.vehicle,
            "trip": self.trip,
        }


def extract_raw(zip_path: Path, raw_dir: Path, members: tuple[str, ...]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_mtime = zip_path.stat().st_mtime
    stale = [
        m
        for m in members
        if not (raw_dir / m).exists() or (raw_dir / m).stat().st_mtime < zip_mtime
    ]
    if not stale:
        return
    with zipfile.ZipFile(zip_path) as zf:
        for m in stale:
            zf.extract(m, raw_dir)
            (
                raw_dir / m
            ).touch()  # ensure the file registers as fresher than the archive


def load_table(raw_dir: Path, filename: str, use_cache: bool) -> pd.DataFrame:
    xlsx = raw_dir / filename
    cache = xlsx.with_suffix(".pkl")
    if use_cache and cache.exists() and cache.stat().st_mtime >= xlsx.stat().st_mtime:
        return pd.read_pickle(cache)
    df = pd.read_excel(xlsx, engine="openpyxl")
    if use_cache:
        df.to_pickle(cache)
    return df


def load_raw(data_cfg: DictConfig, root: Path) -> RawTables:
    raw_dir = root / str(data_cfg.raw_dir)
    members = tuple(str(v) for v in data_cfg.tables.values()) + (
        str(data_cfg.dictionary),
    )
    extract_raw(root / str(data_cfg.zip_path), raw_dir, members)
    use_cache = bool(data_cfg.cache_tables)
    tables = RawTables(
        **{
            block: load_table(raw_dir, str(name), use_cache)
            for block, name in data_cfg.tables.items()
        }
    )
    for block, df in tables.by_block().items():
        expected = tuple(data_cfg.expected_shapes[block])
        if df.shape != expected:
            raise RuntimeError(f"{block} table shape {df.shape} != expected {expected}")
    return tables
