from __future__ import annotations

from pathlib import Path

import pandas as pd

from diarybridge.data.schema import EncodingSpec, Household

_SHEET_BY_BLOCK = {"household": "Household", "vehicle": "Vehicle", "person": "Person"}

# the public dictionary lists AREA_TYPE codes 0-5 (TPB/ARL) and 11-13 (BMC) but
# omits the BMC family's complement code 10, which this export uses for 18% of
# households; label follows the family's convention (cf. TPB's code 0)
_DICTIONARY_SUPPLEMENTS: dict[str, dict[int, str]] = {
    "household.area_type": {10: "Not in MTS Targeted Area Type (BMC)"},
}


def dictionary_labels(sheet: pd.DataFrame, variable: str) -> dict[int, str]:
    col0 = sheet[0].astype(str).str.strip()
    header_rows = sheet.index[col0 == variable.upper()].tolist()
    if not header_rows:
        return {}
    out: dict[int, str] = {}
    in_values = False
    for r in range(header_rows[0] + 1, len(sheet)):
        head = str(sheet.iat[r, 0]).strip()
        if head == "Valid Values":
            in_values = True
        elif head in ("", "nan") or head == "Standard Attributes":
            pass
        else:
            break  # Missing Values / next variable header ends the block
        if not in_values:
            continue
        value, label = sheet.iat[r, 1], sheet.iat[r, 2]
        try:
            out[int(value)] = str(label).strip()
        except (TypeError, ValueError):
            continue
    return out


def load_label_maps(
    dictionary_path: Path, spec: EncodingSpec
) -> dict[str, dict[int, str]]:
    maps: dict[str, dict[int, str]] = {}
    sheets = {
        name: pd.read_excel(dictionary_path, sheet_name=name, header=None)
        for name in ("Household", "Vehicle", "Person", "Trip")
    }
    for block, fields in (
        ("household", spec.hh_fields),
        ("vehicle", spec.vehicle_fields),
        ("person", spec.person_fields),
        ("trip", spec.trip_fields),
    ):
        sheet = sheets[_SHEET_BY_BLOCK.get(block, "Trip")]
        for f in fields:
            if f.kind == "categorical":
                key = f"{block}.{f.name}"
                maps[key] = dictionary_labels(
                    sheet, f.name
                ) | _DICTIONARY_SUPPLEMENTS.get(key, {})
    return maps


def bin_start_hhmm(label: str) -> str:
    if label.startswith("<"):
        minutes = 0
    else:
        minutes = int(float(label.lstrip(">=").split("-")[0]))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def reciprocal_joint_pairs(h: Household, co_j: int) -> list[tuple[int, int, int, int]]:
    # (i, k, j, l): person i's trip k and person j's trip l name each other
    out = []
    for i, p in enumerate(h.persons):
        for k, t in enumerate(p.trips):
            m = t.values[co_j]
            if not isinstance(m, int) or m <= 0:
                continue
            for j in range(len(h.persons)):
                if j == i or not (m >> j) & 1:
                    continue
                for length, t2 in enumerate(h.persons[j].trips):
                    m2 = t2.values[co_j]
                    if isinstance(m2, int) and (m2 >> i) & 1:
                        out.append((i, k, j, length))
                        break
    return out
