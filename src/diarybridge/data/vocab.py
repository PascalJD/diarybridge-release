from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from diarybridge.data.schema import EncodingSpec, FieldSpec, Special, Value, as_int

PAD = "[PAD]"
MISSING = "[MISSING]"
NA = "[NA]"


def token_for(f: FieldSpec, v: Value) -> str:
    if v is Special.MISSING:
        return MISSING
    if v is Special.NA:
        return NA
    if f.kind == "binned":
        return f"{f.key}=bin{v}"
    return f"{f.key}={v}"


@dataclass(frozen=True)
class Vocab:
    id_to_token: tuple[str, ...]
    token_to_id: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "token_to_id", {t: i for i, t in enumerate(self.id_to_token)}
        )
        if len(self.token_to_id) != len(self.id_to_token):
            raise ValueError("duplicate tokens in vocabulary")

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    @property
    def mask_id(self) -> int:
        return self.size

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def missing_id(self) -> int:
        return self.token_to_id[MISSING]

    @property
    def na_id(self) -> int:
        return self.token_to_id[NA]

    def count_id(self, n: int) -> int:
        return self.token_to_id[f"count={n}"]

    def field_value_id(self, f: FieldSpec, v: Value) -> int:
        return self.token_to_id[token_for(f, v)]

    def parse(self, token_id: int) -> tuple[str, str | None, object]:
        token = self.id_to_token[token_id]
        if token in (PAD, MISSING, NA):
            return "special", None, token
        key, _, payload = token.partition("=")
        if key == "count":
            return "count", None, int(payload)
        value: Value = int(payload[3:]) if payload.startswith("bin") else int(payload)
        return "field", key, value


def observe_values(
    tables_by_block: dict[str, pd.DataFrame], features_cfg: object
) -> dict[str, tuple[int, ...]]:
    observed: dict[str, tuple[int, ...]] = {}
    for block, df in tables_by_block.items():
        for f in features_cfg[block]:  # type: ignore[index]
            kind = str(f["kind"])
            if kind not in ("categorical", "bitmask"):
                continue
            missing = {int(c) for c in f.get("missing_codes", [])}
            col = df[str(f["name"])].dropna()
            values = {as_int(v) for v in col} - missing
            if kind == "bitmask":
                values |= {0}  # empty mask (traveled alone) is always in the vocabulary
            observed[f"{block}.{f['name']}"] = tuple(sorted(values))
    return observed


def build_vocab(spec: EncodingSpec) -> Vocab:
    tokens: list[str] = [PAD, MISSING, NA]
    tokens += [f"count={n}" for n in range(spec.max_count + 1)]
    for f in spec.all_fields():
        if f.kind == "binned":
            tokens += [f"{f.key}=bin{i}" for i in range(f.n_values)]
        else:
            tokens += [f"{f.key}={v}" for v in f.values]
    return Vocab(tuple(tokens))


def vocab_to_json(vocab: Vocab, spec: EncodingSpec) -> dict[str, object]:
    fields = {
        f.key: {
            "ids": [
                vocab.field_value_id(f, v)
                for v in (range(f.n_values) if f.kind == "binned" else f.values)
            ],
            "values": list(range(f.n_values) if f.kind == "binned" else f.values),
        }
        for f in spec.all_fields()
    }
    return {
        "version": 1,
        "size": vocab.size,
        "mask_id": vocab.mask_id,
        "specials": {
            "pad": vocab.pad_id,
            "missing": vocab.missing_id,
            "na": vocab.na_id,
        },
        "count_ids": [vocab.count_id(n) for n in range(spec.max_count + 1)],
        "id_to_token": list(vocab.id_to_token),
        "fields": fields,
    }


def save_vocab(vocab: Vocab, spec: EncodingSpec, path: Path) -> None:
    path.write_text(json.dumps(vocab_to_json(vocab, spec), indent=1))


def load_vocab(path: Path) -> Vocab:
    return Vocab(tuple(json.loads(path.read_text())["id_to_token"]))
