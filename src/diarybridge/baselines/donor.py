from __future__ import annotations

from typing import Any

import numpy as np

from diarybridge.baselines.data_io import Artifacts


def _decode(a: Artifacts, key: str, ids: np.ndarray) -> np.ndarray:
    lut = np.full(a.vocab_size, -1, dtype=np.int64)
    spec = a.vocab["fields"][key]
    lut[np.asarray(spec["ids"])] = np.asarray(spec["values"])
    return lut[np.clip(ids, 0, a.vocab_size - 1)]


def _check_observed_context(
    tokens: np.ndarray, observed: np.ndarray, a: Artifacts
) -> None:
    required = np.r_[a.hh_pos, a.count_v_pos, a.count_p_pos, a.person_pos.ravel()]
    if tokens.shape != observed.shape or not observed[:, required].all():
        raise ValueError(
            "transport controls require all household and person attributes observed"
        )


class HouseholdDiaryDonor:
    """Uniform top-10 nearest observed-context household diary hot deck."""

    def __init__(self, artifacts: Artifacts, neighbors: int = 10) -> None:
        self.artifacts = artifacts
        self.neighbors = neighbors
        self.fit_info: dict[str, Any] = {}
        self.last_diagnostics: dict[str, Any] = {}

    def fit(self) -> None:
        a = self.artifacts
        self.train = a.split_tokens("train").copy()
        self.nper = self.train[:, a.count_p_pos] - a.count_base
        self.nveh = self.train[:, a.count_v_pos] - a.count_base
        self.ntrip = self.train[:, a.count_t_pos] - a.count_base
        self.person_hh, self.person_slot = np.nonzero(
            np.arange(a.caps["persons"])[None, :] < self.nper[:, None]
        )
        self.fit_info = {
            "method": "donor",
            "fit_split": "train",
            "n_train": len(self.train),
            "neighbors": self.neighbors,
            "distance": "household categorical mismatch + vehicle absolute difference/3 + mean per-slot person mismatch + 2*observed trip-count absolute difference/trip_cap + observed active peer-trip mismatch",
            "known_count_adaptation": "whole exact-count person diary; same roster/slot first, any training person second",
            "companion_remap": "broad fallback swaps donor/target person slots; clears out-of-roster and self bits",
            "tie_handling": "uniform random ordering before stable nearest-neighbor sort",
        }

    def _draw(
        self, candidates: np.ndarray, distance: np.ndarray, rng: np.random.Generator
    ) -> int:
        order = rng.permutation(len(candidates))
        top = order[np.argsort(distance[order], kind="stable")[: self.neighbors]]
        return int(candidates[int(rng.choice(top))])

    def _remap_companions(
        self, diary: np.ndarray, source: int, target: int, nper: int
    ) -> np.ndarray:
        a = self.artifacts
        j = a.trip_keys.index("trip.co_travelers")
        masks = _decode(a, "trip.co_travelers", diary[:, j])
        lookup = dict(
            zip(
                a.vocab["fields"]["trip.co_travelers"]["values"],
                a.vocab["fields"]["trip.co_travelers"]["ids"],
                strict=True,
            )
        )
        for i, mask in enumerate(masks):
            if mask < 0:
                continue
            if source != target:
                b1, b2 = (int(mask) >> source) & 1, (int(mask) >> target) & 1
                mask = int(mask) & ~(1 << source) & ~(1 << target)
                mask |= b1 << target | b2 << source
            mask = int(mask) & ((1 << nper) - 1) & ~(1 << target)
            diary[i, j] = lookup.get(mask, lookup[0])
        return diary

    def complete(
        self, tokens: np.ndarray, observed_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        a = self.artifacts
        _check_observed_context(tokens, observed_mask, a)
        rng = np.random.default_rng(seed)
        out = tokens.copy().astype(np.int32)
        out[~observed_mask] = a.pad_id
        adapted = broad = generated_members = 0
        selected: list[int] = []
        for h, row in enumerate(tokens):
            nper = int(row[a.count_p_pos] - a.count_base)
            pool = np.flatnonzero(self.nper == nper)
            if not len(pool):
                raise ValueError(f"no training household with roster size {nper}")
            nveh = int(row[a.count_v_pos] - a.count_base)
            person_pos = a.person_pos[:nper].ravel()
            distance = np.mean(self.train[pool][:, a.hh_pos] != row[a.hh_pos], axis=1)
            distance += np.abs(self.nveh[pool] - nveh) / 3
            distance += np.mean(
                self.train[pool][:, person_pos] != row[person_pos], axis=1
            )
            ct_pos = a.count_t_pos[:nper]
            known = observed_mask[h, ct_pos]
            if known.any():
                distance += (
                    2
                    * np.mean(
                        np.abs(
                            self.ntrip[pool][:, :nper][:, known]
                            - (row[ct_pos[known]] - a.count_base)
                        ),
                        axis=1,
                    )
                    / a.caps["trips"]
                )
            trip_pos = a.trip_pos[:nper].ravel()
            peer_pos = trip_pos[
                observed_mask[h, trip_pos] & (row[trip_pos] != a.pad_id)
            ]
            if len(peer_pos):
                distance += np.mean(
                    self.train[pool][:, peer_pos] != row[peer_pos], axis=1
                )
            donor = self._draw(pool, distance, rng)
            selected.append(donor)
            for p in range(nper):
                pos = a.trip_pos[p]
                if observed_mask[h, pos].all() and observed_mask[h, a.count_t_pos[p]]:
                    continue
                generated_members += 1
                nt = (
                    int(row[a.count_t_pos[p]] - a.count_base)
                    if known[p]
                    else int(self.ntrip[donor, p])
                )
                source_hh, source_p = donor, p
                if known[p] and self.ntrip[donor, p] != nt:
                    adapted += 1
                    exact = pool[self.ntrip[pool, p] == nt]
                    if len(exact):
                        per_dist = np.mean(
                            self.train[exact][:, a.person_pos[p]]
                            != row[a.person_pos[p]],
                            axis=1,
                        )
                        per_dist += np.abs(self.nveh[exact] - nveh) / 3
                        source_hh = self._draw(exact, per_dist, rng)
                    else:
                        broad += 1
                        candidates = np.flatnonzero(
                            self.ntrip[self.person_hh, self.person_slot] == nt
                        )
                        if not len(candidates):
                            raise ValueError(
                                f"no training diary with observed count {nt}"
                            )
                        hh, pp = (
                            self.person_hh[candidates],
                            self.person_slot[candidates],
                        )
                        attrs = self.train[hh[:, None], a.person_pos[pp]]
                        per_dist = np.mean(attrs != row[a.person_pos[p]], axis=1)
                        per_dist += np.abs(self.nveh[hh] - nveh) / 3
                        donor_person = self._draw(candidates, per_dist, rng)
                        source_hh = int(self.person_hh[donor_person])
                        source_p = int(self.person_slot[donor_person])
                diary = self.train[source_hh, a.trip_pos[source_p]].copy()
                if source_p != p or self.nper[source_hh] != nper:
                    diary = self._remap_companions(diary, source_p, p, nper)
                out[h, pos] = np.where(observed_mask[h, pos], row[pos], diary)
                if not known[p]:
                    out[h, a.count_t_pos[p]] = a.count_base + nt
            inactive = a.count_t_pos[nper:]
            out[h, inactive] = np.where(
                observed_mask[h, inactive], row[inactive], a.count_base
            )
        if not np.array_equal(out[observed_mask], tokens[observed_mask]):
            raise AssertionError("completion altered observed evidence")
        self.last_diagnostics = {
            "n_households": len(tokens),
            "generated_members": generated_members,
            "count_adapted_members": adapted,
            "broad_person_backoff": broad,
            "selected_train_households": selected,
        }
        return out
