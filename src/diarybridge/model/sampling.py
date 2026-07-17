from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diarybridge.model.md4 import MD4

Params = Any


@dataclasses.dataclass(frozen=True)
class StructureSpec:
    seq_len: int
    vocab_size: int
    pad_token: int
    v_max: int
    p_max: int
    t_max: int
    pos_count_v: int
    pos_count_p: int
    ct_positions: np.ndarray
    is_count_pos: np.ndarray
    always_active: np.ndarray
    vehicle_owner: np.ndarray
    person_owner: np.ndarray
    trip_person: np.ndarray
    trip_index: np.ndarray
    token_to_count: np.ndarray
    count_tokens: np.ndarray
    field_ids: np.ndarray
    num_field_ids: int
    co_positions: np.ndarray
    co_person_slot: np.ndarray
    token_to_comask: np.ndarray

    @classmethod
    def from_field_spec(cls, fs: dict[str, Any]) -> StructureSpec:
        length = int(fs["length"])
        vocab_size = int(fs["vocab_size"])
        caps = fs["caps"]
        positions = fs["positions"]
        count_tokens = np.asarray(fs["count_ids"], dtype=np.int32)
        token_to_count = np.full(vocab_size + 1, -1, dtype=np.int32)
        token_to_count[count_tokens] = np.arange(len(count_tokens))

        bitmask_keys = set()
        token_to_comask = np.full(vocab_size + 1, -1, dtype=np.int32)
        for f in fs["fields"]:
            if f["kind"] == "bitmask":
                bitmask_keys.add(f"{f['block']}.{f['name']}")
                ids = np.asarray(f["token_ids"], dtype=np.int64)
                token_to_comask[ids] = np.asarray(f["values"], dtype=np.int32)
        co = [
            p
            for p in positions
            if p["kind"] == "trip_field" and p["field_key"] in bitmask_keys
        ]

        def arr(key: str, kinds: set[str]) -> np.ndarray:
            return np.array(
                [
                    p[key] if p["kind"] in kinds and p[key] is not None else -1
                    for p in positions
                ],
                dtype=np.int32,
            )

        kinds = np.array([p["kind"] for p in positions])
        ct_positions = np.array(
            [p["index"] for p in positions if p["kind"] == "count_t"], dtype=np.int32
        )
        is_count_pos = np.isin(kinds, ["count_v", "count_p", "count_t"])
        return cls(
            seq_len=length,
            vocab_size=vocab_size,
            pad_token=int(fs["specials"]["pad"]),
            v_max=int(caps["vehicles"]),
            p_max=int(caps["persons"]),
            t_max=int(caps["trips"]),
            pos_count_v=int(np.nonzero(kinds == "count_v")[0][0]),
            pos_count_p=int(np.nonzero(kinds == "count_p")[0][0]),
            ct_positions=ct_positions,
            is_count_pos=is_count_pos,
            always_active=is_count_pos | (kinds == "hh_field"),
            vehicle_owner=arr("veh_slot", {"veh_field"}),
            person_owner=arr("person_slot", {"person_field"}),
            trip_person=arr("person_slot", {"trip_field"}),
            trip_index=arr("trip_slot", {"trip_field"}),
            token_to_count=token_to_count,
            count_tokens=count_tokens,
            field_ids=np.array([p["field_id"] for p in positions], dtype=np.int32),
            num_field_ids=int(fs["num_field_ids"]),
            co_positions=np.array([p["index"] for p in co], dtype=np.int32),
            co_person_slot=np.array([p["person_slot"] for p in co], dtype=np.int32),
            token_to_comask=token_to_comask,
        )


def read_counts(
    struct: StructureSpec, z: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    t2c = jnp.asarray(struct.token_to_count)
    n_v = jnp.clip(t2c[z[:, struct.pos_count_v]], 0, struct.v_max)
    n_p = jnp.clip(t2c[z[:, struct.pos_count_p]], 0, struct.p_max)
    ell = jnp.clip(t2c[z[:, jnp.asarray(struct.ct_positions)]], 0, struct.t_max)
    return n_v, n_p, ell


def realized_mask(
    struct: StructureSpec, n_v: jax.Array, n_p: jax.Array, ell: jax.Array
) -> jax.Array:
    vo = jnp.asarray(struct.vehicle_owner)[None, :]
    po = jnp.asarray(struct.person_owner)[None, :]
    tp = jnp.asarray(struct.trip_person)[None, :]
    ti = jnp.asarray(struct.trip_index)[None, :]
    active = jnp.asarray(struct.always_active)[None, :]
    active = active | ((vo >= 0) & (vo < n_v[:, None]))
    active = active | ((po >= 0) & (po < n_p[:, None]))
    ell_at = jnp.take_along_axis(ell, jnp.clip(tp, 0, struct.p_max - 1), axis=1)
    return active | ((tp >= 0) & (tp < n_p[:, None]) & (ti < ell_at))


def structural_fill(
    struct: StructureSpec, z: jax.Array, frozen: jax.Array
) -> jax.Array:
    n_v, n_p, ell = read_counts(struct, z)
    slot = jnp.arange(struct.p_max)[None, :]
    ell = jnp.where(slot < n_p[:, None], ell, 0)
    count_tokens = jnp.asarray(struct.count_tokens)
    # canonicalize all count tokens to the (clipped) counts the fill is based on,
    # so structure stays consistent even without legality masking
    for pos, value in ((struct.pos_count_v, n_v), (struct.pos_count_p, n_p)):
        z = z.at[:, pos].set(jnp.where(frozen[:, pos], z[:, pos], count_tokens[value]))
    ct = jnp.asarray(struct.ct_positions)
    z = z.at[:, ct].set(jnp.where(frozen[:, ct], z[:, ct], count_tokens[ell]))
    active = realized_mask(struct, n_v, n_p, ell)
    return jnp.where(active | frozen, z, struct.pad_token).astype(jnp.int32)


def count_pad_violations(struct: StructureSpec, tokens: np.ndarray) -> np.ndarray:
    tok = jnp.asarray(tokens)
    t2c = jnp.asarray(struct.token_to_count)
    raw_nv = t2c[tok[:, struct.pos_count_v]]
    raw_np = t2c[tok[:, struct.pos_count_p]]
    raw_ell = t2c[tok[:, jnp.asarray(struct.ct_positions)]]
    bad_count_token = (
        (raw_nv < 0)
        | (raw_nv > struct.v_max)
        | (raw_np < 0)
        | (raw_np > struct.p_max)
        | ((raw_ell < 0) | (raw_ell > struct.t_max)).any(axis=1)
    )

    n_v, n_p, ell = read_counts(struct, tok)
    slot = jnp.arange(struct.p_max)[None, :]
    ghost_trips = ((slot >= n_p[:, None]) & (raw_ell != 0)).any(axis=1)
    ell = jnp.where(slot < n_p[:, None], ell, 0)
    active = realized_mask(struct, n_v, n_p, ell)

    is_pad = tok == struct.pad_token
    pad_inside = (active & is_pad & ~jnp.asarray(struct.is_count_pos)[None, :]).any(
        axis=1
    )
    value_outside = (~active & ~is_pad).any(axis=1)
    return np.asarray(bad_count_token | ghost_trips | pad_inside | value_outside)


def phantom_cotraveler_violations(
    struct: StructureSpec, tokens: np.ndarray
) -> np.ndarray:
    if struct.co_positions.size == 0:
        return np.zeros(tokens.shape[0], dtype=bool)
    tok = jnp.asarray(tokens)
    n_v, n_p, ell = read_counts(struct, tok)
    slot = jnp.arange(struct.p_max)[None, :]
    ell = jnp.where(slot < n_p[:, None], ell, 0)
    active = realized_mask(struct, n_v, n_p, ell)

    co_pos = jnp.asarray(struct.co_positions)
    masks = jnp.asarray(struct.token_to_comask)[tok[:, co_pos]]
    owner = jnp.asarray(struct.co_person_slot)[None, :]
    named = (masks >= 0) & active[:, co_pos]
    phantom = named & (((masks >> n_p[:, None]) > 0) | (((masks >> owner) & 1) == 1))
    return np.asarray(phantom.any(axis=1))


@dataclasses.dataclass(frozen=True)
class SamplerFns:
    step: Callable[..., jax.Array]
    decode: Callable[..., jax.Array]
    predict: Callable[..., jax.Array]


def make_sampler_fns(model: MD4) -> SamplerFns:
    def step(
        params: Params,
        rng: jax.Array,
        i: jax.Array,
        num_steps: jax.Array,
        zt: jax.Array,
        unmask_weight: jax.Array,
        forbid: jax.Array,
        temperature: jax.Array,
    ) -> jax.Array:
        return model.apply(
            {"params": params},
            rng,
            i,
            num_steps,
            zt,
            unmask_weight,
            forbid,
            temperature,
            method=MD4.ancestral_sample_step,
        )

    def decode(params: Params, z: jax.Array, forbid: jax.Array) -> jax.Array:
        return model.apply({"params": params}, z, forbid, method=MD4.decode)

    def predict(
        params: Params, z: jax.Array, t: jax.Array, forbid: jax.Array
    ) -> jax.Array:
        return model.apply(
            {"params": params}, z, t, False, forbid, method=MD4.predict_x
        )

    return SamplerFns(
        step=jax.jit(step), decode=jax.jit(decode), predict=jax.jit(predict)
    )


def sample(
    fns: SamplerFns,
    struct: StructureSpec,
    params: Params,
    rng: jax.Array,
    observed_tokens: jax.Array,
    observed_mask: jax.Array,
    mode: str,
    num_steps: int,
    phase1_steps: int,
    temperature: float = 1.0,
    suppress_missing: bool = False,
    missing_token: int = -1,
) -> jax.Array:
    mask_id = struct.vocab_size
    z = jnp.where(observed_mask, observed_tokens, mask_id).astype(jnp.int32)
    # base forbid feeds every phase, so flipping suppress_missing bans [MISSING] everywhere
    no_forbid = jnp.zeros(struct.vocab_size, dtype=bool)
    if suppress_missing:
        if missing_token < 0:
            raise ValueError("suppress_missing requires the missing token id")
        no_forbid = no_forbid.at[missing_token].set(True)
    forbid_pad = no_forbid.at[struct.pad_token].set(True)
    # phase 1 must yield count tokens even with legality masking ablated off
    forbid_noncount = (
        jnp.ones(struct.vocab_size, dtype=bool)
        .at[jnp.asarray(struct.count_tokens)]
        .set(False)
    )
    all_positions = jnp.ones(struct.seq_len, dtype=jnp.float32)
    counts_only = jnp.asarray(struct.is_count_pos).astype(jnp.float32)
    temp = jnp.asarray(temperature, dtype=jnp.float32)
    rng_p1, rng_p2 = jax.random.split(rng)

    if mode == "joint":
        for i in range(num_steps):
            z = fns.step(
                params, rng_p1, i, num_steps, z, all_positions, no_forbid, temp
            )
        return fns.decode(params, z, no_forbid)
    if mode != "count_first":
        raise ValueError(f"unknown sampling mode {mode!r}")

    for i in range(phase1_steps):
        z = fns.step(
            params, rng_p1, i, phase1_steps, z, counts_only, forbid_noncount, temp
        )
    still_masked_counts = (z == mask_id) & jnp.asarray(struct.is_count_pos)[None, :]
    logits = fns.predict(params, z, jnp.array(0.0), forbid_noncount)
    z = jnp.where(still_masked_counts, jnp.argmax(logits, axis=-1), z).astype(jnp.int32)
    z = structural_fill(struct, z, observed_mask)
    # co-traveler masks naming slots at or above the now-fixed c_P are phantoms;
    # forbid them per sample (mask tokens are only legal at co-traveler positions)
    _, n_p, _ = read_counts(struct, z)
    comask = jnp.asarray(struct.token_to_comask[: struct.vocab_size])
    phantom_tokens = (comask[None, :] >= 0) & ((comask[None, :] >> n_p[:, None]) > 0)
    forbid_phase2 = forbid_pad[None, :] | phantom_tokens
    for i in range(num_steps):
        z = fns.step(
            params, rng_p2, i, num_steps, z, all_positions, forbid_phase2, temp
        )
    return fns.decode(params, z, forbid_phase2)
