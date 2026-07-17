from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from diarybridge.model.backbone import DiscreteClassifier
from diarybridge.model.md4 import NEG_INF
from diarybridge.model.sampling import StructureSpec, read_counts, realized_mask

Params = Any


class ARModel(nn.Module):
    vocab_size: int
    seq_len: int
    dim: int
    n_layers: int
    n_heads: int
    multiple_of: int
    norm_eps: float
    dropout_rate: float
    use_attn_dropout: bool
    mlp_type: str
    depth_scaled_init: bool
    cond_type: str
    legality_masking: bool
    use_field_embeddings: bool
    num_field_ids: int
    legality_mask: np.ndarray
    field_ids: np.ndarray

    def setup(self) -> None:
        # field embeddings stay unshifted: the input at position i is token i-1, and the
        # added field id tells the trunk which field position i is about to predict
        self.classifier = DiscreteClassifier(
            vocab_size=self.vocab_size,
            dim=self.dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            multiple_of=self.multiple_of,
            norm_eps=self.norm_eps,
            dropout_rate=self.dropout_rate,
            use_attn_dropout=self.use_attn_dropout,
            mlp_type=self.mlp_type,
            depth_scaled_init=self.depth_scaled_init,
            cond_type=self.cond_type,
            use_field_embeddings=self.use_field_embeddings,
            num_field_ids=self.num_field_ids,
            field_ids=self.field_ids,
            causal=True,
        )

    def apply_legality(
        self, logits: jax.Array, forbid: jax.Array | None = None
    ) -> jax.Array:
        if forbid is not None:
            forbid = forbid[None, None, :] if forbid.ndim == 1 else forbid[:, None, :]
        if self.legality_masking:
            legal = jnp.asarray(self.legality_mask)[None, :, :]
            if forbid is not None:
                legal = legal & ~forbid
            return jnp.where(legal, logits, NEG_INF)
        if forbid is not None:
            return jnp.where(forbid, NEG_INF, logits)
        return logits

    def shift_right(self, x: jax.Array) -> jax.Array:
        # the [MASK] embedding row (id == vocab_size) doubles as BOS
        bos = jnp.full((x.shape[0], 1), self.vocab_size, dtype=jnp.int32)
        return jnp.concatenate([bos, x[:, :-1].astype(jnp.int32)], axis=1)

    def predict_logits(self, inputs: jax.Array, train: bool = False) -> jax.Array:
        return self.apply_legality(self.classifier(inputs, None, train=train))

    def forward_logits(self, x: jax.Array, train: bool = False) -> jax.Array:
        return self.predict_logits(self.shift_right(x), train=train)

    def nll_per_position(self, x: jax.Array) -> jax.Array:
        logits = self.forward_logits(x, train=False)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.take_along_axis(log_p, x[..., None].astype(jnp.int32), axis=-1)[
            ..., 0
        ]

    def __call__(self, x: jax.Array, train: bool = False) -> dict[str, jax.Array]:
        logits = self.forward_logits(x, train=train)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        log_p_x = jnp.take_along_axis(log_p, x[..., None].astype(jnp.int32), axis=-1)[
            ..., 0
        ]
        # PAD positions included: the model learns the structure it will have clamped
        loss = -jnp.sum(log_p_x, axis=1).mean()
        correct = (jnp.argmax(logits, axis=-1) == x).astype(jnp.float32)
        zero = jnp.array(0.0)
        bpt = 1.0 / (self.seq_len * jnp.log(2.0))
        return {
            "loss": loss * bpt,
            "loss_diff": loss * bpt,
            "loss_prior": zero,
            "loss_recon": zero,
            "masked_acc": correct.mean(),
            "masked_count": jnp.array(float(x.shape[0] * self.seq_len)),
        }


def build_ar_model(
    model_cfg: DictConfig,
    vocab_size: int,
    seq_len: int,
    legality_mask: np.ndarray,
    field_ids: np.ndarray,
    num_field_ids: int,
) -> ARModel:
    if not legality_mask.any(axis=1).all():
        raise ValueError("legality mask has a position with no legal token")
    if legality_mask.shape != (seq_len, vocab_size):
        raise ValueError(
            f"legality mask shape {legality_mask.shape} != ({seq_len}, {vocab_size})"
        )
    return ARModel(
        vocab_size=vocab_size,
        seq_len=seq_len,
        dim=int(model_cfg.dim),
        n_layers=int(model_cfg.n_layers),
        n_heads=int(model_cfg.n_heads),
        multiple_of=int(model_cfg.multiple_of),
        norm_eps=float(model_cfg.norm_eps),
        dropout_rate=float(model_cfg.dropout_rate),
        use_attn_dropout=bool(model_cfg.use_attn_dropout),
        mlp_type=str(model_cfg.mlp_type),
        depth_scaled_init=bool(model_cfg.depth_scaled_init),
        cond_type=str(model_cfg.cond_type),
        legality_masking=bool(model_cfg.legality_masking),
        use_field_embeddings=bool(model_cfg.field_embeddings),
        num_field_ids=num_field_ids,
        legality_mask=np.asarray(legality_mask, dtype=bool),
        field_ids=np.asarray(field_ids, dtype=np.int32),
    )


def make_ar_sampler(
    model: ARModel,
    struct: StructureSpec,
    missing_token: int,
    suppress_missing: bool = False,
) -> Callable[[Params, jax.Array, jax.Array, jax.Array, float], jax.Array]:
    length = struct.seq_len
    vocab = struct.vocab_size
    mask_id = vocab
    ct_owner = np.full(length, -1, dtype=np.int64)
    ct_owner[np.asarray(struct.ct_positions)] = np.arange(struct.ct_positions.shape[0])
    is_co = np.zeros(length, dtype=bool)
    is_co[np.asarray(struct.co_positions)] = True

    count_tokens = jnp.asarray(struct.count_tokens)
    # count positions must yield count tokens even with legality masking ablated off,
    # like phase 1 of the count-first diffusion sampler; the canonicalization below
    # mirrors structural_fill so out-of-cap count tokens are impossible there too
    noncount = jnp.ones(vocab, dtype=bool).at[count_tokens].set(False)
    pos_cap = np.zeros(length, dtype=np.int32)
    pos_cap[struct.pos_count_v] = struct.v_max
    pos_cap[struct.pos_count_p] = struct.p_max
    pos_cap[np.asarray(struct.ct_positions)] = struct.t_max
    pos_cap_j = jnp.asarray(pos_cap)
    token_to_count = jnp.asarray(struct.token_to_count)
    pad_onehot = jnp.zeros(vocab, dtype=bool).at[struct.pad_token].set(True)
    missing_onehot = jnp.zeros(vocab, dtype=bool).at[missing_token].set(True)
    comask = jnp.asarray(struct.token_to_comask[:vocab])
    ct_owner_j = jnp.asarray(ct_owner)
    is_co_j = jnp.asarray(is_co)
    is_count_j = jnp.asarray(struct.is_count_pos)

    def generate(
        params: Params,
        rng: jax.Array,
        observed_tokens: jax.Array,
        observed_mask: jax.Array,
        temperature: float = 1.0,
    ) -> jax.Array:
        temp = jnp.asarray(temperature, dtype=jnp.float32)
        z0 = jnp.where(observed_mask, observed_tokens, mask_id).astype(jnp.int32)

        def body(i: jax.Array, z: jax.Array) -> jax.Array:
            inputs = jnp.concatenate(
                [jnp.full((z.shape[0], 1), mask_id, dtype=jnp.int32), z[:, :-1]], axis=1
            )
            logits = model.apply(
                {"params": params}, inputs, method=ARModel.predict_logits
            )
            logits_i = jax.lax.dynamic_index_in_dim(logits, i, axis=1, keepdims=False)

            n_v, n_p, ell = read_counts(struct, z)
            active = realized_mask(struct, n_v, n_p, ell)
            active_i = jax.lax.dynamic_index_in_dim(active, i, axis=1, keepdims=False)

            # c_P precedes every trip position, so masks naming slots >= c_P are banned
            phantom = (comask[None, :] >= 0) & ((comask[None, :] >> n_p[:, None]) > 0)
            forbid = (
                (pad_onehot[None, :] & active_i[:, None])
                | (phantom & is_co_j[i])
                | (noncount[None, :] & is_count_j[i])
            )
            if suppress_missing:
                forbid = forbid | missing_onehot[None, :]
            logits_i = jnp.where(forbid, NEG_INF, logits_i)
            sampled = jax.random.categorical(
                jax.random.fold_in(rng, i), logits_i / temp
            )
            canonical = count_tokens[jnp.clip(token_to_count[sampled], 0, pos_cap_j[i])]
            sampled = jnp.where(is_count_j[i], canonical, sampled)

            # trip counts of person slots ruled out by c_P are clamped to count=0;
            # every other slot a generated count rules out is clamped to [PAD]
            owner = ct_owner_j[i]
            ghost_ct = (owner >= 0) & (owner >= n_p)
            value = jnp.where(ghost_ct, count_tokens[0], sampled)
            value = jnp.where(active_i, value, struct.pad_token)

            obs_i = jax.lax.dynamic_index_in_dim(
                observed_mask, i, axis=1, keepdims=False
            )
            obs_tok = jax.lax.dynamic_index_in_dim(
                observed_tokens, i, axis=1, keepdims=False
            )
            value = jnp.where(obs_i, obs_tok, value).astype(jnp.int32)
            return jax.lax.dynamic_update_index_in_dim(z, value, i, axis=1)

        return jax.lax.fori_loop(0, length, body, z0)

    return jax.jit(generate)
