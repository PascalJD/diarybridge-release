# Adapted from MD4 (https://github.com/google-deepmind/md4).
# Copyright 2024 DeepMind Technologies Limited.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from diarybridge.model.backbone import DiscreteClassifier
from diarybridge.model.schedule import MaskingSchedule, sampling_grid

NEG_INF = -1e9


def reverse_broadcast(value: jax.Array, ndim: int) -> jax.Array:
    if value.ndim > ndim:
        raise ValueError(f"cannot reverse broadcast {value.ndim} dims to {ndim}")
    return value.reshape(value.shape + (ndim - value.ndim) * (1,))


class MD4(nn.Module):
    vocab_size: int
    seq_len: int
    schedule_type: str
    schedule_eps: float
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
    antithetic_time_sampling: bool
    sampling_grid_type: str
    legality_masking: bool
    use_field_embeddings: bool
    num_field_ids: int
    legality_mask: np.ndarray
    field_ids: np.ndarray

    def setup(self) -> None:
        self.schedule = MaskingSchedule(self.schedule_type, self.schedule_eps)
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
        )

    def apply_legality(
        self, logits: jax.Array, forbid: jax.Array | None = None
    ) -> jax.Array:
        if forbid is not None:
            # forbid is [V] (global) or [B, V] (per sample); broadcast over positions
            forbid = forbid[None, None, :] if forbid.ndim == 1 else forbid[:, None, :]
        if self.legality_masking:
            legal = jnp.asarray(self.legality_mask)[None, :, :]
            if forbid is not None:
                legal = legal & ~forbid
            return jnp.where(legal, logits, NEG_INF)
        if forbid is not None:
            return jnp.where(forbid, NEG_INF, logits)
        return logits

    def predict_x(
        self,
        zt: jax.Array,
        t: jax.Array | None,
        train: bool = False,
        forbid: jax.Array | None = None,
    ) -> jax.Array:
        return self.apply_legality(self.classifier(zt, t, train=train), forbid)

    def forward_sample(self, x: jax.Array, t: jax.Array) -> jax.Array:
        alpha = self.schedule.alpha(reverse_broadcast(t, x.ndim))
        un_mask = jax.random.bernoulli(self.make_rng("sample"), alpha, x.shape)
        return jnp.where(un_mask, x, self.vocab_size)

    def recon_loss(self) -> jax.Array:
        alpha_t1 = self.schedule.alpha(jnp.array(0.0))
        return self.seq_len * (1.0 - alpha_t1) * jnp.log(self.vocab_size)

    def latent_loss(self) -> jax.Array:
        return jnp.array(0.0)

    def diffusion_loss(
        self, t: jax.Array, x: jax.Array, train: bool = False
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        zt = self.forward_sample(x, t)
        logits = self.predict_x(zt, t, train=train)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        log_p_x = jnp.take_along_axis(log_p, x[..., None], axis=-1)[..., 0]
        mask = (zt == self.vocab_size).astype(jnp.float32)
        masked_log_p = jnp.sum(mask * log_p_x, axis=1)
        loss_diff = self.schedule.dgamma_times_alpha(t) * masked_log_p
        correct = jnp.sum(mask * (jnp.argmax(logits, axis=-1) == x), axis=1)
        return loss_diff, correct, jnp.sum(mask, axis=1)

    @nn.compact
    def __call__(self, x: jax.Array, train: bool = False) -> dict[str, jax.Array]:
        batch = x.shape[0]
        if self.antithetic_time_sampling:
            t0 = jax.random.uniform(self.make_rng("sample"))
            t = jnp.mod(t0 + jnp.arange(0.0, 1.0, step=1.0 / batch), 1.0)
        else:
            t = jax.random.uniform(self.make_rng("sample"), shape=(batch,))
        loss_diff, correct, n_masked = self.diffusion_loss(t, x, train=train)
        loss_diff = loss_diff.mean()
        loss_recon = self.recon_loss()
        loss_prior = self.latent_loss()
        bpt = 1.0 / (self.seq_len * jnp.log(2.0))
        return {
            "loss": (loss_diff + loss_prior + loss_recon) * bpt,
            "loss_diff": loss_diff * bpt,
            "loss_prior": loss_prior * bpt,
            "loss_recon": loss_recon * bpt,
            "masked_acc": jnp.sum(correct) / jnp.maximum(jnp.sum(n_masked), 1.0),
            "masked_count": jnp.sum(n_masked),
        }

    def ancestral_sample_step(
        self,
        rng: jax.Array,
        i: jax.Array,
        num_steps: int,
        zt: jax.Array,
        unmask_weight: jax.Array,
        forbid: jax.Array,
        temperature: jax.Array | float = 1.0,
    ) -> jax.Array:
        rng_body = jax.random.fold_in(rng, i)
        s, t = sampling_grid(i, num_steps, self.sampling_grid_type)
        alpha_t = self.schedule.alpha(t)
        alpha_s = self.schedule.alpha(s)
        logits = self.predict_x(zt, t, forbid=forbid)
        mean_preds = jax.nn.softmax(logits / temperature, axis=-1)
        unmask_prob = (alpha_s - alpha_t) / (1.0 - alpha_t)
        w = unmask_prob * unmask_weight[None, :, None] * jnp.ones(zt.shape + (1,))
        probs = jnp.concatenate([w * mean_preds, 1.0 - w], axis=-1)
        to_unmask = jax.random.categorical(rng_body, jnp.log(probs))
        # the appended stay-masked category has index vocab_size == the mask id
        return jnp.where(zt == self.vocab_size, to_unmask, zt).astype(jnp.int32)

    def decode(self, z0: jax.Array, forbid: jax.Array) -> jax.Array:
        logits = self.predict_x(z0, jnp.array(0.0), forbid=forbid)
        return jnp.where(z0 == self.vocab_size, jnp.argmax(logits, axis=-1), z0).astype(
            jnp.int32
        )


def build_model(
    model_cfg: DictConfig,
    vocab_size: int,
    seq_len: int,
    legality_mask: np.ndarray,
    field_ids: np.ndarray,
    num_field_ids: int,
    sampling_grid_type: str = "cosine",
) -> MD4:
    if not legality_mask.any(axis=1).all():
        raise ValueError("legality mask has a position with no legal token")
    if legality_mask.shape != (seq_len, vocab_size):
        raise ValueError(
            f"legality mask shape {legality_mask.shape} != ({seq_len}, {vocab_size})"
        )
    return MD4(
        vocab_size=vocab_size,
        seq_len=seq_len,
        schedule_type=str(model_cfg.noise_schedule),
        schedule_eps=float(model_cfg.schedule_eps),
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
        antithetic_time_sampling=bool(model_cfg.antithetic_time_sampling),
        sampling_grid_type=sampling_grid_type,
        legality_masking=bool(model_cfg.legality_masking),
        use_field_embeddings=bool(model_cfg.field_embeddings),
        num_field_ids=num_field_ids,
        legality_mask=np.asarray(legality_mask, dtype=bool),
        field_ids=np.asarray(field_ids, dtype=np.int32),
    )
