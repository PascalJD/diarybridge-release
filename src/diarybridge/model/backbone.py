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

import dataclasses
import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

ACTIVATIONS = {"swiglu": nn.swish, "geglu": nn.gelu, "glu": nn.sigmoid}


@dataclasses.dataclass(unsafe_hash=True)
class ModelArgs:
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 8
    output_channels: int = 256
    hidden_dim: int | None = None
    multiple_of: int = 32
    norm_eps: float = 1e-5
    dropout_rate: float = 0.0
    use_attn_dropout: bool = True
    w_init_scale: float = 1.0
    depth_scaled_init: bool = False
    mlp_type: str = "swiglu"
    cond_type: str = "adaln"
    causal: bool = False


def timestep_embedding(t: jax.Array, dim: int) -> jax.Array:
    half = dim // 2
    freqs = jnp.exp(
        jnp.arange(half, dtype=jnp.float32) * -(jnp.log(10_000.0) / (half - 1))
    )
    args = t.astype(jnp.float32)[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=1)
    if dim % 2 == 1:
        emb = jnp.pad(emb, ((0, 0), (0, 1)))
    return emb


def precompute_freqs_cis(
    head_dim: int, end: int, theta: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
    freqs = 1.0 / (theta ** (jnp.arange(0, head_dim, 2)[: head_dim // 2] / head_dim))
    t = jnp.arange(end)
    freqs = jnp.outer(t, freqs)
    return jnp.cos(freqs), jnp.sin(freqs)


def _unstack_pairs(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    pairs = x.reshape(x.shape[:-1] + (-1, 2))
    return pairs[..., 0], pairs[..., 1]


def apply_rotary_emb(
    xq: jax.Array, xk: jax.Array, freqs_cos: jax.Array, freqs_sin: jax.Array
) -> tuple[jax.Array, jax.Array]:
    xq_r, xq_i = _unstack_pairs(xq)
    xk_r, xk_i = _unstack_pairs(xk)
    cos = freqs_cos[None, :, None, :]
    sin = freqs_sin[None, :, None, :]
    xq_out = jnp.stack([xq_r * cos - xq_i * sin, xq_r * sin + xq_i * cos], axis=-1)
    xk_out = jnp.stack([xk_r * cos - xk_i * sin, xk_r * sin + xk_i * cos], axis=-1)
    return xq_out.reshape(xq.shape), xk_out.reshape(xk.shape)


class RMSNorm(nn.Module):
    dim: int
    eps: float

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        scale = self.param("scale", lambda _key, shape: jnp.ones(shape), (self.dim,))
        return (
            x * jax.lax.rsqrt(jnp.square(x).mean(-1, keepdims=True) + self.eps) * scale
        )


class Dropout1d(nn.Module):
    dropout_rate: float = 0.0

    def __call__(self, x: jax.Array, deterministic: bool = True) -> jax.Array:
        if self.dropout_rate > 0.0 and not deterministic:
            keep = jax.random.bernoulli(
                self.make_rng("dropout"),
                1.0 - self.dropout_rate,
                (x.shape[0], 1, x.shape[-1]),
            )
            x = x * keep / (1.0 - self.dropout_rate)
        return x


class Attention(nn.Module):
    args: ModelArgs

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        freqs_cos: jax.Array,
        freqs_sin: jax.Array,
        train: bool = False,
    ) -> jax.Array:
        args = self.args
        bsz, seqlen, _ = x.shape
        head_dim = args.dim // args.n_heads
        shape = (bsz, seqlen, args.n_heads, head_dim)
        xq = nn.Dense(args.dim, use_bias=False, name="wq")(x).reshape(shape)
        xk = nn.Dense(args.dim, use_bias=False, name="wk")(x).reshape(shape)
        xv = nn.Dense(args.dim, use_bias=False, name="wv")(x).reshape(shape)
        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)
        xq, xk, xv = (a.swapaxes(1, 2) for a in (xq, xk, xv))
        scores = jnp.matmul(xq, xk.swapaxes(2, 3)) / math.sqrt(head_dim)
        if args.causal:
            allowed = jnp.tril(jnp.ones((seqlen, seqlen), dtype=bool))
            scores = jnp.where(allowed[None, None, :, :], scores, -1e9)
        scores = nn.softmax(scores, axis=-1)
        if args.dropout_rate > 0.0 and args.use_attn_dropout:
            scores = nn.Dropout(args.dropout_rate)(scores, deterministic=not train)
        out = jnp.matmul(scores, xv).swapaxes(1, 2).reshape(bsz, seqlen, -1)
        out = nn.Dense(args.dim, use_bias=False, name="wo")(out)
        if args.dropout_rate > 0.0:
            out = Dropout1d(args.dropout_rate)(out, deterministic=not train)
        return out


class FeedForward(nn.Module):
    args: ModelArgs
    w_init_scale: float

    @nn.compact
    def __call__(self, x: jax.Array, train: bool = False) -> jax.Array:
        args = self.args
        hidden = args.hidden_dim
        if hidden is None:
            hidden = int(2 * (4 * args.dim) / 3)
            hidden = args.multiple_of * (
                (hidden + args.multiple_of - 1) // args.multiple_of
            )
        w_init = nn.initializers.variance_scaling(
            self.w_init_scale, "fan_in", "truncated_normal"
        )
        activation = ACTIVATIONS[args.mlp_type]
        w1 = nn.Dense(hidden, use_bias=False, kernel_init=w_init, name="w1")
        w2 = nn.Dense(args.dim, use_bias=False, kernel_init=w_init, name="w2")
        w3 = nn.Dense(hidden, use_bias=False, kernel_init=w_init, name="w3")
        y = w2(activation(w1(x)) * w3(x))
        if args.dropout_rate > 0.0:
            y = Dropout1d(args.dropout_rate)(y, deterministic=not train)
        return y


def _cond_dense(args: ModelArgs, features: int) -> nn.Module:
    if args.cond_type == "adaln":
        return nn.Dense(features, use_bias=True)
    if args.cond_type == "adaln_zero":
        return nn.Dense(
            features,
            use_bias=True,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )
    raise NotImplementedError(args.cond_type)


class TransformerBlock(nn.Module):
    args: ModelArgs

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        freqs_cos: jax.Array,
        freqs_sin: jax.Array,
        cond: jax.Array | None = None,
        train: bool = False,
    ) -> jax.Array:
        args = self.args
        w_init_scale = (
            2.0 / args.n_layers if args.depth_scaled_init else args.w_init_scale
        )
        attention = Attention(args)
        feed_forward = FeedForward(args, w_init_scale)
        if cond is not None:
            activation = ACTIVATIONS[args.mlp_type]
            mods = _cond_dense(args, 6 * args.dim)(activation(cond))[:, None, :]
            shift_att, scale_att, gate_att, shift_mlp, scale_mlp, gate_mlp = jnp.split(
                mods, 6, axis=-1
            )
            norm = nn.LayerNorm(epsilon=args.norm_eps, use_bias=False, use_scale=False)
            ffn_norm = nn.LayerNorm(
                epsilon=args.norm_eps, use_bias=False, use_scale=False
            )
            h = x + gate_att * attention(
                norm(x) * (scale_att + 1.0) + shift_att,
                freqs_cos,
                freqs_sin,
                train=train,
            )
            return h + gate_mlp * feed_forward(
                ffn_norm(h) * (scale_mlp + 1.0) + shift_mlp, train=train
            )
        h = x + attention(
            RMSNorm(args.dim, args.norm_eps)(x), freqs_cos, freqs_sin, train=train
        )
        return h + feed_forward(RMSNorm(args.dim, args.norm_eps)(h), train=train)


class Transformer(nn.Module):
    args: ModelArgs

    @nn.compact
    def __call__(
        self, h: jax.Array, cond: jax.Array | None = None, train: bool = False
    ) -> jax.Array:
        args = self.args
        seqlen = h.shape[1]
        freqs_cos, freqs_sin = precompute_freqs_cis(args.dim // args.n_heads, seqlen)
        for _ in range(args.n_layers):
            h = TransformerBlock(args)(h, freqs_cos, freqs_sin, cond=cond, train=train)
        if cond is not None:
            activation = ACTIVATIONS[args.mlp_type]
            mods = _cond_dense(args, 2 * args.dim)(activation(cond))[:, None, :]
            shift_out, scale_out = jnp.split(mods, 2, axis=-1)
            norm = nn.LayerNorm(epsilon=args.norm_eps, use_bias=False, use_scale=False)
            h = norm(h) * (scale_out + 1.0) + shift_out
        else:
            h = RMSNorm(args.dim, args.norm_eps)(h)
        return nn.Dense(
            args.output_channels, use_bias=False, kernel_init=nn.initializers.zeros
        )(h)


class CondEmbedding(nn.Module):
    embedding_dim: int

    @nn.compact
    def __call__(self, t: jax.Array) -> jax.Array:
        temb = timestep_embedding(t, self.embedding_dim)
        cond = nn.swish(nn.Dense(self.embedding_dim * 4, name="dense0")(temb))
        return nn.Dense(self.embedding_dim)(cond)


class DiscreteClassifier(nn.Module):
    vocab_size: int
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
    use_field_embeddings: bool
    num_field_ids: int
    field_ids: np.ndarray
    causal: bool = False

    @nn.compact
    def __call__(
        self, zt: jax.Array, t: jax.Array | None, train: bool = False
    ) -> jax.Array:
        h = nn.Embed(self.vocab_size + 1, self.dim)(zt)
        if self.use_field_embeddings:
            field_ids = jnp.asarray(self.field_ids)
            h = h + nn.Embed(self.num_field_ids, self.dim)(field_ids)[None, :, :]
        if self.dropout_rate > 0.0:
            h = nn.Dropout(self.dropout_rate)(h, deterministic=not train)
        cond = None
        if t is not None:
            t = t * jnp.ones(zt.shape[0])
            cond = CondEmbedding(self.dim)(t * 1000.0)
        args = ModelArgs(
            dim=self.dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            output_channels=self.vocab_size,
            multiple_of=self.multiple_of,
            norm_eps=self.norm_eps,
            dropout_rate=self.dropout_rate,
            use_attn_dropout=self.use_attn_dropout,
            depth_scaled_init=self.depth_scaled_init,
            mlp_type=self.mlp_type,
            cond_type=self.cond_type,
            causal=self.causal,
        )
        return Transformer(args)(h, cond=cond, train=train)
