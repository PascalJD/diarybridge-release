from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from diarybridge.baselines.data_io import Artifacts


class TokenVAE(nn.Module):
    vocab_size: int
    seq_len: int
    d_embed: int
    enc_hidden: tuple[int, ...]
    d_latent: int
    dec_hidden: tuple[int, ...]

    def setup(self) -> None:
        self.embed = nn.Embed(num_embeddings=self.vocab_size, features=self.d_embed)
        self.pos_embed = self.param(
            "pos_embed",
            nn.initializers.normal(stddev=0.02),
            (self.seq_len, self.d_embed),
        )
        self.enc_layers = [nn.Dense(h) for h in self.enc_hidden]
        self.mu_head = nn.Dense(self.d_latent)
        self.logvar_head = nn.Dense(self.d_latent)
        self.dec_layers = [nn.Dense(h) for h in self.dec_hidden]
        self.dec_out = nn.Dense(self.seq_len * self.d_embed)
        self.out_bias = self.param(
            "out_bias", nn.initializers.zeros, (self.vocab_size,)
        )

    def encode(self, tokens: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = self.embed(tokens) + self.pos_embed[None, :, :]
        b = x.shape[0]
        h = x.reshape((b, self.seq_len * self.d_embed))
        for layer in self.enc_layers:
            h = nn.gelu(layer(h))
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar

    def decode(self, z: jax.Array) -> jax.Array:
        h = z
        for layer in self.dec_layers:
            h = nn.gelu(layer(h))
        out = self.dec_out(h)
        b = out.shape[0]
        return out.reshape((b, self.seq_len, self.d_embed))

    def logits(self, h: jax.Array) -> jax.Array:
        e = self.embed.embedding
        return jnp.einsum("bld,vd->blv", h, e) + self.out_bias[None, None, :]

    def __call__(
        self, tokens: jax.Array, rng: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        mu, logvar = self.encode(tokens)
        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(rng, mu.shape)
        z = mu + std * eps
        h = self.decode(z)
        lg = self.logits(h)
        return lg, mu, logvar


# Loss/step helpers are module-level so the jitted closures are built once
# per fit()/load() call and reused, never rebuilt per training step.


def _masked_recon_kl(
    module: TokenVAE, mask: jax.Array, params: Any, batch: jax.Array, rng: jax.Array
) -> tuple[jax.Array, jax.Array]:
    logits, mu, logvar = module.apply({"params": params}, batch, rng)
    logits = jnp.where(mask[None, :, :], logits, -1e9)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, batch[:, :, None], axis=-1)[:, :, 0]
    recon = jnp.mean(jnp.sum(nll, axis=-1))
    kl = jnp.mean(0.5 * jnp.sum(jnp.exp(logvar) + mu**2 - 1.0 - logvar, axis=-1))
    return recon, kl


def _make_train_step(module: TokenVAE, mask: jax.Array) -> Callable[
    [TrainState, jax.Array, jax.Array, jax.Array],
    tuple[TrainState, jax.Array, jax.Array, jax.Array],
]:
    def loss_fn(
        params: Any, batch: jax.Array, rng: jax.Array, beta_t: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        recon, kl = _masked_recon_kl(module, mask, params, batch, rng)
        loss = recon + beta_t * kl
        return loss, (recon, kl)

    def step(
        state: TrainState, batch: jax.Array, rng: jax.Array, beta_t: jax.Array
    ) -> tuple[TrainState, jax.Array, jax.Array, jax.Array]:
        (loss, (recon, kl)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state.params, batch, rng, beta_t
        )
        new_state = state.apply_gradients(grads=grads)
        return new_state, loss, recon, kl

    return jax.jit(step)


def _make_eval_step(
    module: TokenVAE, mask: jax.Array
) -> Callable[[Any, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def eval_fn(
        params: Any, batch: jax.Array, rng: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _masked_recon_kl(module, mask, params, batch, rng)

    return jax.jit(eval_fn)


def _make_decode_logits(module: TokenVAE) -> Callable[[Any, jax.Array], jax.Array]:
    def decode_logits(params: Any, z: jax.Array) -> jax.Array:
        h = module.apply({"params": params}, z, method=module.decode)
        return module.apply({"params": params}, h, method=module.logits)

    return jax.jit(decode_logits)


def _n_params(params: Any) -> int:
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params)))


def _init_module(module: TokenVAE, init_key: jax.Array) -> Any:
    dummy_tokens = jnp.zeros((1, module.seq_len), dtype=jnp.int32)
    dummy_rng = jax.random.key(0)
    return module.init(init_key, dummy_tokens, dummy_rng)["params"]


class VAESynthesizer:
    def __init__(
        self,
        *,
        d_embed: int = 32,
        enc_hidden: list[int] | None = None,
        d_latent: int = 64,
        dec_hidden: list[int] | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 20,
        beta: float = 1.0,
        kl_warmup_steps: int = 2000,
        temperature: float = 1.0,
        sample_batch: int = 512,
        seed: int = 0,
    ) -> None:
        self.d_embed = d_embed
        self.enc_hidden = list(enc_hidden) if enc_hidden is not None else [512, 256]
        self.d_latent = d_latent
        self.dec_hidden = list(dec_hidden) if dec_hidden is not None else [256, 512]
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.beta = beta
        self.kl_warmup_steps = kl_warmup_steps
        self.temperature = temperature
        self.sample_batch = sample_batch
        self.seed = seed

        self._module: TokenVAE | None = None
        self._params: Any = None
        self._mask: jax.Array | None = None
        self._legality_np: np.ndarray | None = None
        self._vocab_size: int | None = None
        self._seq_len: int | None = None
        self._decode_logits: Callable[[Any, jax.Array], jax.Array] | None = None
        self._train_losses: list[float] = []
        self.fit_info: dict[str, object] = {}

    def _config(self) -> dict[str, Any]:
        return {
            "d_embed": self.d_embed,
            "enc_hidden": list(self.enc_hidden),
            "d_latent": self.d_latent,
            "dec_hidden": list(self.dec_hidden),
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "beta": self.beta,
            "kl_warmup_steps": self.kl_warmup_steps,
            "temperature": self.temperature,
            "sample_batch": self.sample_batch,
            "seed": self.seed,
        }

    def _build_module(self, vocab_size: int, seq_len: int) -> TokenVAE:
        return TokenVAE(
            vocab_size=vocab_size,
            seq_len=seq_len,
            d_embed=self.d_embed,
            enc_hidden=tuple(self.enc_hidden),
            d_latent=self.d_latent,
            dec_hidden=tuple(self.dec_hidden),
        )

    def fit(self, artifacts: Artifacts, split: str) -> None:
        train_tokens = artifacts.split_tokens(split)
        val_tokens = artifacts.split_tokens("val")

        cols = np.arange(artifacts.length)[None, :]
        legal = artifacts.legality[cols, train_tokens]
        if not legal.all():
            row, col = (int(v) for v in np.argwhere(~legal)[0])
            tok = int(train_tokens[row, col])
            raise ValueError(
                f"train token illegal at split-row {row}, position {col}: "
                f"token id {tok} is not mask-legal at that position"
            )

        module = self._build_module(artifacts.vocab_size, artifacts.length)
        mask = jnp.asarray(artifacts.legality)

        root = jax.random.key(self.seed)
        init_key, shuffle_key, step_key, val_key = jax.random.split(root, 4)

        params = _init_module(module, init_key)
        tx = optax.adamw(self.lr, weight_decay=self.weight_decay)
        state = TrainState.create(apply_fn=module.apply, params=params, tx=tx)

        train_step = _make_train_step(module, mask)
        eval_step = _make_eval_step(module, mask)

        train_jnp = jnp.asarray(train_tokens, dtype=jnp.int32)
        val_jnp = jnp.asarray(val_tokens, dtype=jnp.int32)
        n_train = int(train_jnp.shape[0])

        best_val = float("inf")
        best_params: Any = None
        best_epoch = -1
        epochs_no_improve = 0
        global_step = 0
        train_losses: list[float] = []
        final_recon = float("nan")
        final_kl = float("nan")
        epochs_run = 0
        early_stopped = False

        for epoch in range(self.max_epochs):
            perm = np.asarray(
                jax.random.permutation(jax.random.fold_in(shuffle_key, epoch), n_train)
            )

            loss_sum = 0.0
            recon_sum = 0.0
            kl_sum = 0.0
            n_seen = 0
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                batch = train_jnp[idx]
                b = int(batch.shape[0])
                beta_t = self.beta * min(
                    1.0, global_step / max(self.kl_warmup_steps, 1)
                )
                step_rng = jax.random.fold_in(step_key, global_step)
                state, loss, recon, kl = train_step(
                    state, batch, step_rng, jnp.asarray(beta_t, dtype=jnp.float32)
                )
                loss_sum += float(loss) * b
                recon_sum += float(recon) * b
                kl_sum += float(kl) * b
                n_seen += b
                global_step += 1

            epoch_loss = loss_sum / n_seen
            train_losses.append(epoch_loss)
            final_recon = recon_sum / n_seen
            final_kl = kl_sum / n_seen
            epochs_run = epoch + 1

            val_rng = jax.random.fold_in(val_key, epoch)
            val_recon, val_kl = eval_step(state.params, val_jnp, val_rng)
            val_elbo = float(val_recon) + self.beta * float(val_kl)

            if val_elbo < best_val:
                best_val = val_elbo
                best_epoch = epoch
                best_params = jax.tree_util.tree_map(np.asarray, state.params)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    early_stopped = True
                    break

        assert best_params is not None
        restored_params = jax.tree_util.tree_map(jnp.asarray, best_params)

        self._module = module
        self._params = restored_params
        self._mask = mask
        self._legality_np = artifacts.legality.copy()
        self._vocab_size = artifacts.vocab_size
        self._seq_len = artifacts.length
        self._decode_logits = _make_decode_logits(module)
        self._train_losses = train_losses

        self.fit_info = {
            "method": "vae",
            "n_params": _n_params(restored_params),
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "best_val_elbo": best_val,
            "final_train_loss": float(train_losses[-1]),
            "final_train_recon": float(final_recon),
            "final_train_kl": float(final_kl),
            "beta": self.beta,
            "kl_warmup_steps": self.kl_warmup_steps,
            "early_stopped": early_stopped,
            "notes": "no count-consistency mechanism; structural violation rate is a result",
        }

    def sample(self, n: int, seed: int) -> np.ndarray:
        if self._params is None or self._module is None or self._decode_logits is None:
            raise RuntimeError("not fitted")
        assert self._mask is not None and self._seq_len is not None

        params = self._params
        mask = self._mask
        decode_logits = self._decode_logits
        temperature = max(self.temperature, 1e-6)

        key = jax.random.key(seed)
        chunks: list[np.ndarray] = []
        remaining = n
        i = 0
        while remaining > 0:
            m = min(self.sample_batch, remaining)
            chunk_key = jax.random.fold_in(key, i)
            z_key, cat_key = jax.random.split(chunk_key)
            z = jax.random.normal(z_key, (m, self.d_latent), dtype=jnp.float32)
            logits = decode_logits(params, z) / temperature
            logits = jnp.where(mask[None, :, :], logits, -1e9)
            tokens = jax.random.categorical(cat_key, logits, axis=-1)
            chunks.append(np.asarray(tokens, dtype=np.int32))
            remaining -= m
            i += 1

        if not chunks:
            return np.zeros((0, self._seq_len), dtype=np.int32)
        return np.concatenate(chunks, axis=0)

    def save(self, path: Path) -> None:
        if self._params is None or self._legality_np is None:
            raise RuntimeError("not fitted")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "params.msgpack").write_bytes(serialization.to_bytes(self._params))
        config = self._config()
        config["vocab_size"] = self._vocab_size
        config["seq_len"] = self._seq_len
        (path / "config.json").write_text(json.dumps(config))
        np.save(path / "legality_mask.npy", self._legality_np)
        (path / "fit_info.json").write_text(json.dumps(self.fit_info))

    def load(self, path: Path) -> None:
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        vocab_size = int(config["vocab_size"])
        seq_len = int(config["seq_len"])

        self.d_embed = int(config["d_embed"])
        self.enc_hidden = list(config["enc_hidden"])
        self.d_latent = int(config["d_latent"])
        self.dec_hidden = list(config["dec_hidden"])
        self.lr = float(config["lr"])
        self.weight_decay = float(config["weight_decay"])
        self.batch_size = int(config["batch_size"])
        self.max_epochs = int(config["max_epochs"])
        self.patience = int(config["patience"])
        self.beta = float(config["beta"])
        self.kl_warmup_steps = int(config["kl_warmup_steps"])
        self.temperature = float(config["temperature"])
        self.sample_batch = int(config["sample_batch"])
        self.seed = int(config["seed"])

        module = self._build_module(vocab_size, seq_len)
        template = _init_module(module, jax.random.key(0))
        raw = (path / "params.msgpack").read_bytes()
        params = serialization.from_bytes(template, raw)

        self._module = module
        self._params = params
        self._legality_np = np.load(path / "legality_mask.npy")
        self._mask = jnp.asarray(self._legality_np)
        self._vocab_size = vocab_size
        self._seq_len = seq_len
        self._decode_logits = _make_decode_logits(module)
        self.fit_info = json.loads((path / "fit_info.json").read_text())
