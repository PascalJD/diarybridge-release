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

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class MaskingSchedule:
    schedule_type: str = "cosine"
    eps: float = 1e-4

    def _alpha(self, t: jax.Array) -> jax.Array:
        if self.schedule_type == "cosine":
            return 1.0 - jnp.cos(math.pi / 2.0 * (1.0 - t))
        raise NotImplementedError(self.schedule_type)

    def _dalpha(self, t: jax.Array) -> jax.Array:
        if self.schedule_type == "cosine":
            return -math.pi / 2.0 * jnp.sin(math.pi / 2.0 * (1.0 - t))
        raise NotImplementedError(self.schedule_type)

    def alpha(self, t: jax.Array) -> jax.Array:
        return (1.0 - 2.0 * self.eps) * self._alpha(t) + self.eps

    def dalpha(self, t: jax.Array) -> jax.Array:
        return (1.0 - 2.0 * self.eps) * self._dalpha(t)

    def dgamma_times_alpha(self, t: jax.Array) -> jax.Array:
        return self.dalpha(t) / (1.0 - self.alpha(t))

    def time_from_mask_rate(self, m: jax.Array) -> jax.Array:
        # t whose expected masked fraction is m, i.e. alpha(t) = 1 - m (clamped to eps)
        target = jnp.clip((1.0 - m - self.eps) / (1.0 - 2.0 * self.eps), 0.0, 1.0)
        if self.schedule_type == "cosine":
            return 1.0 - 2.0 / math.pi * jnp.arccos(jnp.clip(1.0 - target, -1.0, 1.0))
        raise NotImplementedError(self.schedule_type)


def sampling_grid(
    i: jax.Array, num_steps: int, grid: str
) -> tuple[jax.Array, jax.Array]:
    t = (num_steps - i) / num_steps
    s = t - 1.0 / num_steps
    if grid == "cosine":
        t = jnp.cos(math.pi / 2.0 * (1.0 - t))
        s = jnp.cos(math.pi / 2.0 * (1.0 - s))
    else:
        raise NotImplementedError(grid)
    return s, t
