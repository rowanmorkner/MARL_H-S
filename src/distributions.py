"""
Batched MultiCategorical distribution for SB3 hub policies.

SB3's built-in ``MultiCategoricalDistribution`` creates N separate
``Categorical`` objects in a Python for-loop — O(N) Python overhead per
``sample()``, ``log_prob()``, and ``entropy()`` call.  For hub policies
with ``MultiDiscrete([5]*N)`` action spaces, this is the dominant
bottleneck (profiled at 17x slower than necessary for N=20).

``BatchedMultiCategorical`` replaces the N Categoricals with a single
batched ``Categorical(logits=logits.view(batch, N, cat_size))``,
reducing all distribution ops to O(1) kernel launches.

Constraint: all sub-spaces must have the same number of categories.
This is always true for the hub action space (5 price actions per landlord).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from stable_baselines3.common.distributions import MultiCategoricalDistribution


class BatchedMultiCategorical(MultiCategoricalDistribution):
    """Vectorized drop-in replacement for SB3's MultiCategoricalDistribution.

    Subclasses the original so ``isinstance()`` checks in
    ``ActorCriticPolicy._get_action_dist_from_latent()`` still pass.
    """

    def __init__(self, action_dims: list[int]):
        super().__init__(action_dims)
        assert len(set(action_dims)) == 1, (
            f"BatchedMultiCategorical requires uniform sub-space sizes, "
            f"got {set(action_dims)}"
        )
        self.n_dims = len(action_dims)
        self.cat_size = action_dims[0]
        self._batched_dist: Categorical | None = None

    def proba_distribution(
        self, action_logits: torch.Tensor,
    ) -> BatchedMultiCategorical:
        # action_logits: (batch, n_dims * cat_size)  or  (n_dims * cat_size,)
        batch_shape = action_logits.shape[:-1]
        self._batched_dist = Categorical(
            logits=action_logits.view(*batch_shape, self.n_dims, self.cat_size),
        )
        return self

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        # actions: (batch, n_dims) — stored as float32 in SB3 rollout buffer
        return self._batched_dist.log_prob(actions.long()).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return self._batched_dist.entropy().sum(dim=-1)

    def sample(self) -> torch.Tensor:
        return self._batched_dist.sample()

    def mode(self) -> torch.Tensor:
        return torch.argmax(self._batched_dist.probs, dim=-1)

    def actions_from_params(
        self, action_logits: torch.Tensor, deterministic: bool = False,
    ) -> torch.Tensor:
        self.proba_distribution(action_logits)
        return self.mode() if deterministic else self.sample()

    def log_prob_from_params(
        self, action_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.proba_distribution(action_logits)
        actions = self.sample()
        return actions, self.log_prob(actions)
