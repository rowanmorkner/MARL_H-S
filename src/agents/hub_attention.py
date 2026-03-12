"""Attention-based feature extractor for the Hub agent."""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class HubAttentionExtractor(BaseFeaturesExtractor):
    """
    Attention-based feature extractor for the Hub agent.

    Reshapes flat obs (4*N + 3) into N landlord vectors of 4 features each,
    runs self-attention to learn relational patterns, then mean-pools and
    concatenates market globals.

    Output: fixed-size (embed_dim + 3) regardless of N.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        num_landlords: int,
        embed_dim: int = 32,
        num_heads: int = 2,
    ):
        super().__init__(observation_space, features_dim=embed_dim + 3)
        self.num_landlords = num_landlords
        self._n_feats = 4 * num_landlords
        self.landlord_proj = nn.Linear(4, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.globals_proj = nn.Linear(3, 3)

        # JIT-compile the core forward path for faster execution
        self._compiled_core = torch.compile(self._core_forward, disable=not _torch_compile_available())

    def _core_forward(self, landlord_feats: torch.Tensor, market_globals: torch.Tensor) -> torch.Tensor:
        x = self.landlord_proj(landlord_feats)
        attn_out, _ = self.attention(x, x, x)
        pooled = attn_out.mean(dim=1)
        globals_out = self.globals_proj(market_globals)
        return torch.cat([pooled, globals_out], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        landlord_feats = obs[:, :self._n_feats].reshape(-1, self.num_landlords, 4)
        market_globals = obs[:, self._n_feats:]
        return self._compiled_core(landlord_feats, market_globals)


def _torch_compile_available() -> bool:
    """Check if torch.compile is usable (PyTorch 2.0+ with a working backend)."""
    try:
        return hasattr(torch, "compile") and torch.__version__ >= "2.0"
    except Exception:
        return False
