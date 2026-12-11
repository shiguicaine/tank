"""CNN + MLP 双分支特征提取器与 Actor-Critic 头（方案 3.1）。

    map: (5, 100, 160) 语义栅格 ── Conv16/32/64, stride2 ── Flatten ── Linear 128
    vec: (102,) 结构化状态 ── Linear 128 ── ReLU ── Linear 128
                          └──────── concat 256 ────────┘
                                   ├── Actor: 128 → 64 → 18 logits
                                   └── Critic: 128 → 64 → 1
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import VEC_DIM


class DualBranchFeatures(nn.Module):
    def __init__(self, map_channels: int = 5, vec_dim: int = VEC_DIM,
                 cnn_out: int = 128, mlp_out: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(map_channels, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.LazyLinear(cnn_out), nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            nn.Linear(vec_dim, mlp_out), nn.ReLU(inplace=True),
            nn.Linear(mlp_out, mlp_out), nn.ReLU(inplace=True),
        )
        self.out_dim = cnn_out + mlp_out

    def forward(self, map_t: torch.Tensor, vec_t: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.cnn(map_t), self.mlp(vec_t)], dim=-1)


class ActorCritic(nn.Module):
    def __init__(self, map_channels: int = 5, vec_dim: int = VEC_DIM,
                 cnn_out: int = 128, mlp_out: int = 128,
                 hidden: int = 64, n_actions: int = 18) -> None:
        super().__init__()
        self.features = DualBranchFeatures(map_channels, vec_dim, cnn_out, mlp_out)
        feat = self.features.out_dim
        self.actor = nn.Sequential(
            nn.Linear(feat, 128), nn.ReLU(inplace=True),
            nn.Linear(128, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(feat, 128), nn.ReLU(inplace=True),
            nn.Linear(128, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.n_actions = n_actions

    def forward(self, map_t: torch.Tensor, vec_t: torch.Tensor):
        feat = self.features(map_t, vec_t)
        return self.actor(feat), self.critic(feat).squeeze(-1)


def build_model(cfg, map_shape=(5, 100, 160), vec_dim: int = VEC_DIM) -> ActorCritic:
    """按 NetConfig 建网络，并用一次 dummy 前向把 LazyLinear 定形。"""
    map_shape = tuple(map_shape)
    model = ActorCritic(
        map_channels=map_shape[0],
        vec_dim=vec_dim,
        cnn_out=cfg.cnn_out,
        mlp_out=cfg.mlp_out,
        hidden=cfg.hidden,
        n_actions=cfg.n_actions,
    )
    with torch.no_grad():
        model(torch.zeros(1, *map_shape), torch.zeros(1, vec_dim))
    return model
