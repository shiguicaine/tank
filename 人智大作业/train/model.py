"""策略网络：一个小型 MLP，输入观测向量，输出 5 个按键的 Bernoulli logits 和状态价值。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Independent


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 51, n_actions: int = 5, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> Independent:
        logits, _ = self.forward(obs)
        return Independent(Bernoulli(logits=logits), 1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        x = torch.as_tensor(obs, dtype=torch.float32)
        logits, value = self.forward(x)
        if deterministic:
            action = (logits > 0).float()
        else:
            action = torch.bernoulli(torch.sigmoid(logits))
        dist = Independent(Bernoulli(logits=logits), 1)
        logp = dist.log_prob(action)
        return action.numpy(), logp.numpy(), value.numpy()

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        logits, value = self.forward(obs)
        dist = Independent(Bernoulli(logits=logits), 1)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return logp, entropy, value


def save_model(model: ActorCritic, path: str, meta: dict | None = None) -> None:
    torch.save({
        "model": model.state_dict(),
        "obs_dim": model.obs_dim,
        "n_actions": model.n_actions,
        "hidden": model.hidden,
        "meta": meta or {},
    }, path)


def load_model(path: str, device: str = "cpu") -> ActorCritic:
    blob = torch.load(path, map_location=device, weights_only=False)
    model = ActorCritic(blob["obs_dim"], blob["n_actions"], blob["hidden"])
    model.load_state_dict(blob["model"])
    model.eval()
    return model
