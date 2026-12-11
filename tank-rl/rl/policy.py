"""策略封装：观测 -> 动作 / 价值，训练与部署共用，含存盘与兼容性检查。"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from .config import VEC_DIM
from .features import build_model

CKPT_META = "meta"


class Policy:
    """Actor-Critic 的推理/训练包装。"""

    def __init__(self, cfg, map_shape=(5, 100, 160), vec_dim: int = VEC_DIM,
                 device: str = "cpu") -> None:
        self.cfg = cfg
        self.map_shape = tuple(map_shape)
        self.vec_dim = int(vec_dim)
        self.device = torch.device(device)
        self.model = build_model(cfg, self.map_shape, self.vec_dim).to(self.device)
        self.n_actions = cfg.n_actions

    # ------------------------------------------------------------ 张量
    def batch(self, obs_list: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        maps = np.stack([o["map"] for o in obs_list])
        vecs = np.stack([o["vec"] for o in obs_list])
        return (
            torch.as_tensor(maps, dtype=torch.float32, device=self.device),
            torch.as_tensor(vecs, dtype=torch.float32, device=self.device),
        )

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = False):
        """单条观测 -> (动作, logp, 价值, 熵)。"""
        map_t, vec_t = self.batch([obs])
        logits, value = self.model(map_t, vec_t)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return (int(action.item()), float(dist.log_prob(action).item()),
                float(value.item()), float(dist.entropy().item()))

    @torch.no_grad()
    def act_batch(self, obs_list: list[dict], deterministic: bool = False):
        """批量推理：一次前向给出 N 个环境的动作 / logp / 价值。"""
        map_t, vec_t = self.batch(obs_list)
        logits, value = self.model(map_t, vec_t)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()
        logps = dist.log_prob(actions)
        return (actions.cpu().numpy(), logps.cpu().numpy(),
                value.cpu().numpy())

    @torch.no_grad()
    def values(self, obs_list: list[dict]):
        """一批观测的自举价值（用于 GAE 最后一步）。"""
        map_t, vec_t = self.batch(obs_list)
        _, value = self.model(map_t, vec_t)
        return value.cpu().numpy()

    def evaluate(self, maps: torch.Tensor, vecs: torch.Tensor, actions: torch.Tensor):
        logits, value = self.model(maps, vecs)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return logp, entropy, value

    # ------------------------------------------------------------ 存盘
    def save(self, path: str, extra: dict | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = {
            "map_shape": list(self.map_shape),
            "vec_dim": self.vec_dim,
            "n_actions": self.n_actions,
            "net": {
                "cnn_out": self.cfg.cnn_out,
                "mlp_out": self.cfg.mlp_out,
                "hidden": self.cfg.hidden,
            },
        }
        if extra:
            meta.update(extra)
        # 先写临时文件再原子替换：训练被中断也不会留下半截权重
        tmp = path + ".tmp"
        torch.save({"model": self.model.state_dict(), CKPT_META: meta}, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, cfg=None, device: str = "cpu") -> "Policy":
        from .config import NetConfig

        data = torch.load(path, map_location=device, weights_only=False)
        meta = data.get(CKPT_META, {})
        net = meta.get("net", {})
        net_cfg = cfg or NetConfig(
            cnn_out=net.get("cnn_out", 128),
            mlp_out=net.get("mlp_out", 128),
            hidden=net.get("hidden", 64),
            n_actions=meta.get("n_actions", 18),
        )
        policy = cls(
            net_cfg,
            map_shape=tuple(meta.get("map_shape", (5, 100, 160))),
            vec_dim=int(meta.get("vec_dim", VEC_DIM)),
            device=device,
        )
        policy.model.load_state_dict(data["model"])
        policy.model.eval()
        policy.meta = meta
        return policy

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


__all__ = ["Policy", "softmax_np", "F"]
