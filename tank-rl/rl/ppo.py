"""PPO 训练核心：Rollout 缓冲、GAE、裁剪更新。

网络与策略见 rl/features.py / rl/policy.py；采样循环在 scripts/train_ppo.py。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .reward import explained_var, gae


class RolloutBuffer:
    """固定长度的 T×N 采样缓冲。map 用 uint8 存，省内存。"""

    def __init__(self, n_steps: int, n_envs: int, map_shape, vec_dim: int) -> None:
        self.n_steps = int(n_steps)
        self.n_envs = int(n_envs)
        self.map_shape = tuple(map_shape)
        self.vec_dim = int(vec_dim)
        self.maps = np.zeros((self.n_steps, self.n_envs, *self.map_shape), dtype=np.uint8)
        self.vecs = np.zeros((self.n_steps, self.n_envs, self.vec_dim), dtype=np.float32)
        self.actions = np.zeros((self.n_steps, self.n_envs), dtype=np.int64)
        self.logps = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.rewards = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.dones = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.adv = np.zeros_like(self.rewards)
        self.ret = np.zeros_like(self.rewards)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def add(self, obs_batch, actions, logps, values, rewards, dones) -> None:
        t = self.ptr
        for i, obs in enumerate(obs_batch):
            self.maps[t, i] = np.clip(obs["map"] * 255.0, 0, 255).astype(np.uint8)
            self.vecs[t, i] = obs["vec"]
        self.actions[t] = actions
        self.logps[t] = logps
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.ptr += 1

    def compute(self, last_values, gamma: float, lam: float) -> None:
        adv, ret = gae(self.rewards, self.values, self.dones, gamma, lam, last_values)
        self.adv = adv
        self.ret = ret

    def flat(self) -> dict:
        return {
            "maps": torch.as_tensor(self.maps.reshape(-1, *self.map_shape), dtype=torch.float32) / 255.0,
            "vecs": torch.as_tensor(self.vecs.reshape(-1, self.vec_dim), dtype=torch.float32),
            "actions": torch.as_tensor(self.actions.reshape(-1), dtype=torch.long),
            "logps": torch.as_tensor(self.logps.reshape(-1), dtype=torch.float32),
            "values": torch.as_tensor(self.values.reshape(-1), dtype=torch.float32),
            "adv": torch.as_tensor(self.adv.reshape(-1), dtype=torch.float32),
            "ret": torch.as_tensor(self.ret.reshape(-1), dtype=torch.float32),
        }


class PPOTrainer:
    def __init__(self, policy, cfg, lr: float | None = None) -> None:
        self.policy = policy
        self.cfg = cfg
        self.optim = torch.optim.Adam(policy.model.parameters(), lr=lr or cfg.lr, eps=1e-5)

    def update(self, buf: RolloutBuffer) -> dict:
        """跑完 epochs × minibatch，返回训练统计。"""
        cfg = self.cfg
        data = buf.flat()
        total = data["actions"].shape[0]
        adv = data["adv"]
        if total > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(total)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                 "clip_frac": 0.0, "ev": 0.0, "n": 0}
        self.policy.train_mode()
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for start in range(0, total, cfg.batch_size):
                mb = idx[start:start + cfg.batch_size]
                maps = data["maps"][mb].to(self.policy.device)
                vecs = data["vecs"][mb].to(self.policy.device)
                actions = data["actions"][mb].to(self.policy.device)
                old_logp = data["logps"][mb].to(self.policy.device)
                mb_adv = adv[mb].to(self.policy.device)
                mb_ret = data["ret"][mb].to(self.policy.device)

                logp, entropy, value = self.policy.evaluate(maps, vecs, actions)
                ratio = torch.exp(logp - old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(value, mb_ret)
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy * entropy.mean()

                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.model.parameters(), cfg.max_grad)
                self.optim.step()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.mean().item())
                stats["clip_frac"] += float((torch.abs(ratio - 1.0) > cfg.clip).float().mean().item())
                stats["n"] += 1
        n = max(1, stats["n"])
        self.policy.eval_mode()
        return {
            "policy_loss": stats["policy_loss"] / n,
            "value_loss": stats["value_loss"] / n,
            "entropy": stats["entropy"] / n,
            "clip_frac": stats["clip_frac"] / n,
            "explained_var": explained_var(
                data["values"].numpy(), data["ret"].numpy()
            ),
        }
