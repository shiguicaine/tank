"""PPO：采样缓冲 + GAE + 裁剪目标函数。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Rollout:
    def __init__(self, n_envs: int, n_steps: int, obs_dim: int, n_actions: int) -> None:
        self.obs = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, n_envs, n_actions), dtype=np.float32)
        self.logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.ptr = 0

    def add(self, obs, actions, logp, values, rewards, dones) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = actions
        self.logp[i] = logp
        self.values[i] = values
        self.rewards[i] = rewards
        self.dones[i] = dones
        self.ptr += 1

    def compute_gae(self, last_value: np.ndarray, gamma: float = 0.99,
                    lam: float = 0.95):
        adv = np.zeros_like(self.rewards)
        last = np.zeros(self.n_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            last = delta + gamma * lam * nonterminal * last
            adv[t] = last
        returns = adv + self.values
        return adv, returns


def ppo_update(model: nn.Module, optimizer: torch.optim.Optimizer,
               rollout: Rollout, last_value: np.ndarray,
               epochs: int = 4, minibatch: int = 256, clip: float = 0.2,
               value_coef: float = 0.5, entropy_coef: float = 0.01,
               max_grad_norm: float = 0.5, gamma: float = 0.99,
               lam: float = 0.95) -> dict:
    adv, returns = rollout.compute_gae(last_value, gamma, lam)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n_steps, n_envs = rollout.n_steps, rollout.n_envs
    obs = torch.as_tensor(rollout.obs.reshape(-1, rollout.obs.shape[-1]))
    actions = torch.as_tensor(rollout.actions.reshape(-1, rollout.actions.shape[-1]))
    old_logp = torch.as_tensor(rollout.logp.reshape(-1))
    adv_t = torch.as_tensor(adv.reshape(-1))
    ret_t = torch.as_tensor(returns.reshape(-1))

    batch = obs.shape[0]
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
    n_updates = 0

    for _ in range(epochs):
        perm = torch.randperm(batch)
        for start in range(0, batch, minibatch):
            idx = perm[start:start + minibatch]
            logp, entropy, value = model.evaluate(obs[idx], actions[idx])
            ratio = torch.exp(logp - old_logp[idx])
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_t[idx]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(value, ret_t[idx])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["policy_loss"] += float(policy_loss)
                stats["value_loss"] += float(value_loss)
                stats["entropy"] += float(entropy.mean())
                stats["kl"] += float((old_logp[idx] - logp).mean())
            n_updates += 1

    for k in stats:
        stats[k] /= max(1, n_updates)
    return stats
