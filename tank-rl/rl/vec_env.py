"""同进程向量化环境：N 个 DuelEnv 轮流 step，结束自动重置。

之所以不用 multiprocessing：引擎是纯 Python + pygame，进程间传观测的开销
比省下的 GIL 还大；CPU 训练用同进程足够，需要时再换 SubprocVecEnv。
"""

from __future__ import annotations

import numpy as np

from .config import RLConfig
from .env import DuelEnv


class VecDuelEnv:
    def __init__(self, cfg: RLConfig | None = None, n_envs: int = 8,
                 opponent="base:normal", seed: int | None = None,
                 opponent_provider=None) -> None:
        self.cfg = cfg or RLConfig()
        self.n_envs = int(n_envs)
        base = 1000 if seed is None else int(seed) * 997
        self.envs = [
            DuelEnv(self.cfg, opponent=opponent, seed=base + i,
                    opponent_provider=opponent_provider)
            for i in range(self.n_envs)
        ]
        self.obs = [None] * self.n_envs
        self.ep_returns = np.zeros(self.n_envs, dtype=np.float32)
        self.ep_lens = np.zeros(self.n_envs, dtype=np.int64)
        self.recent = []

    def reset(self):
        for env in self.envs:
            obs, _ = env.reset()
            env_obs = obs
            self.obs[self.envs.index(env)] = env_obs
        self.ep_returns[:] = 0.0
        self.ep_lens[:] = 0
        return self.obs

    def step(self, actions):
        obs_list, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, reward, done, truncated, info = env.step(int(actions[i]))
            self.ep_returns[i] += reward
            self.ep_lens[i] += 1
            if done:
                info = dict(info)
                info["ep_return"] = float(self.ep_returns[i])
                info["ep_len"] = int(self.ep_lens[i])
                self.recent.append(info)
                self.ep_returns[i] = 0.0
                self.ep_lens[i] = 0
                obs, _ = env.reset()
            obs_list.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        self.obs = obs_list
        return obs_list, np.asarray(rewards, dtype=np.float32), \
            np.asarray(dones, dtype=np.float32), infos

    def drain_episodes(self) -> list[dict]:
        out = self.recent
        self.recent = []
        return out
