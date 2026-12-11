"""Gymnasium 环境：把一局 1v1 对局包装成标准 RL 接口。

观测：{"map": (5,100,160) float32, "vec": (102,) float32}（每局随机出生槽位）
动作：Discrete(18)，每个动作重复 frame_skip 个物理帧
奖励：rl/reward.py
结束：回合进入 round_over（不是对手阵亡就结束，还要躲流弹）
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from tankbattle.agents import Agent, BotAgent, RandomAgent
from tankbattle.config import MatchConfig, ROUND_LIMIT
from tankbattle.entities import InputState

from . import action as act_mod
from .config import RLConfig
from .gym_compat import Box, Dict, Discrete, Env
from .headless import make_match
from .observation import VEC_DIM, ObsBuilder
from .reward import RewardShaper

PATH_INDEX = 99          # build_vector 里「到敌人的路径距离」所在下标（见 rl/observation.py）
SPECIAL_OPPONENTS = {"random": "random"}


class _HoldAgent(Agent):
    """把「当前动作」保持住，供 Match 每帧读取。"""

    def __init__(self) -> None:
        self.inp = InputState()
        self.tank = None

    def act(self, match, tank, dt):
        self.tank = tank
        return self.inp


def make_opponent_agent(spec, seed: int, tank=None):
    """把对手描述变成 Agent：随机 / 基础规则 / 进阶 / 专家 / 已有 Agent。"""
    if isinstance(spec, Agent):
        return spec
    if callable(spec):
        made = spec(seed)
        return made if isinstance(made, Agent) else make_opponent_agent(made, seed)
    if spec in SPECIAL_OPPONENTS:
        return RandomAgent(seed)
    if isinstance(spec, str) and spec.startswith("base:"):
        return BotAgent(spec.split(":", 1)[1], seed)
    if spec in ("advanced", "expert"):
        from tankbattle.opponents import create_controller, get_opponent

        controller = create_controller(get_opponent(spec), tank, __import__("random").Random(seed))
        if isinstance(controller, Agent):
            return controller
        raise ValueError(f"对手 {spec} 不是 Agent")
    raise ValueError(f"未知对手: {spec!r}")


class DuelEnv(Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: RLConfig | None = None,
        opponent="base:normal",
        seed: int | None = None,
        opponent_provider: Callable[[int], object] | None = None,
    ) -> None:
        self.cfg = cfg or RLConfig()
        self.ecfg = self.cfg.env
        self.base_opponent = opponent
        self.opponent_provider = opponent_provider
        self.rng = np.random.default_rng(seed if seed is not None else self.ecfg.seed)
        self._episode = 0

        self.obs_builder = ObsBuilder(self.ecfg.cell, self.ecfg.map_h, self.ecfg.map_w)
        self.observation_space = Dict({
            "map": Box(0.0, 1.0, (self.ecfg.map_channels, self.ecfg.map_h, self.ecfg.map_w), np.float32),
            "vec": Box(-5.0, 5.0, (VEC_DIM,), np.float32),
        })
        self.action_space = Discrete(act_mod.N_ACTIONS)

        self.agent = _HoldAgent()
        self.shaper = RewardShaper(self.ecfg.reward)
        self.slot = 0            # 本局学习者占哪个槽（训练时随机，消除出生点偏差）
        self.match = None
        self.tank = None
        self.opponent = None
        self.steps = 0
        self.ep_stats = {}
        self.max_decisions = int(ROUND_LIMIT / self.ecfg.dt / max(1, self.ecfg.frame_skip)) + 40

    # ------------------------------------------------------------ 重置
    def _pick_opponent_spec(self) -> object:
        if self.opponent_provider is not None:
            return self.opponent_provider(self._episode)
        return self.base_opponent

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._episode += 1
        ep_seed = int(self.rng.integers(0, 2**31 - 1))
        spec = self._pick_opponent_spec()
        self.opponent = make_opponent_agent(spec, ep_seed)
        self.agent.inp = InputState()
        # 训练随机槽位（评估时也可固定）：两个出生角难度不同，随机能让策略更稳。
        self.slot = int(self.rng.integers(0, 2))
        other = 1 - self.slot
        mcfg = MatchConfig(humans=0, bots=0, target=self.ecfg.target, profile="base:normal")
        self.match = make_match(
            mcfg,
            agents={self.slot: self.agent, other: self.opponent},
            seed=ep_seed,
            skip_countdown=self.ecfg.skip_countdown,
        )
        self.shaper.slot = self.slot
        self.tank = self.match.tanks[self.slot]
        self.steps = 0
        obs = self.obs_builder.build(self.match, self.tank)
        self.shaper.reset(float(obs["vec"][PATH_INDEX]))
        self.ep_stats = {"win": 0, "draw": 0, "lose": 0, "kills": 0, "deaths": 0,
                         "self_kills": 0, "shots": 0,
                         "reason": "", "time": 0.0, "opponent": str(spec)}
        return obs, {"seed": ep_seed, "opponent": str(spec), "slot": self.slot}

    # ------------------------------------------------------------ 单步
    def step(self, action: int):
        self.agent.inp = act_mod.to_input(action)
        reward = self.cfg.env.reward.step
        forward = self.agent.inp.up or self.agent.inp.down
        done = False
        for _ in range(self.ecfg.frame_skip):
            before = self.tank.pos.copy()
            self.match.update(self.ecfg.dt)
            moved = (self.tank.pos - before).length()
            reward += self.shaper.wall_bump(forward and self.tank.alive, moved)
            r_ev, stats = self.shaper.events(self.match.events)
            self.match.events.clear()
            reward += r_ev
            self.ep_stats["kills"] += stats["kills"]
            self.ep_stats["deaths"] += stats["deaths"]
            self.ep_stats["self_kills"] += stats["self_kills"]
            self.ep_stats["shots"] += stats["shots"]
            if self.match.phase in ("round_over", "finished"):
                done = True
                break

        self.steps += 1
        truncated = self.steps >= self.max_decisions
        obs = self.obs_builder.build(self.match, self.tank)
        reward += self.shaper.shaping(float(obs["vec"][PATH_INDEX]), self.cfg.ppo.gamma)

        winner = self.match.winner.slot if self.match.winner is not None else None
        info = {"opponent": self.ep_stats["opponent"]}
        if done or truncated:
            reward += self.shaper.terminal(winner, self.match.round_reason)
            if winner == self.slot:
                outcome = "win"
            elif winner is None:
                outcome = "draw"
            else:
                outcome = "lose"
            self.ep_stats[outcome] += 1
            self.ep_stats["reason"] = self.match.round_reason
            self.ep_stats["time"] = self.match.round_time
            info.update(self.ep_stats)
            info["outcome"] = outcome
            done = True

        return obs, float(reward), done, False, info

    # ------------------------------------------------------------ 杂项
    def set_opponent(self, spec) -> None:
        self.base_opponent = spec

    def close(self) -> None:
        self.match = None
