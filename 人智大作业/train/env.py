"""无头训练环境：把 1v1 对局包装成标准的 reset/step 接口。

不渲染、不发声、不等待真实时间，一步就是固定的 4 帧（1/15 秒），
单进程能跑几千步/秒，用来做强化学习采样。

用法：
    env = TankEnv(seed=0)
    obs = env.reset(opponent="base:normal")
    obs, reward, done, info = env.step(action)   # action: 长度 5 的 0/1 数组
"""

from __future__ import annotations

import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import importlib

import numpy as np

from tankbattle.agents import Agent, BotAgent, RandomAgent
from tankbattle.config import MatchConfig
from tankbattle.entities import InputState
from tankbattle.game import Game, Match
from tankbattle.observation import OBS_DIM, build_observation

DT = 1.0 / 60.0
FRAME_SKIP = 4              # 每个决策重复 4 帧
MAX_STEPS = 900             # 一回合最多 60 秒（900 个决策）

_EXTERNAL = {
    "advanced": ("tankbattle.ai_advanced", "AdvancedBotAgent"),
    "expert": ("tankbattle.ai_expert", "ExpertBotAgent"),
    "learned": ("tankbattle.learned", "LearnedAgent"),
}


def make_agent(spec: str, seed: int) -> Agent:
    """按名字创建对手控制器。"""
    if spec.startswith("base:"):
        return BotAgent(spec.split(":", 1)[1], seed)
    if spec == "random":
        return RandomAgent(seed)
    if spec in _EXTERNAL:
        module_name, class_name = _EXTERNAL[spec]
        module = importlib.import_module(module_name)
        return getattr(module, class_name)(seed)
    raise SystemExit(f"未知对手：{spec}")


class _ActionSlot(Agent):
    """占位控制器：真正的动作由 TankEnv.step 提前写入。"""

    def __init__(self) -> None:
        self.action = (False, False, False, False, False)

    def act(self, match, tank, dt: float) -> InputState:
        up, down, left, right, fire = self.action
        return InputState(up=up, down=down, left=left, right=right, fire=fire)


class TankEnv:
    """1v1：槽位 0 是学习中的智能体，槽位 1 是对手。"""

    def __init__(self, seed: int = 0, opponents: tuple[str, ...] = ("base:normal",),
                 max_steps: int = MAX_STEPS, reward_cfg: dict | None = None,
                 frame_skip: int = FRAME_SKIP) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.game = Game(seed=seed, mute=True)
        self.opponents = tuple(opponents) or ("base:normal",)
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.reward_cfg = {
            "kill": 1.0,
            "death": -1.0,
            "win": 1.0,
            "draw": -1.0,
            "step": -0.001,
            "aim": 0.01,
            **(reward_cfg or {}),
        }
        self.match: Match | None = None
        self.slot_agent = _ActionSlot()
        self.steps = 0
        self.opponent_spec = self.opponents[0]

    # ------------------------------------------------------------ 环境接口
    def reset(self, opponent: str | None = None, seed: int | None = None) -> np.ndarray:
        self.steps = 0
        if seed is not None:
            self.rng.seed(seed)
        self.opponent_spec = opponent or self.rng.choice(self.opponents)
        agent = make_agent(self.opponent_spec, self.rng.randrange(1 << 30))
        cfg = MatchConfig(0, 0, 1)
        self.match = Match(self.game, cfg, self.rng,
                           agents={0: self.slot_agent, 1: agent}, headless=True)
        self.match.phase = "live"
        return build_observation(self.match, self.match.tanks[0])

    def _advance(self, action) -> tuple[float, bool, dict]:
        assert self.match is not None, "先调用 reset()"
        match = self.match
        me, enemy = match.tanks[0], match.tanks[1]
        enemy_alive_before = enemy.alive
        me_alive_before = me.alive

        self.slot_agent.action = tuple(bool(a) for a in action)
        match.update(DT, None)
        self.steps += 1

        r = self.reward_cfg["step"]
        info = {"opponent": self.opponent_spec, "winner": None, "steps": self.steps}

        if me.alive and enemy.alive:
            # 瞄准塑形：看得见对手且车头大致朝向它时给一点奖励
            dx = enemy.pos.x - me.pos.x
            dy = enemy.pos.y - me.pos.y
            dist = max(1e-3, float((enemy.pos - me.pos).length()))
            if match.maze.line_clear(me.pos, enemy.pos):
                fwd = me.forward
                cos_bearing = max(0.0, (fwd.x * dx + fwd.y * dy) / dist)
                r += self.reward_cfg["aim"] * cos_bearing

        killed = enemy_alive_before and not enemy.alive
        died = me_alive_before and not me.alive
        if killed:
            r += self.reward_cfg["kill"]
        if died:
            r += self.reward_cfg["death"]

        done = killed or died or self.steps >= self.max_steps
        if done:
            if died:
                info["winner"] = "enemy"
            elif killed:
                info["winner"] = "me"
                r += self.reward_cfg["win"]
            else:
                # 超时按失败处理，避免智能体学会躲起来拖平局
                info["winner"] = None
                r += self.reward_cfg["draw"]
        return float(r), bool(done), info

    def step(self, action) -> tuple[np.ndarray, float, bool, dict]:
        total = 0.0
        done = False
        info: dict = {}
        for _ in range(self.frame_skip):
            r, done, info = self._advance(action)
            total += r
            if done:
                break
        obs = build_observation(self.match, self.match.tanks[0])
        return obs, total, done, info


class VecEnv:
    """若干独立环境顺序推进，凑成一个 batch。"""

    def __init__(self, n_envs: int = 8, seed: int = 0,
                 opponents: tuple[str, ...] = ("base:normal",)) -> None:
        self.envs = [TankEnv(seed=seed + i, opponents=opponents) for i in range(n_envs)]
        self.n = n_envs

    def reset(self, opponent: str | None = None) -> np.ndarray:
        return np.stack([env.reset(opponent) for env in self.envs])

    def step(self, actions: np.ndarray):
        obs, rewards, dones, infos = [], [], [], []
        for env, a in zip(self.envs, actions):
            o, r, d, info = env.step(a)
            if d:
                o = env.reset()
            obs.append(o)
            rewards.append(r)
            dones.append(d)
            infos.append(info)
        return np.stack(obs), np.asarray(rewards, dtype=np.float32), \
            np.asarray(dones, dtype=np.float32), infos
