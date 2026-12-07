"""自定义 AI 接入点。

想接算法 / 神经网络：实现 Agent.act(match, tank, dt) 返回 InputState，
然后构造 Match(..., agents={槽位: agent}) 即可。槽位 0~3 对应 P1~P4。

示例见 README 的「接入自己的 AI」一节，或 tools/agents_demo.py。
"""

from __future__ import annotations

import random

from .ai import Bot
from .config import get_difficulty
from .entities import InputState


class Agent:
    """所有自定义控制器的基类。"""

    def act(self, match, tank, dt: float) -> InputState:
        raise NotImplementedError


class BotAgent(Agent):
    """把内置电脑包装成 Agent，方便和别的算法混在一局里。"""

    def __init__(self, difficulty: str = "normal", seed: int | None = None) -> None:
        self.difficulty = get_difficulty(difficulty)
        self.rng = random.Random(seed)
        self.bot = None

    def act(self, match, tank, dt: float) -> InputState:
        if self.bot is None:
            self.bot = Bot(tank, self.rng, self.difficulty)
        return self.bot.think(match, dt)


class RandomAgent(Agent):
    """只会乱开乱打的陪练，用来验证接入链路。"""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.hold = 0.0
        self.inp = InputState()

    def act(self, match, tank, dt: float) -> InputState:
        if not tank.alive:
            return InputState()
        self.hold -= dt
        if self.hold <= 0.0:
            self.hold = self.rng.uniform(0.12, 0.5)
            self.inp = InputState(
                up=self.rng.random() < 0.62,
                down=self.rng.random() < 0.15,
                left=self.rng.random() < 0.3,
                right=self.rng.random() < 0.3,
                fire=self.rng.random() < 0.55,
            )
        return self.inp
