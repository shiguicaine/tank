"""课程学习：按累计环境步数阶段化地换对手（方案第六节）。

阶段 1 简单目标 / 阶段 2 基础对手 / 阶段 3 困难与进阶 / 阶段 4 自博弈 / 阶段 5 泛化。
每个阶段是一组「对手档案 -> 抽样权重」，阶段切换只看训练步数，不做自动晋级。
"""

from __future__ import annotations

import random

from .config import CurriculumConfig

# 每阶段的对手池：pool_recent / pool_older 由 selfplay.OpponentPool 提供
STAGES = [
    ("基础能力", {"random": 0.55, "base:easy": 0.45}),
    ("基础对抗", {"base:easy": 0.35, "base:normal": 0.65}),
    ("高级对抗", {"base:normal": 0.3, "base:hard": 0.4, "advanced": 0.3}),
    ("历史模型自博弈", {"pool_recent": 0.40, "pool_older": 0.25,
                        "advanced": 0.15, "base:hard": 0.10, "random": 0.10}),
    ("泛化与专项", {"pool_recent": 0.45, "pool_older": 0.25,
                    "expert": 0.15, "advanced": 0.10, "random": 0.05}),
]


class Curriculum:
    def __init__(self, cfg: CurriculumConfig | None = None, pool=None) -> None:
        self.cfg = cfg or CurriculumConfig()
        self.pool = pool
        self.stage_steps = tuple(self.cfg.stage_steps)
        self._rng = random.Random(1234)

    def stage_index(self, steps: int) -> int:
        idx = 0
        for i, start in enumerate(self.stage_steps):
            if steps >= start:
                idx = i
        return min(idx, len(STAGES) - 1)

    def stage_name(self, steps: int) -> str:
        return STAGES[self.stage_index(steps)][0]

    def sample(self, steps: int, rng: random.Random | None = None) -> object:
        """按当前阶段的权重抽一个对手描述（Agent 工厂或档案字符串）。"""
        rng = rng or self._rng
        idx = self.stage_index(steps)
        weights = STAGES[idx][1]
        keys = list(weights)
        probs = [weights[k] for k in keys]
        key = rng.choices(keys, weights=probs, k=1)[0]
        if key.startswith("pool_"):
            if self.pool is not None and len(self.pool):
                return self.pool.sample(recent=(key == "pool_recent"), rng=rng)
            return "advanced"
        return key

    def describe(self, steps: int) -> dict:
        idx = self.stage_index(steps)
        nxt = self.stage_steps[idx + 1] if idx + 1 < len(self.stage_steps) else None
        return {"stage": idx + 1, "name": STAGES[idx][0],
                "next_at": nxt, "weights": dict(STAGES[idx][1])}
