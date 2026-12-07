"""学习型 AI：把训练好的 PPO 策略网络接入游戏。

默认读取 models/ppo_bot.pt（由 train/train.py 训练得到）。
没有 torch 或者模型文件不存在时，自动退化为「基础·普通」规则 AI，
不会让菜单里的选项直接报错。
"""

from __future__ import annotations

import os

from .agents import Agent, BotAgent
from .entities import InputState
from .observation import build_observation

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(_ROOT, "models", "ppo_bot.pt")


class LearnedAgent(Agent):
    def __init__(self, seed: int = 0, model_path: str = "") -> None:
        self.model = None
        self.fallback: Agent | None = None
        path = model_path or os.environ.get("TANK_MODEL") or DEFAULT_MODEL
        try:
            import torch  # noqa: F401
            from train.model import load_model

            if os.path.exists(path):
                self.model = load_model(path)
            else:
                self.fallback = BotAgent("normal", seed)
        except Exception:
            self.fallback = BotAgent("normal", seed)

    def act(self, match, tank, dt: float) -> InputState:
        if self.model is None:
            assert self.fallback is not None
            return self.fallback.act(match, tank, dt)
        obs = build_observation(match, tank)
        action, _, _ = self.model.act(obs[None], deterministic=True)
        up, down, left, right, fire = (bool(v) for v in action[0])
        return InputState(up=up, down=down, left=left, right=right, fire=fire)
