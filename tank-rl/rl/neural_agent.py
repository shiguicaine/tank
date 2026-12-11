"""把训练好的策略接回游戏：NeuralAgent（部署）与 FrozenPolicyAgent（自博弈陪练）。"""

from __future__ import annotations

import os

import numpy as np

from tankbattle.agents import Agent
from tankbattle.entities import InputState

from . import action as act_mod
from .observation import ObsBuilder
from .policy import Policy

DEFAULT_MODEL = os.path.join("models", "ppo_v3.pt")


class _PolicyAgentBase(Agent):
    """每 frame_skip 帧做一次网络决策，其余帧保持动作。"""

    def __init__(self, model_path: str, device: str = "cpu",
                 deterministic: bool = True, frame_skip: int = 3) -> None:
        self.model_path = model_path
        self.device = device
        self.deterministic = deterministic
        self.frame_skip = max(1, int(frame_skip))
        self.policy: Policy | None = None
        self.builder: ObsBuilder | None = None
        self.inp = InputState()
        self.counter = 0

    def _ensure(self) -> None:
        if self.policy is None:
            self.policy = Policy.load(self.model_path, device=self.device)
        if self.builder is None:
            self.builder = ObsBuilder()

    def act(self, match, tank, dt: float) -> InputState:
        if not tank.alive:
            return InputState()
        self._ensure()
        self.counter += 1
        if self.counter % self.frame_skip == 0 or self.counter == 1:
            obs = self.builder.build(match, tank)
            action, _, _, _ = self.policy.act(obs, deterministic=self.deterministic)
            self.inp = act_mod.to_input(action)
        return self.inp


class NeuralAgent(_PolicyAgentBase):
    """游戏里可用的学习型 AI（需要 torch 与训练好的权重）。"""

    def __init__(self, model_path: str = DEFAULT_MODEL, device: str = "cpu",
                 deterministic: bool = True) -> None:
        super().__init__(model_path, device=device, deterministic=deterministic)


class FrozenPolicyAgent(_PolicyAgentBase):
    """自博弈用的历史快照，参数冻结、只做推理。"""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        super().__init__(model_path, device=device, deterministic=False, frame_skip=3)
