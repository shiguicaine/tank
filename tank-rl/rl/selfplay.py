"""自博弈对手池：定期冻结当前策略，抽样时优先最近的快照（方案 6.1）。

池里的文件只存 state_dict（Policy.save 的格式），抽样时懒加载成 FrozenPolicyAgent。
"""

from __future__ import annotations

import glob
import os
import random

from .config import SelfPlayConfig


class OpponentPool:
    def __init__(self, cfg: SelfPlayConfig | None = None,
                 pool_dir: str = os.path.join("checkpoints", "pool"),
                 device: str = "cpu") -> None:
        self.cfg = cfg or SelfPlayConfig()
        self.pool_dir = pool_dir
        self.device = device
        self.updates = 0
        os.makedirs(pool_dir, exist_ok=True)

    # ------------------------------------------------------------ 存档
    def snapshot(self, policy, step: int, force: bool = False) -> str | None:
        """按 snapshot_every 节流存快照；返回新文件路径或 None。"""
        self.updates += 1
        if not force and self.updates % max(1, self.cfg.snapshot_every) != 0:
            return None
        path = os.path.join(self.pool_dir, f"pool_{step:09d}.pt")
        policy.save(path, extra={"step": step, "kind": "selfplay"})
        self._trim()
        return path

    def _trim(self) -> None:
        files = self.files()
        extra = len(files) - max(1, self.cfg.pool_size)
        for path in files[:max(0, extra)]:
            try:
                os.remove(path)
            except OSError:
                pass

    def files(self) -> list[str]:
        return sorted(glob.glob(os.path.join(self.pool_dir, "pool_*.pt")))

    def __len__(self) -> int:
        return len(self.files())

    # ------------------------------------------------------------ 抽样
    def sample(self, recent: bool = True, rng: random.Random | None = None):
        """返回一个「seed -> Agent」的工厂；环境会把它当可调用对手。"""
        files = self.files()
        if not files:
            return "advanced"
        rng = rng or random.Random()
        half = max(1, len(files) // 2)
        candidates = files[-half:] if recent else files[:half]
        path = rng.choice(candidates)

        def factory(seed: int):        # noqa: ARG001 - 快照不需要 seed
            from .neural_agent import FrozenPolicyAgent

            return FrozenPolicyAgent(path, device=self.device)

        return factory

    def latest(self) -> str | None:
        files = self.files()
        return files[-1] if files else None
