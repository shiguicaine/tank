"""无窗口对局上下文：只保留 Match 真正需要的字段，跳过窗口、字体、音频、背景。

Match 在 headless 模式下不会建 world、也不会画 HUD，只用到：
    game.audio.play(...) / game.audio.muted
    game.cfg.shake
    game.fonts（仅 draw 分支，headless 不走）
"""

from __future__ import annotations

import random

from tankbattle.config import MatchConfig
from .training_match import TrainingMatch


class NullAudio:
    """音频占位：训练时不放声音。"""

    muted = True

    def play(self, name: str) -> None:      # noqa: ARG002 - 保持和 Audio 同签名
        pass


class _Cfg:
    """Match 只读 cfg.shake，单独给个轻量对象即可。"""

    shake = False


class HeadlessContext:
    """代替 Game 传给 Match 的最小上下文。"""

    def __init__(self, shake: bool = False) -> None:
        self.audio = NullAudio()
        self.cfg = _Cfg()
        self.cfg.shake = shake


def make_match(
    cfg: MatchConfig | None = None,
    agents: dict | None = None,
    seed: int = 0,
    skip_countdown: bool = True,
) -> Match:
    """建一局无窗口的 1v1（双方都是 Agent，不创建规则 Bot）。"""
    match_cfg = cfg or MatchConfig(humans=0, bots=0, target=1, profile="base:normal")
    match = TrainingMatch(
        HeadlessContext(),
        match_cfg,
        random.Random(seed),
        agents=dict(agents or {}),
        headless=True,
    )
    if skip_countdown:
        match.phase = "live"
        match.phase_t = 0.0
    return match
