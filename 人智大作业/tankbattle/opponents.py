"""对手档案：把不同水平的 AI 注册成菜单里可选的对手。

基础人机是 tankbattle/ai.py 里的规则型 Bot；进阶 / 顶级人机是可插拔的外部 AI，
文件存在（ai_advanced.py / ai_expert.py）时自动出现在菜单里。
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass

from .ai import Bot
from .config import get_difficulty


@dataclass(frozen=True)
class Opponent:
    key: str
    name: str
    kind: str                       # base | external
    difficulty: str = "normal"      # base 用
    module: str = ""                # external 用
    class_name: str = ""
    note: str = ""
    description: str = ""


BASE_OPPONENTS = (
    Opponent("base:easy", "基础·简单", "base", "easy",
             note="规则型：反应慢、枪口晃"),
    Opponent("base:normal", "基础·普通", "base", "normal",
             note="规则型：会预判，看到就打"),
    Opponent("base:hard", "基础·困难", "base", "hard",
             note="规则型：几乎瞬发，会算弹道"),
)

EXTRA_OPPONENTS = (
    Opponent("advanced", "进阶 AI", "external",
             module="tankbattle.ai_advanced", class_name="AdvancedBotAgent",
             note="专门优化的算法 AI"),
    Opponent("expert", "顶级 AI", "external",
             module="tankbattle.ai_expert", class_name="ExpertBotAgent",
             note="弹道搜索 + 走位规划"),
    Opponent("learned", "学习型 AI", "external",
             module="tankbattle.learned", class_name="LearnedAgent",
             note="PPO 训练所得（models/ppo_bot.pt）"),
)


def available_opponents() -> list[Opponent]:
    out = list(BASE_OPPONENTS)
    for op in EXTRA_OPPONENTS:
        if importlib.util.find_spec(op.module) is not None:
            out.append(op)
    return out


def get_opponent(key: str) -> Opponent:
    for op in available_opponents():
        if op.key == key:
            return op
    return BASE_OPPONENTS[1]


def bot_profiles_for(cfg) -> list[str]:
    """当前对局里每个电脑槽位实际使用的档案 key（不足用默认补齐）。"""
    out = []
    for i in range(max(0, cfg.bots)):
        key = cfg.bot_profiles[i] if i < len(cfg.bot_profiles) else cfg.profile
        out.append(key if key else cfg.profile)
    return out


def create_controller(opponent: Opponent, tank, rng):
    """按对手档案创建控制器（Bot 用 .think，外部 Agent 用 .act）。"""
    if opponent.kind == "base":
        return Bot(tank, rng, get_difficulty(opponent.difficulty))
    module = importlib.import_module(opponent.module)
    cls = getattr(module, opponent.class_name)
    return cls(rng.randrange(1 << 30))
