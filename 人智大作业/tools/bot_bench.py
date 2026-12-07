"""1v1 AI 基准测试：轮流交换出生角，比较两个对手的实力。

用法：
    python tools/bot_bench.py --a base:hard --b advanced --matches 10 --target 5

可选对手：
    base:easy / base:normal / base:hard   内置基础人机
    advanced                              tankbattle/ai_advanced.py 里的 AdvancedBotAgent
    expert                                tankbattle/ai_expert.py 里的 ExpertBotAgent
    random                                乱打陪练
"""

from __future__ import annotations

import argparse
import importlib
import os
import random
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402

from tankbattle.agents import BotAgent, RandomAgent  # noqa: E402
from tankbattle.config import MatchConfig  # noqa: E402
from tankbattle.game import Game, Match  # noqa: E402

DT = 1.0 / 60.0

_EXTERNAL = {
    "advanced": ("tankbattle.ai_advanced", "AdvancedBotAgent"),
    "expert": ("tankbattle.ai_expert", "ExpertBotAgent"),
    "learned": ("tankbattle.learned", "LearnedAgent"),
}


def make_agent(spec: str, seed: int):
    if spec.startswith("base:"):
        return BotAgent(spec.split(":", 1)[1], seed)
    if spec == "random":
        return RandomAgent(seed)
    if spec in _EXTERNAL:
        module_name, class_name = _EXTERNAL[spec]
        module = importlib.import_module(module_name)
        return getattr(module, class_name)(seed)
    raise SystemExit(f"未知对手：{spec}")


def main() -> int:
    parser = argparse.ArgumentParser(description="两个 AI 的 1v1 基准测试")
    parser.add_argument("--a", default="base:hard", help="A 方")
    parser.add_argument("--b", default="advanced", help="B 方")
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    game = Game(seed=args.seed, mute=True)
    points = {"a": 0, "b": 0}
    wins = {"a": 0, "b": 0}
    draws = 0
    timeouts = 0
    durations = []

    for i in range(args.matches):
        swap = i % 2 == 1
        agent_a = make_agent(args.a, args.seed + i)
        agent_b = make_agent(args.b, args.seed + i)
        agents = {0: agent_b, 1: agent_a} if swap else {0: agent_a, 1: agent_b}
        match = Match(game, MatchConfig(0, 0, args.target), random.Random(args.seed + i),
                      agents=agents, headless=True)
        match.phase = "live"

        elapsed = 0.0
        while elapsed < args.max_seconds:
            match.update(DT, None)
            elapsed += DT
            if match.phase == "finished":
                break
        durations.append(elapsed)
        if match.phase != "finished":
            timeouts += 1

        left, right = match.tanks[0].score, match.tanks[1].score
        score_a, score_b = (right, left) if swap else (left, right)
        points["a"] += score_a
        points["b"] += score_b
        if score_a > score_b:
            wins["a"] += 1
        elif score_b > score_a:
            wins["b"] += 1
        else:
            draws += 1
        if not args.quiet:
            print(f"  第 {i + 1:2d} 场：{args.a} {score_a} - {score_b} {args.b}"
                  f"  ({elapsed:.0f}s{', 交换出生' if swap else ''})")

    total = max(1, args.matches)
    print()
    print(f"A = {args.a}    B = {args.b}")
    print(f"比分（总局数 {args.matches}）：A {points['a']} : {points['b']} B")
    print(f"赢下对局：A {wins['a']} 场 / B {wins['b']} 场 / 平 {draws} 场")
    print(f"B 胜率 {wins['b'] / total:.0%}，平均时长 {sum(durations) / total:.0f}s"
          + (f"，超时 {timeouts} 场" if timeouts else ""))
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
