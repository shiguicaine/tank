"""4 人混战基准：各槽位胜场、积分、自杀次数、开火数。

用法：
    python tools/ffa_bench.py --profiles expert,advanced,base:hard,base:easy \
        --matches 10 --target 5

每场会轮换槽位，避免固定出生角带来的偏差。
"""

from __future__ import annotations

import argparse
import os
import random
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402

from tankbattle.config import MatchConfig  # noqa: E402
from tankbattle.game import Game, Match  # noqa: E402
from tankbattle.opponents import get_opponent  # noqa: E402

DT = 1.0 / 60.0


def main() -> int:
    parser = argparse.ArgumentParser(description="坦克动荡 4 人混战基准")
    parser.add_argument("--profiles", default="expert,advanced,base:hard,base:easy",
                        help="四个槽位的对手，逗号分隔")
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--seed", type=int, default=4000)
    parser.add_argument("--max-seconds", type=float, default=300.0)
    args = parser.parse_args()

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    if len(profiles) != 4:
        print("需要正好 4 个槽位档案")
        return 2

    game = Game(seed=args.seed, mute=True)
    wins = {p: 0 for p in profiles}
    self_kills = {p: 0 for p in profiles}
    deaths = {p: 0 for p in profiles}
    shots = {p: 0 for p in profiles}
    points = {p: 0 for p in profiles}
    durations = []

    for i in range(args.matches):
        rotated = profiles[i % 4:] + profiles[:i % 4]
        cfg = MatchConfig(0, 4, args.target)
        cfg.bot_profiles = list(rotated)
        match = Match(game, cfg, random.Random(args.seed + i), headless=True)
        match.phase = "live"

        orig_fire = match.try_fire

        def fire(tank, _m=match, _orig=orig_fire, _rot=rotated):
            before = len(_m.bullets)
            _orig(tank)
            if len(_m.bullets) > before:
                shots[_rot[tank.slot]] += 1

        orig_kill = match.kill_tank

        def kill(tank, bullet, _m=match, _orig=orig_kill, _rot=rotated):
            if bullet.owner is tank:
                self_kills[_rot[tank.slot]] += 1
            else:
                deaths[_rot[tank.slot]] += 1
            _orig(tank, bullet)

        match.try_fire = fire
        match.kill_tank = kill

        elapsed = 0.0
        while elapsed < args.max_seconds:
            match.update(DT, None)
            elapsed += DT
            if match.phase == "finished":
                break
        durations.append(elapsed)
        for tank in match.tanks:
            points[rotated[tank.slot]] += tank.score
        if match.winner is not None:
            wins[rotated[match.winner.slot]] += 1
        print(f"  第 {i + 1:2d} 场：{match.winner.name if match.winner else '平局'} 获胜"
              f"（{elapsed:.0f}s）")

    print()
    print(f"混战基准：{args.matches} 场，先到 {args.target} 分，槽位每场轮换")
    print(f"{'档案':<12}{'冠军':>5}{'积分':>6}{'自杀':>6}{'阵亡':>6}{'开火':>7}")
    for key in dict.fromkeys(profiles):
        print(f"{get_opponent(key).name:<12}{wins[key]:>5}{points[key]:>6}"
              f"{self_kills[key]:>6}{deaths[key]:>6}{shots[key]:>7}")
    total = max(1, args.matches)
    print(f"平均时长 {sum(durations) / total:.0f}s，"
          f"平均每场自杀 {sum(self_kills.values()) / total:.2f} 次，"
          f"平均每场开火 {sum(shots.values()) / total:.0f} 次")
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
