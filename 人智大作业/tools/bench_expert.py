"""专家 AI 评测 / 诊断脚本（只写自己的临时输出，不改公共代码）。

用法：
    python tools/bench_expert.py --a base:hard --b expert --matches 10 --target 5
    python tools/bench_expert.py --a expert --b expert --matches 6 --diag

在 bot_bench 的基础上补充：
- 胜率 / 比分 / 平均单回合时间
- 双方开火数、命中数、每发炮弹飞行时间
- 专家 AI 的 act() 平均 / 最大耗时
- 每回合死亡时的距离与死因（当前帧存在的炮弹归属）
"""

from __future__ import annotations

import argparse
import math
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
}


def make_agent(spec: str, seed: int):
    if spec.startswith("base:"):
        return BotAgent(spec.split(":", 1)[1], seed)
    if spec == "random":
        return RandomAgent(seed)
    if spec in _EXTERNAL:
        module_name, class_name = _EXTERNAL[spec]
        import importlib

        module = importlib.import_module(module_name)
        return getattr(module, class_name)(seed)
    raise SystemExit(f"未知对手：{spec}")


class Tally:
    def __init__(self):
        self.shots = 0
        self.hits = 0
        self.bounce_hits = 0
        self.deaths = 0
        self.dodge_frames = 0
        self.frames = 0


def run_match(game, a_spec, b_spec, seed, target, diag, tag):
    agents = {0: make_agent(a_spec, seed), 1: make_agent(b_spec, seed)}
    match = Match(game, MatchConfig(0, 0, target), random.Random(seed),
                  agents=agents, headless=True)
    match.phase = "live"
    seen = set()
    spawn_time = {}
    stats = {"a": Tally(), "b": Tally()}
    round_rows = []
    shot_dir = {}
    prev_alive = [True, True]
    prev_score = [0, 0]
    last_round_time = 0.0
    deaths = []
    t = 0.0
    guard = 0.0
    death_causes = []
    while t < 240.0:
        snap = [(id(b), b.owner.slot, b.bounces, b.pos.x, b.pos.y, b.vel.x, b.vel.y)
                for b in match.bullets if not b.dead]
        alive_before = [x.alive for x in match.tanks[:2]]
        match.update(DT, None)
        t += DT
        guard += DT
        # 记录新炮弹
        for bullet in match.bullets:
            if bullet.dead or id(bullet) in seen:
                continue
            seen.add(id(bullet))
            owner_slot = bullet.owner.slot
            side = "a" if owner_slot == 0 else "b"
            stats[side].shots += 1
            shot_dir[id(bullet)] = (side, bullet.bounces)
            spawn_time[id(bullet)] = match.time
        for idx, tank in enumerate(match.tanks[:2]):
            side = "a" if idx == 0 else "b"
            stats[side].frames += 1
            ag = agents[idx]
            if getattr(ag, "_dodge_action", None):
                stats[side].dodge_frames += 1
            if alive_before[idx] and not tank.alive:
                stats[side].deaths += 1
                other = match.tanks[1 - idx]
                d = (tank.pos - other.pos).length()
                # 归因：上一帧哪发炮弹最近
                best = None
                for (bid, slot, bounces, bx, by, bvx, bvy) in snap:
                    nx = bx + bvx * DT
                    ny = by + bvy * DT
                    dd = math.hypot(nx - tank.pos.x, ny - tank.pos.y)
                    if dd < 26.0 and (best is None or dd < best[0]):
                        best = (dd, slot, bounces, bid)
                cause = ("unknown" if best is None else
                         ("bounce" if best[2] > 0 else "direct"))
                age = (None if best is None else
                       round(match.time - spawn_time.get(best[3], match.time), 2))
                death_causes.append((round(match.round_time, 1), round(d), cause,
                                     idx, None if best is None else best[1], age,
                                     round(tank.speed, 0)))
                deaths.append((round(match.round_time, 1), round(d)))
        prev_alive = [x.alive for x in match.tanks[:2]]
        if match.phase == "round_over" or match.phase == "finished":
            # 回合结束统计
            if match.round_no > len(round_rows):
                round_rows.append((round(match.round_time, 1), match.round_reason,
                                   None if match.winner is None else match.winner.slot))
            if match.phase == "finished":
                break
    if not round_rows:
        round_rows.append((round(match.round_time, 1), match.round_reason,
                           None if match.winner is None else match.winner.slot))
    left, right = match.tanks[0].score, match.tanks[1].score
    # 由甲乙方视角还原比分（agents[0]=a）
    over = False
    times = [r[0] for r in round_rows]
    if diag:
        detail = " ".join(f"R{i + 1}:{r[0]}s/{r[2]}" for i, r in enumerate(round_rows))
        print(f"  [{tag}] a={a_spec} b={b_spec} 比分 {left}:{right}  "
              f"回合 {detail}")
        print(f"        a 开火 {stats['a'].shots} 死亡 {stats['a'].deaths} | "
              f"b 开火 {stats['b'].shots} 死亡 {stats['b'].deaths}")
        if deaths:
            print(f"        b 死亡时的距离：{deaths}")
        print(f"        死因(时间,距离,类型,死者,凶手,弹龄,死者速度)：{death_causes}")
        print(f"        自击：{sum(1 for c in death_causes if c[4] is not None and c[4] == c[3])}"
              f" / 总死亡 {len(death_causes)}")
        for ag in agents.values():
            st = getattr(ag, "stats", None)
            if st:
                print(f"        stats: {st}")
    return left, right, round_rows, stats, agents, death_causes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="base:hard")
    parser.add_argument("--b", default="expert")
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--diag", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=240.0)
    args = parser.parse_args()

    game = Game(seed=args.seed, mute=True)
    totals = {"a": 0, "b": 0}
    wins = {"a": 0, "b": 0}
    draws = timeouts = 0
    all_round_times = []
    durations = []
    times = {"a": 0.0, "b": 0.0}
    calls = {"a": 0, "b": 0}
    max_time = {"a": 0.0, "b": 0.0}
    shots = {"a": 0, "b": 0}
    deaths = {"a": 0, "b": 0}
    dodge = {"a": 0, "b": 0}
    frames = {"a": 0, "b": 0}

    for i in range(args.matches):
        swap = i % 2 == 1
        a_spec = args.b if swap else args.a
        b_spec = args.a if swap else args.b
        left, right, rows, stats, agents, causes = run_match(
            game, a_spec, b_spec, args.seed + i, args.target, args.diag,
            f"{i + 1}")
        # agents[0] 是 A 方（含交换后还原）
        score_a, score_b = (right, left) if swap else (left, right)
        totals["a"] += score_a
        totals["b"] += score_b
        if score_a > score_b:
            wins["a"] += 1
        elif score_b > score_a:
            wins["b"] += 1
        else:
            draws += 1
        durations.append(sum(r[0] for r in rows))
        all_round_times.extend(r[0] for r in rows)
        # 槽位 0 = a_spec，槽位 1 = b_spec；交换时 a_spec 是 args.b
        spec_a_stats = stats["b"] if swap else stats["a"]
        spec_b_stats = stats["a"] if swap else stats["b"]
        for k, s in (("a", spec_a_stats), ("b", spec_b_stats)):
            shots[k] += s.shots
            deaths[k] += s.deaths
            dodge[k] += s.dodge_frames
            frames[k] += s.frames
        slot0_agent, slot1_agent = agents[0], agents[1]
        spec_a_agent = slot1_agent if swap else slot0_agent
        spec_b_agent = slot0_agent if swap else slot1_agent
        for k, ag in (("a", spec_a_agent), ("b", spec_b_agent)):
            st = getattr(ag, "stats", None)
            if st:
                times[k] += st["time"]
                calls[k] += st["calls"]
                max_time[k] = max(max_time[k], st["max"])
        if not args.diag:
            print(f"  第 {i + 1:2d} 场：{args.a} {score_a} - {score_b} {args.b}"
                  f"  ({sum(r[0] for r in rows):.0f}s)")
    n = max(1, args.matches)
    print()
    print(f"A = {args.a}    B = {args.b}")
    print(f"比分：A {totals['a']} : {totals['b']} B")
    print(f"赢下对局：A {wins['a']} 场 / B {wins['b']} 场 / 平 {draws} 场")
    print(f"B 胜率 {wins['b'] / n:.0%}，平均总时长 {sum(durations) / n:.0f}s"
          f"，平均单回合 {sum(all_round_times) / max(1, len(all_round_times)):.1f}s")
    print(f"开火数 A {shots['a']} / B {shots['b']}，死亡数 A {deaths['a']} / B {deaths['b']}")
    print(f"规避帧占比 A {dodge['a'] / max(1, frames['a']):.0%} / "
          f"B {dodge['b'] / max(1, frames['b']):.0%}")
    for k in ("a", "b"):
        if calls[k]:
            print(f"act() 用时 {k}：平均 {times[k] / calls[k] * 1000:.3f}ms，"
                  f"最大 {max_time[k] * 1000:.2f}ms，调用 {calls[k]}")
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
