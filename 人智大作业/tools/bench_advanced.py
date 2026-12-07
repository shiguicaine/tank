"""进阶 AI 的诊断 / 基准脚本（只读共享代码，不改任何公共文件）。

用法：
    python tools/bench_advanced.py diag  --matches 3
    python tools/bench_advanced.py perf  --matches 2
    python tools/bench_advanced.py duel  --matches 10
"""

from __future__ import annotations

import os
import random
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402

from tankbattle.config import BULLET_LIFE, MatchConfig  # noqa: E402
from tankbattle.game import Game, Match  # noqa: E402
from tankbattle.opponents import get_opponent  # noqa: E402

DT = 1.0 / 60.0


def run_ffa(matches: int, seed: int = 4000, profiles=None, diag: bool = False):
    profiles = profiles or ["advanced"] * 4
    game = Game(seed=seed, mute=True)
    stats = {p: {"wins": 0, "points": 0, "self": 0, "deaths": 0, "shots": 0, "hits": 0}
             for p in dict.fromkeys(profiles)}
    events = []
    for i in range(matches):
        rotated = profiles[i % 4:] + profiles[:i % 4]
        cfg = MatchConfig(0, 4, 5)
        cfg.bot_profiles = list(rotated)
        match = Match(game, cfg, random.Random(seed + i), headless=True)
        match.phase = "live"
        orig_fire, orig_kill, orig_end = match.try_fire, match.kill_tank, match.end_round

        def fire(tank, _m=match, _o=orig_fire, _r=rotated):
            before = len(_m.bullets)
            _o(tank)
            if len(_m.bullets) > before:
                stats[_r[tank.slot]]["shots"] += 1
                if diag:
                    mine = sum(1 for b in _m.bullets if b.owner is tank and not b.dead)
                    events.append(("fire", i, round(_m.round_time, 2), tank.slot,
                                   round(_m.time, 2), mine))

        def kill(tank, bullet, _m=match, _o=orig_kill, _r=rotated):
            if tank.alive:
                prof = _r[tank.slot]
                if bullet.owner is tank:
                    stats[prof]["self"] += 1
                    if diag:
                        events.append(("self", i, round(_m.round_time, 2), tank.slot,
                                       _m.phase, round(BULLET_LIFE - bullet.life, 2),
                                       bullet.bounces, round(tank.speed, 0),
                                       round((_m.phase_t if _m.phase == "settle" else 0), 2),
                                       sum(1 for b in _m.bullets if b.owner is tank and not b.dead),
                                       len(_m.bullets)))
                else:
                    stats[prof]["deaths"] += 1
                    stats[_r[bullet.owner.slot]]["hits"] += 1
            _o(tank, bullet)

        def end(alive, reason="wipe", _m=match, _o=orig_end):
            if _m.phase != "round_over" and diag:
                events.append(("end", i, round(_m.round_time, 1), reason,
                               [t.slot for t in alive]))
            _o(alive, reason)

        match.try_fire, match.kill_tank, match.end_round = fire, kill, end
        elapsed = 0.0
        while elapsed < 300.0:
            match.update(DT, None)
            elapsed += DT
            if match.phase == "finished":
                break
        for tank in match.tanks:
            stats[rotated[tank.slot]]["points"] += tank.score
        if match.winner is not None:
            stats[rotated[match.winner.slot]]["wins"] += 1
        print(f"  第 {i + 1:2d} 场：{match.winner.name if match.winner else '平局'} 获胜（{elapsed:.0f}s）")
    print()
    print(f"{'档案':<12}{'冠军':>5}{'积分':>6}{'自杀':>6}{'阵亡':>6}{'开火':>7}{'命中':>6}")
    for key in dict.fromkeys(profiles):
        s = stats[key]
        print(f"{get_opponent(key).name:<12}{s['wins']:>5}{s['points']:>6}{s['self']:>6}"
              f"{s['deaths']:>6}{s['shots']:>7}{s['hits']:>6}")
        n = max(1, matches)
        print(f"    每场每车：自杀 {s['self'] / (4 * n):.2f}  阵亡 {s['deaths'] / (4 * n):.2f}"
              f"  开火 {s['shots'] / (4 * n):.1f}  命中率 {s['hits'] / max(1, s['shots']):.0%}")
    if diag:
        print("\n事件样本：")
        for e in events[:40]:
            print(" ", e)
        selfs = [e for e in events if e[0] == "self"]
        settle_self = [e for e in selfs if e[4] == "settle"]
        print(f"\n自杀总数 {len(selfs)}，其中 settle 阶段 {len(settle_self)}")
        if selfs:
            print("自杀时弹龄(s)：", sorted(e[5] for e in selfs))
            print("自杀时反弹数：", sorted(e[6] for e in selfs))
            print("自杀时自己速度：", sorted(e[7] for e in selfs))
            print("自杀时自己的在飞弹：", sorted(e[8] for e in selfs))
    pygame.quit()
    return stats


def run_duel(matches: int, seed: int = 1000):
    from tankbattle.agents import BotAgent
    from tankbattle.ai_advanced import AdvancedBotAgent

    game = Game(seed=seed, mute=True)
    pts = [0, 0]
    wins = 0
    for i in range(matches):
        swap = i % 2 == 1
        adv = AdvancedBotAgent(seed + i)
        agents = {1: adv, 0: BotAgent("hard", seed + i)} if not swap else {0: adv, 1: BotAgent("hard", seed + i)}
        m = Match(game, MatchConfig(0, 0, 5), random.Random(seed + i), agents=agents, headless=True)
        m.phase = "live"
        t = 0.0
        while t < 240:
            m.update(DT, None)
            t += DT
            if m.phase == "finished":
                break
        a_slot = 0 if swap else 1
        b_slot = 1 - a_slot
        sa, sb = m.tanks[a_slot].score, m.tanks[b_slot].score
        pts[0] += sa
        pts[1] += sb
        if sa > sb:
            wins += 1
        print(f"  duel {i + 1:2d}: adv {sa} - {sb} base")
    print(f"duel 总比分 adv {pts[0]} : {pts[1]} base，胜 {wins}/{matches}")
    pygame.quit()


def run_perf(matches: int, seed: int = 4000):
    from tankbattle.ai_advanced import AdvancedBotAgent

    game = Game(seed=seed, mute=True)
    samples = []
    agents = {}
    for i in range(4):
        a = AdvancedBotAgent(100 + i)
        orig = a.act

        def timed(match, tank, dt, _o=orig):
            t0 = time.perf_counter()
            out = _o(match, tank, dt)
            samples.append(time.perf_counter() - t0)
            return out

        a.act = timed
        agents[i] = a
    cfg = MatchConfig(0, 4, 5)
    m = Match(game, cfg, random.Random(seed), agents=agents, headless=True)
    m.phase = "live"
    t0 = time.perf_counter()
    for f in range(60 * 90):
        m.update(DT, None)
        if m.phase == "finished":
            break
    wall = time.perf_counter() - t0
    s = sorted(samples)
    n = len(s)

    def pct(p):
        return s[min(n - 1, int(p * n))] * 1000

    print(f"acts {n}, avg {sum(s) / n * 1000:.3f}ms p95 {pct(.95):.3f} p99 {pct(.99):.3f} max {s[-1] * 1000:.3f}")
    print(f"sim {wall:.1f}s for {f * DT:.0f}s -> x{f * DT / max(wall, 1e-9):.1f} realtime")
    pygame.quit()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "diag"
    matches = int(sys.argv[sys.argv.index("--matches") + 1]) if "--matches" in sys.argv else 3
    if mode == "diag":
        run_ffa(matches, diag=True)
    elif mode == "perf":
        run_perf(matches)
    elif mode == "duel":
        run_duel(matches)
    elif mode == "mix":
        run_ffa(matches, profiles=["advanced", "expert", "base:hard", "base:easy"])
    else:
        run_ffa(matches)
