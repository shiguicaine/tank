"""胜率门槛（Gate）：先过规则 AI，再打自博弈。

门槛定义（用户要求：对全部规则 AI 胜率都要超过 90%）：

- 规则 AI：base:easy / base:normal / base:hard / advanced / expert，
  **每一个都要求胜率 ≥ RULE_MIN_WIN（0.90）**；
- 自博弈：对上一代模型（上一阶段的快照）胜率 ≥ SELFPLAY_PREV_MIN_WIN（0.80），
  对随机 3 个更早的历史快照平均胜率 ≥ SELFPLAY_OLD_MIN_WIN（0.75），
  且两个比较的平局率都不超过 SELFPLAY_MAX_DRAW（0.10）。

自博弈阈值这样定的原因：新模型对上一代是「同门切磋」，双方共享同样的观测和动作，
80% 已经说明这一阶段有明确进步；对更早随机快照要求 75% 是为了防止模型忘记旧打法。
门槛没过就继续训练，不要急着进下一阶段。
"""

from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass

from .config import RLConfig
from .env import DuelEnv

RULE_OPPONENTS = ("base:easy", "base:normal", "base:hard", "advanced", "expert")
RULE_MIN_WIN = 0.90
SELFPLAY_PREV_MIN_WIN = 0.80
SELFPLAY_OLD_MIN_WIN = 0.75
SELFPLAY_MAX_DRAW = 0.10
SELFPLAY_OLD_SAMPLES = 3


@dataclass
class EpisodeStats:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    shots: int = 0
    rounds_finished: int = 0

    @property
    def episodes(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.episodes)

    @property
    def draw_rate(self) -> float:
        return self.draws / max(1, self.episodes)


def _action(policy, obs) -> int:
    return int(policy.act(obs, deterministic=True)[0])


def evaluate_win_rate(
    policy,
    opponent,
    episodes: int,
    seed: int = 0,
    cfg: RLConfig | None = None,
) -> EpisodeStats:
    """让 policy 打固定对手 opponent 若干局，统计胜/平/负与开火数。"""
    cfg = cfg or RLConfig()
    stats = EpisodeStats()
    for ep in range(episodes):
        env = DuelEnv(cfg, opponent=opponent, seed=seed + ep)
        obs, _ = env.reset()
        info: dict = {}
        while True:
            obs, _, done, _, info = env.step(_action(policy, obs))
            if done:
                break
        outcome = info.get("outcome")
        if outcome == "win":
            stats.wins += 1
        elif outcome == "draw":
            stats.draws += 1
        else:
            stats.losses += 1
        stats.shots += int(info.get("shots", 0))
        stats.rounds_finished += 1
    return stats


def compare_models(
    policy,
    rival_path: str,
    episodes: int,
    seed: int = 0,
    cfg: RLConfig | None = None,
) -> EpisodeStats:
    """policy 对一份旧权重（上一代/历史快照）打对局。"""
    from .neural_agent import FrozenPolicyAgent

    rival = FrozenPolicyAgent(rival_path, device="cpu")
    return evaluate_win_rate(
        policy, opponent=(lambda _seed: rival), episodes=episodes, seed=seed, cfg=cfg
    )


def rule_report(policy, episodes: int = 200, seed: int = 0, cfg=None) -> dict:
    cfg = cfg or RLConfig()
    report = {}
    for key in RULE_OPPONENTS:
        stats = evaluate_win_rate(policy, key, episodes, seed, cfg)
        report[key] = stats
        print(
            f"  {key:<12} 胜率 {stats.win_rate:5.1%}  平 {stats.draw_rate:5.1%}  "
            f"负 {stats.losses / max(1, stats.episodes):5.1%}  平均开火 {stats.shots / max(1, stats.episodes):.1f}"
        )
    return report


def selfplay_report(
    policy,
    pool_dir: str,
    prev_model: str | None,
    episodes: int = 100,
    seed: int = 0,
    cfg=None,
) -> dict:
    cfg = cfg or RLConfig()
    report: dict = {"prev": None, "old": []}
    if prev_model:
        stats = compare_models(policy, prev_model, episodes, seed, cfg)
        report["prev"] = stats
        print(
            f"  上一代模型   胜率 {stats.win_rate:5.1%}  平 {stats.draw_rate:5.1%}  "
            f"负 {stats.losses / max(1, stats.episodes):5.1%}"
        )
    snapshots = []
    if pool_dir and os.path.isdir(pool_dir):
        snapshots = sorted(glob.glob(os.path.join(pool_dir, "pool_*.pt")))
    rng = random.Random(seed)
    picks = rng.sample(snapshots, min(SELFPLAY_OLD_SAMPLES, len(snapshots))) if snapshots else []
    for path in picks:
        stats = compare_models(policy, path, episodes, seed, cfg)
        report["old"].append((path, stats))
        print(
            f"  历史快照 {os.path.basename(path):<22} 胜率 {stats.win_rate:5.1%}"
            f"  平 {stats.draw_rate:5.1%}"
        )
    return report


def check_rule_gate(report: dict, min_win: float = RULE_MIN_WIN) -> tuple[bool, list[str]]:
    problems = [
        f"{key} 胜率 {stats.win_rate:.1%} < {min_win:.0%}"
        for key, stats in report.items()
        if stats.win_rate < min_win
    ]
    return (not problems), problems


def check_selfplay_gate(
    report: dict,
    min_prev: float = SELFPLAY_PREV_MIN_WIN,
    min_old: float = SELFPLAY_OLD_MIN_WIN,
    max_draw: float = SELFPLAY_MAX_DRAW,
) -> tuple[bool, list[str]]:
    problems: list[str] = []
    prev = report.get("prev")
    if prev is not None:
        if prev.win_rate < min_prev:
            problems.append(f"对上一代胜率 {prev.win_rate:.1%} < {min_prev:.0%}")
        if prev.draw_rate > max_draw:
            problems.append(f"对上一代平局率 {prev.draw_rate:.1%} > {max_draw:.0%}")
    olds = [stats for _, stats in report.get("old", [])]
    if olds:
        avg = sum(s.win_rate for s in olds) / len(olds)
        draw = sum(s.draw_rate for s in olds) / len(olds)
        if avg < min_old:
            problems.append(f"对历史快照平均胜率 {avg:.1%} < {min_old:.0%}")
        if draw > max_draw:
            problems.append(f"对历史快照平均平局率 {draw:.1%} > {max_draw:.0%}")
    return (not problems), problems
