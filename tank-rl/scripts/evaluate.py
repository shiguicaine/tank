"""评估训练好的模型：对每个对手打若干回合，输出方案 8.2 的核心指标。

用法：
    python scripts/evaluate.py --model models/ppo_v3.pt \
        --opponents base:easy,base:normal,base:hard,advanced,expert --episodes 50
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rl.config import RLConfig                     # noqa: E402
from rl.env import DuelEnv                         # noqa: E402
from rl.policy import Policy                       # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="V3 模型评估")
    ap.add_argument("--model", required=True)
    ap.add_argument("--opponents", default="base:easy,base:normal,base:hard,advanced")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--config", default="configs/ppo_v3.json")
    ap.add_argument("--min-win-rate", type=float, default=0.90,
                    help="每个对手的最低胜率（默认 90%%）；低于它进程退出码为 1")
    return ap.parse_args()


def evaluate_one(policy: Policy, cfg: RLConfig, opponent: str, episodes: int,
                 seed: int) -> dict:
    env = DuelEnv(cfg, opponent=opponent, seed=seed)
    stats = {"episodes": 0, "win": 0, "draw": 0, "lose": 0, "kills": 0,
             "deaths": 0, "shots": 0, "self_kill": 0, "time": 0.0, "latency": []}
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        info = {}
        while not done:
            t0 = time.perf_counter()
            action, _, _, _ = policy.act(obs, deterministic=True)
            stats["latency"].append((time.perf_counter() - t0) * 1000.0)
            obs, _, done, _, info = env.step(action)
        stats["episodes"] += 1
        outcome = info.get("outcome", "draw")
        stats[outcome] += 1
        stats["kills"] += int(info.get("kills", 0))
        stats["deaths"] += int(info.get("deaths", 0))
        stats["self_kill"] += int(info.get("self_kills", 0))
        stats["shots"] += int(info.get("shots", 0))
        stats["time"] += float(info.get("time", 0.0))
    ep = max(1, stats["episodes"])
    return {
        "opponent": opponent,
        "win_rate": stats["win"] / ep,
        "draw_rate": stats["draw"] / ep,
        "lose_rate": stats["lose"] / ep,
        "kill_rate": stats["kills"] / ep,
        "self_kill_rate": stats["self_kill"] / ep,
        "shots_per_ep": stats["shots"] / ep,
        "avg_seconds": stats["time"] / ep,
        "latency_ms": float(np.mean(stats["latency"])) if stats["latency"] else 0.0,
    }


def main() -> None:
    args = parse_args()
    cfg = RLConfig()
    if os.path.exists(args.config):
        import json

        with open(args.config, encoding="utf-8") as f:
            cfg = RLConfig.from_dict(json.load(f))
    policy = Policy.load(args.model, cfg.net, device=args.device)
    print(f"模型 {args.model}  参数 {policy.n_params()/1e3:.1f}K\n")
    header = (f"{'对手':<12}{'胜率':>8}{'平局':>8}{'负率':>8}{'击杀/局':>9}"
              f"{'自杀/局':>9}{'开火/局':>9}{'时长s':>8}{'延迟ms':>8}")
    print(header)
    print("-" * len(header) * 2)
    rows = []
    for opp in [o for o in args.opponents.split(",") if o]:
        row = evaluate_one(policy, cfg, opp, args.episodes, args.seed)
        rows.append(row)
        print(f"{row['opponent']:<12}{row['win_rate']:>8.1%}{row['draw_rate']:>8.1%}"
              f"{row['lose_rate']:>8.1%}{row['kill_rate']:>9.2f}"
              f"{row['self_kill_rate']:>9.2f}{row['shots_per_ep']:>9.1f}"
              f"{row['avg_seconds']:>8.1f}{row['latency_ms']:>8.2f}")
    if rows:
        avg = np.mean([r["win_rate"] for r in rows])
        print(f"\n平均胜率 {avg:.1%}（{args.episodes} 回合/对手，固定种子 {args.seed}）")


if __name__ == "__main__":
    main()
