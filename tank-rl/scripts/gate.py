"""胜率门槛检查（交付/进阶段前跑）。

顺序与用户要求一致：
  1. 先过全部规则 AI：base:easy / base:normal / base:hard / advanced / expert，
     每一个胜率都必须 ≥ 90%；
  2. 再打自博弈：对上一代模型胜率 ≥ 80%，对随机历史快照平均 ≥ 75%，
     两者平局率都 ≤ 10%。

退出码：0 = 全部达标；1 = 有门槛没过（方便脚本串联）。

    python scripts/gate.py --model models/ppo_v3_stage3.pt --episodes 200 \
        --prev models/ppo_v3_stage2.pt --pool checkpoints/pool
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.config import RLConfig  # noqa: E402
from rl.gate import (  # noqa: E402
    RULE_MIN_WIN,
    check_rule_gate,
    check_selfplay_gate,
    rule_report,
    selfplay_report,
)
from rl.policy import Policy  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="胜率门槛：规则 AI 全 90%，再自博弈")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prev", type=str, default="", help="上一代模型权重路径")
    parser.add_argument("--pool", type=str, default="checkpoints/pool", help="历史快照目录")
    parser.add_argument("--skip-selfplay", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"找不到模型：{args.model}")
        return 1

    cfg = RLConfig()
    policy = Policy.load(args.model, device=args.device)
    print(f"模型 {args.model} | 规则 AI 每项门槛 {RULE_MIN_WIN:.0%} | 每个对手 {args.episodes} 局")
    print("\n[规则 AI]")
    report = rule_report(policy, episodes=args.episodes, seed=args.seed, cfg=cfg)
    ok, problems = check_rule_gate(report)

    if ok and not args.skip_selfplay:
        print("\n[自博弈]")
        sp = selfplay_report(
            policy,
            pool_dir=args.pool,
            prev_model=args.prev or None,
            episodes=max(50, args.episodes // 2),
            seed=args.seed,
            cfg=cfg,
        )
        ok_sp, problems_sp = check_selfplay_gate(sp)
        ok = ok and ok_sp
        problems += problems_sp

    print()
    if ok:
        print("全部门槛通过。")
        return 0
    print("未达标：")
    for line in problems:
        print(f"  - {line}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
