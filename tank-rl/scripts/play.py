"""在游戏里观看训练好的 AI：P1 = 神经网络，P2 = 规则 AI（或另一个权重）。

用法：
    python scripts/play.py --model models/ppo_v3.pt --opponent base:hard
    python scripts/play.py --model models/ppo_v3.pt --opponent learned:checkpoints/pool/pool_000000500.pt
"""

from __future__ import annotations

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import rl                                             # noqa: E402,F401  路径引导（兼容 tank-game-only）

from tankbattle.agents import BotAgent                       # noqa: E402
from tankbattle.config import MatchConfig                    # noqa: E402
from tankbattle.game import Game, Match                      # noqa: E402
from rl.neural_agent import NeuralAgent, FrozenPolicyAgent   # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="观看训练好的坦克 AI")
    ap.add_argument("--model", default="models/ppo_v3.pt")
    ap.add_argument("--opponent", default="base:normal",
                    help="base:easy/normal/hard 或 learned:<权重路径>")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--target", type=int, default=5, help="先到几分获胜")
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def build_opponent(spec: str):
    if spec.startswith("learned:"):
        return FrozenPolicyAgent(spec.split(":", 1)[1])
    if spec.startswith("base:"):
        return BotAgent(spec.split(":", 1)[1], seed=random.randrange(1 << 30))
    raise SystemExit(f"未知对手 {spec!r}，用 base:easy/normal/hard 或 learned:<路径>")


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.model):
        raise SystemExit(f"找不到权重 {args.model}，先训练（scripts/train_ppo.py）")
    g = Game(seed=args.seed, mute=args.mute)
    cfg = MatchConfig(humans=0, bots=0, target=args.target, profile="base:normal")
    agents = {
        0: NeuralAgent(args.model, device=args.device),
        1: build_opponent(args.opponent),
    }
    g.match = Match(g, cfg, random.Random(g.rng.random()), agents=agents)
    g.state = "match"
    g.spectate = False
    g.paused = False
    print("观战：P1 = 神经网络，P2 =", args.opponent, "；Esc 回菜单，关闭窗口退出")
    g.run()


if __name__ == "__main__":
    main()
