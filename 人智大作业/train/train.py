"""训练脚本：PPO 自采样，打规则 AI。

示例（先跑 5 分钟热热身）：
    python train/train.py --minutes 5 --opponents base:easy --eval-opponents base:easy,base:normal

正式训练：
    python train/train.py --minutes 60 --opponents base:easy,base:normal \
        --eval-opponents base:easy,base:normal,base:hard --out models/ppo_bot.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from train.env import VecEnv
from train.eval import evaluate
from train.model import ActorCritic, load_model, save_model
from train.ppo import Rollout, ppo_update


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练坦克 AI（PPO）")
    p.add_argument("--minutes", type=float, default=10.0, help="训练时长上限（分钟）")
    p.add_argument("--steps", type=int, default=5_000_000, help="环境步数上限")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128, help="每个环境每次采样步数")
    p.add_argument("--opponents", type=str, default="base:easy",
                   help="训练对手，逗号分隔：base:easy,base:normal,base:hard")
    p.add_argument("--eval-opponents", type=str, default="base:easy,base:normal,base:hard")
    p.add_argument("--eval-every", type=int, default=15, help="每多少轮迭代评估一次")
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="models/ppo_bot.pt")
    p.add_argument("--resume", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    opponents = tuple(s for s in args.opponents.split(",") if s)
    vec = VecEnv(args.envs, seed=args.seed, opponents=opponents)

    if args.resume:
        model = load_model(args.resume)
        model.train()
        print(f"从 {args.resume} 继续训练")
    else:
        model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    obs = vec.reset()
    returns = deque(maxlen=100)
    wins = deque(maxlen=100)
    lengths = deque(maxlen=100)
    ep_return = np.zeros(args.envs, dtype=np.float32)
    ep_len = np.zeros(args.envs, dtype=np.int32)

    start = time.time()
    total_steps = 0
    iteration = 0

    print(f"训练 {args.minutes:g} 分钟 / {args.steps:,} 步，{args.envs} 个环境，"
          f"对手 {opponents}，输出 {out_path}")

    while total_steps < args.steps and (time.time() - start) < args.minutes * 60:
        rollout = Rollout(args.envs, args.rollout, 51, 5)
        for _ in range(args.rollout):
            actions, logp, values = model.act(obs)
            next_obs, rewards, dones, infos = vec.step(actions)
            rollout.add(obs, actions, logp, values, rewards, dones)

            ep_return += rewards
            ep_len += 1
            for i, done in enumerate(dones):
                if done:
                    returns.append(float(ep_return[i]))
                    wins.append(1.0 if infos[i].get("winner") == "me" else 0.0)
                    lengths.append(int(ep_len[i]))
                    ep_return[i] = 0.0
                    ep_len[i] = 0
            obs = next_obs

        with torch.no_grad():
            _, last_value = model.forward(torch.as_tensor(obs, dtype=torch.float32))
        last_value = last_value.numpy()

        stats = ppo_update(model, optimizer, rollout, last_value,
                           gamma=args.gamma, lam=args.lam)
        total_steps += args.envs * args.rollout
        iteration += 1

        elapsed = time.time() - start
        fps = total_steps / max(1e-6, elapsed)
        msg = (f"iter {iteration:4d} | {total_steps:>9,} 步 | {fps:7.0f} 步/秒 | "
               f"回报 {np.mean(returns):+.2f} | 胜率 {100 * np.mean(wins):3.0f}% | "
               f"回合 {np.mean(lengths):4.0f} | pl {stats['policy_loss']:+.3f} "
               f"vl {stats['value_loss']:.3f} ent {stats['entropy']:.2f}")
        print(msg, flush=True)

        if iteration % args.eval_every == 0 or total_steps >= args.steps:
            for opp in [s for s in args.eval_opponents.split(",") if s]:
                result = evaluate(model, opp, episodes=args.eval_episodes, seed=1000 + iteration)
                print(f"  [评估 vs {opp:12s}] 胜 {result['wins']} 负 {result['losses']} "
                      f"平 {result['draws']} | 胜率 {100 * result['win_rate']:.0f}% "
                      f"| 平均 {result['avg_steps']:.0f} 步", flush=True)
            save_model(model, out_path, meta={
                "steps": total_steps,
                "opponents": list(opponents),
                "elapsed_sec": round(elapsed, 1),
            })
            print(f"  [保存] {out_path}", flush=True)

    if not os.path.exists(out_path):
        save_model(model, out_path, meta={"steps": total_steps, "opponents": list(opponents)})
    print(f"完成：{total_steps:,} 步，用时 {time.time() - start:.0f} 秒，模型 {out_path}")


if __name__ == "__main__":
    main()
