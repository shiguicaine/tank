"""V3 PPO + 课程学习 + 自博弈 训练入口（先采集、后更新）。

用法（先跑通再谈训练时长）：
    python scripts/train_ppo.py --steps 4096 --envs 4 --device cpu      # 冒烟
    python scripts/train_ppo.py --steps 1000000 --envs 8                # 首轮预算
    python scripts/train_ppo.py --resume models/ppo_v3.pt --steps 5000000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rl.config import VEC_DIM, RLConfig               # noqa: E402
from rl.curriculum import Curriculum                 # noqa: E402
from rl.ppo import PPOTrainer, RolloutBuffer         # noqa: E402
from rl.policy import Policy                         # noqa: E402
from rl.selfplay import OpponentPool                 # noqa: E402
from rl.vec_env import VecDuelEnv                    # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="坦克动荡 V3 训练（CNN+MLP+PPO+课程+自博弈）")
    ap.add_argument("--config", default="configs/ppo_v3.json", help="超参数 JSON")
    ap.add_argument("--steps", type=int, default=None, help="本次训练的环境步数")
    ap.add_argument("--envs", type=int, default=None, help="并行环境数量")
    ap.add_argument("--device", default=None, help="cpu / cuda / auto")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--opponent", default="base:normal", help="未启用课程时的固定对手")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--no-selfplay", action="store_true")
    ap.add_argument("--resume", default=None, help="从已有权重继续")
    ap.add_argument("--out", default="models/ppo_v3.pt", help="最终权重路径")
    ap.add_argument("--log", default="logs/train_v3.csv")
    ap.add_argument("--save-every", type=int, default=10, help="每多少次更新存一次盘")
    ap.add_argument("--gate", action="store_true", help="训练结束后跑胜率门槛（规则 AI 全 90%%）")
    ap.add_argument("--gate-episodes", type=int, default=100, help="门槛检查每个对手的局数")
    ap.add_argument("--prev-model", default="", help="门槛检查用的上一代模型（默认取 --resume）")
    return ap.parse_args()


def load_config(path: str) -> RLConfig:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return RLConfig.from_dict(json.load(f))
    return RLConfig()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.ppo.total_steps = args.steps
    if args.envs is not None:
        cfg.ppo.envs = args.envs
    if args.device is not None:
        cfg.ppo.device = args.device
    if args.seed is not None:
        cfg.ppo.seed = args.seed
    device = "cuda" if cfg.ppo.device == "auto" and _cuda() else \
        (cfg.ppo.device if cfg.ppo.device != "auto" else "cpu")

    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    pool = OpponentPool(cfg.selfplay, device="cpu") if (cfg.selfplay.enabled and not args.no_selfplay) else None
    curriculum = Curriculum(cfg.curriculum, pool) if (cfg.curriculum.enabled and not args.no_curriculum) else None
    progressed = {"steps": 0}

    def provider(_episode: int):
        if curriculum is not None:
            return curriculum.sample(progressed["steps"])
        return args.opponent

    venv = VecDuelEnv(cfg, n_envs=cfg.ppo.envs, opponent=args.opponent,
                      seed=cfg.ppo.seed, opponent_provider=provider if curriculum else None)
    map_shape = (cfg.env.map_channels, cfg.env.map_h, cfg.env.map_w)
    if args.resume:
        policy = Policy.load(args.resume, cfg.net, device=device)
        print(f"[恢复] {args.resume}  (参数 {policy.n_params()/1e3:.1f}K)")
    else:
        policy = Policy(cfg.net, map_shape=map_shape, vec_dim=VEC_DIM, device=device)
        print(f"[新建] CNN+MLP 参数 {policy.n_params()/1e3:.1f}K, device={device}")
    done = int(getattr(policy, "meta", {}).get("steps", 0))
    if done:
        progressed["steps"] = done
        print(f"[续训] 已累计 {done} 步，从该步数继续")
    if args.gate and args.resume:
        policy.save(".tmp/gate_prev.pt")
    trainer = PPOTrainer(policy, cfg.ppo)
    buf = RolloutBuffer(cfg.ppo.rollout, cfg.ppo.envs, map_shape, VEC_DIM)

    obs = venv.reset()
    total = cfg.ppo.total_steps
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    log_exists = os.path.exists(args.log)
    logf = open(args.log, "a", newline="", encoding="utf-8")
    writer = csv.writer(logf)
    if not log_exists:
        writer.writerow(["steps", "updates", "reward", "policy_loss", "value_loss",
                         "entropy", "clip_frac", "ev", "win", "draw", "lose",
                         "kills", "shots", "sec_per_k", "stage"])
    start = time.time()
    updates = 0
    ep_win = ep_draw = ep_lose = ep_kills = ep_shots = 0
    while progressed["steps"] < total:
        buf.reset()
        prev_obs = obs
        for t in range(cfg.ppo.rollout):
            actions, logps, values = policy.act_batch(prev_obs)
            obs, rewards, dones, infos = venv.step(actions)
            buf.add(prev_obs, actions, logps, values, rewards, dones)
            progressed["steps"] += cfg.ppo.envs
            for info in infos:
                if "ep_return" in info:
                    outcome = info.get("outcome", "draw")
                    ep_win += outcome == "win"
                    ep_draw += outcome == "draw"
                    ep_lose += outcome == "lose"
                    ep_kills += info.get("kills", 0)
                    ep_shots += info.get("shots", 0)
            prev_obs = obs
            if progressed["steps"] >= total:
                break
        last_values = policy.values(obs)
        buf.compute(last_values, cfg.ppo.gamma, cfg.ppo.gae_lambda)
        stats = trainer.update(buf)
        updates += 1

        recent = venv.drain_episodes()
        n_ep = max(1, len(recent))
        mean_ret = float(np.mean([e["ep_return"] for e in recent])) if recent else 0.0
        elapsed = time.time() - start
        spk = progressed["steps"] / max(1e-6, elapsed) / 1000.0
        stage = curriculum.describe(progressed["steps"]) if curriculum else {"stage": 0, "name": "固定对手"}
        print(f"[{progressed['steps']:>9}/{total}] {spk:5.2f}K step/s | "
              f"R={mean_ret:6.2f} pi={stats['policy_loss']:.3f} vf={stats['value_loss']:.3f} "
              f"ent={stats['entropy']:.3f} ev={stats['explained_var']:.2f} | "
              f"W/D/L={ep_win}/{ep_draw}/{ep_lose} | 阶段{stage['stage']} {stage['name']}")
        writer.writerow([progressed["steps"], updates, round(mean_ret, 3),
                         round(stats["policy_loss"], 4), round(stats["value_loss"], 4),
                         round(stats["entropy"], 4), round(stats["clip_frac"], 3),
                         round(stats["explained_var"], 3), ep_win, ep_draw, ep_lose,
                         ep_kills, ep_shots, round(spk, 3), stage["name"]])
        logf.flush()
        ep_win = ep_draw = ep_lose = ep_kills = ep_shots = 0

        if pool is not None:
            pool.snapshot(policy, progressed["steps"])
        if updates % args.save_every == 0:
            policy.save(args.out, extra={"steps": progressed["steps"], "updates": updates})
            print(f"        ↳ 已保存 {args.out}")

    policy.save(args.out, extra={"steps": progressed["steps"], "updates": updates})
    logf.close()
    print(f"[完成] {progressed['steps']} 步，权重 {args.out}，日志 {args.log}")

    if args.gate:
        _run_gate(policy, cfg, args)


def _run_gate(policy, cfg, args) -> None:
    from rl.gate import check_rule_gate, check_selfplay_gate, rule_report, selfplay_report

    print()
    print("[门槛检查] 规则 AI 每项胜率 >= 90%，每个对手 %d 局" % args.gate_episodes)
    report = rule_report(policy, episodes=args.gate_episodes, seed=cfg.ppo.seed, cfg=cfg)
    ok, problems = check_rule_gate(report)
    prev = args.prev_model or (".tmp/gate_prev.pt" if args.resume else "")
    if prev or (cfg.selfplay.enabled and os.path.isdir("checkpoints/pool")):
        print()
        print("[门槛检查] 自博弈")
        sp = selfplay_report(policy, pool_dir="checkpoints/pool", prev_model=prev or None,
                             episodes=max(50, args.gate_episodes // 2), cfg=cfg)
        ok_sp, problems_sp = check_selfplay_gate(sp)
        ok = ok and ok_sp
        problems += problems_sp
    if ok:
        final = os.path.join(os.path.dirname(args.out), "ppo_v3_final.pt")
        policy.save(final)
        print()
        print("门槛全部通过，最终权重：%s" % final)
    else:
        print()
        print("门槛未通过，继续训练：")
        for line in problems:
            print("  - " + line)
        print("提示：用 --resume 接着训，阶段门槛过了再进下一阶段。")


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
