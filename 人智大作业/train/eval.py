"""评估：用给定模型和指定对手跑若干回合，统计胜率。"""

from __future__ import annotations

import numpy as np

from train.env import TankEnv


def evaluate(model, opponent: str, episodes: int = 10, seed: int = 0,
             max_steps: int = 3600) -> dict:
    env = TankEnv(seed=seed, opponents=(opponent,), max_steps=max_steps)
    wins = losses = draws = 0
    lengths = []
    for i in range(episodes):
        obs = env.reset(opponent, seed=seed + i)
        done = False
        info = {}
        while not done:
            action, _, _ = model.act(obs[None], deterministic=True)
            obs, _, done, info = env.step(action[0])
        lengths.append(info.get("steps", max_steps))
        if info.get("winner") == "me":
            wins += 1
        elif info.get("winner") == "enemy":
            losses += 1
        else:
            draws += 1
    return {
        "opponent": opponent,
        "episodes": episodes,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, episodes),
        "avg_steps": float(np.mean(lengths)) if lengths else 0.0,
    }
