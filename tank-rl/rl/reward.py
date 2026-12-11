"""奖励函数：终局奖励 + 事件奖励 + 势函数塑形 + 小惩罚。

对应方案 4.4 的权重表；所有数值都在 config.RewardConfig 里，
这里只负责把 match.events 翻译成奖励。
"""

from __future__ import annotations

import math

from .config import RewardConfig


class RewardShaper:
    def __init__(self, cfg: RewardConfig, slot: int = 0) -> None:
        self.cfg = cfg
        self.slot = slot
        self.path_prev: float | None = None
        self.opponent_self_killed = False

    def reset(self, path_norm: float | None = None) -> None:
        self.path_prev = path_norm
        self.opponent_self_killed = False

    # ------------------------------------------------------------ 事件
    def events(self, events: list[tuple]) -> tuple[float, dict]:
        """把事件流翻译成奖励；返回 (奖励, 统计项)。"""
        r = 0.0
        stats = {"kills": 0, "deaths": 0, "self_kills": 0, "shots": 0}
        for ev in events:
            kind = ev[0]
            if kind == "fire":
                r += self.cfg.fire
                stats["shots"] += 1
            elif kind == "bounce":
                if ev[1] == self.slot and len(ev) > 2 and ev[2] == 1:
                    r += self.cfg.bounce
            elif kind == "kill":
                victim = ev[1]
                killer = ev[2]
                bullet = ev[3] if len(ev) > 3 else None
                if victim == self.slot:
                    r += self.cfg.death
                    stats["deaths"] += 1
                    if killer is None:            # 被自己的炮弹打死
                        r += self.cfg.self_kill
                        stats["self_kills"] += 1
                elif killer == self.slot:
                    r += self.cfg.kill
                    stats["kills"] += 1
                    if bullet is not None and getattr(bullet, "bounces", 0) > 0:
                        r += self.cfg.kill_bank      # 折线击杀
                        stats["bank_kills"] = stats.get("bank_kills", 0) + 1
                elif victim != self.slot and killer is None:
                    self.opponent_self_killed = True
        return r, stats

    # ------------------------------------------------------------ 塑形
    def shaping(self, path_now: float, gamma: float) -> float:
        """势函数 Φ(s) = -路径距离，奖励 λ(γΦ' - Φ)。"""
        if self.path_prev is None:
            self.path_prev = path_now
            return 0.0
        prev = self.path_prev
        self.path_prev = path_now
        return self.cfg.shaping * (gamma * (-path_now) - (-prev))

    # ------------------------------------------------------------ 终局
    def terminal(self, winner: int | None, reason: str) -> float:
        if winner == self.slot:
            if self.opponent_self_killed:
                return self.cfg.win_self_kill
            return self.cfg.win
        if winner is None:
            return self.cfg.draw
        return self.cfg.lose

    # ------------------------------------------------------------ 小惩罚
    def wall_bump(self, pressed_forward: bool, moved: float) -> float:
        """想往前开却被墙/车顶住，按帧给一点惩罚（每帧都很小）。"""
        if pressed_forward and moved < 0.15:
            return self.cfg.wall
        return 0.0


def potential(path_norm: float) -> float:
    """文档里用的势函数形式，便于实验记录。"""
    return -float(path_norm)


def gae(rewards, values, dones, gamma: float, lam: float, last_value: float):
    """广义优势估计（向量版：rewards/values 是 T×N，dones 是 T×N）。"""
    import numpy as np

    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    T, N = rewards.shape
    adv = np.zeros_like(rewards)
    ret = np.zeros_like(rewards)
    next_adv = np.zeros(N, dtype=np.float32)
    boot = np.asarray(last_value, dtype=np.float32).reshape(-1)
    next_val = np.broadcast_to(boot, (N,)).astype(np.float32).copy()
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * nonterminal - values[t]
        next_adv = delta + gamma * lam * nonterminal * next_adv
        adv[t] = next_adv
        ret[t] = next_adv + values[t]
        next_val = values[t]
    return adv, ret


def explained_var(pred, target) -> float:
    import numpy as np

    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    var = target.var()
    if var < 1e-8:
        return 0.0
    return float(1.0 - ((target - pred) ** 2).mean() / var)


def clip_angle(a: float) -> float:
    return (a + math.pi) % math.tau - math.pi
