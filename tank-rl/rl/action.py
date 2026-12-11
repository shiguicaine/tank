"""组合动作空间：18 个离散动作 = 3（移动）× 3（转向）× 2（开火）。

编号规则与方案一致：action = move * 6 + turn * 2 + fire
    move: 0 停止 / 1 前进 / 2 后退
    turn: 0 不转 / 1 左转 / 2 右转
    fire: 0 不开火 / 1 开火
"""

from __future__ import annotations

from tankbattle.entities import InputState

MOVES = ("stop", "forward", "back")
TURNS = ("none", "left", "right")
N_ACTIONS = 18


def decode(action: int) -> tuple[int, int, int]:
    """把动作编号拆成 (move, turn, fire)。"""
    action = int(action)
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"动作编号越界: {action}")
    return action // 6, (action % 6) // 2, action % 2


def encode(move: int, turn: int, fire: int) -> int:
    """(move, turn, fire) -> 动作编号。"""
    return move * 6 + turn * 2 + fire


def to_input(action: int) -> InputState:
    """动作编号 -> 引擎的 InputState。"""
    move, turn, fire = decode(action)
    return InputState(
        up=move == 1,
        down=move == 2,
        left=turn == 1,
        right=turn == 2,
        fire=bool(fire),
    )


# 18 个动作对应的按键组合，调试 / 文档用
ACTION_TABLE = [
    (MOVES[m], TURNS[t], bool(f))
    for m in range(3)
    for t in range(3)
    for f in range(2)
]
