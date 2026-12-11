"""射线几何：与游戏解耦的一份拷贝。

原实现在 `tankbattle/observation.py`（旧 51 维观测），但「本体修完bug」的
纯游戏版里没有这个文件，所以训练包自带一份，避免依赖游戏侧的训练代码。
"""

from __future__ import annotations

import math

import numpy as np

RAY_COUNT = 16
RAY_ANGLES = [k * math.tau / RAY_COUNT for k in range(RAY_COUNT)]
RAY_MAX = 600.0


def ray_distances(origin, angle: float, walls: np.ndarray,
                  max_d: float = RAY_MAX) -> np.ndarray:
    """从 origin 向 16 个方向发射射线，返回第一个墙面的距离（截断到 max_d）。

    walls 是 (N, 4) 的 x1, y1, x2, y2 数组（slab 法一次算完 16 条）。
    """
    ang = np.array(RAY_ANGLES, dtype=np.float32) + np.float32(angle)
    dx = np.cos(ang).astype(np.float32)[:, None]
    dy = np.sin(ang).astype(np.float32)[:, None]
    x1, y1, x2, y2 = walls[:, 0], walls[:, 1], walls[:, 2], walls[:, 3]

    ox, oy = float(origin[0]), float(origin[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1 = (x1[None, :] - ox) / dx
        tx2 = (x2[None, :] - ox) / dx
        ty1 = (y1[None, :] - oy) / dy
        ty2 = (y2[None, :] - oy) / dy
    txmin = np.minimum(tx1, tx2)
    txmax = np.maximum(tx1, tx2)
    tymin = np.minimum(ty1, ty2)
    tymax = np.maximum(ty1, ty2)
    t_enter = np.maximum(txmin, tymin)
    t_exit = np.minimum(txmax, tymax)
    hit = (t_exit >= t_enter) & (t_enter > 0.0) & (t_enter <= max_d)
    return np.where(hit, t_enter, max_d).min(axis=1).astype(np.float32)
