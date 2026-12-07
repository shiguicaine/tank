"""训练用观测特征：把一局对战压成一个固定长度的、以自己为中心的向量。

训练脚本（train/*）和运行时对手（tankbattle/learned.py）共用这里的实现，
保证训练和实际对局看到的是同一种输入。

坐标约定（ego frame）：
    x 轴 = 车头朝前，y 轴 = 车身右侧，
    所有长度都除以一个固定尺度，落在大致 [-1, 1] 区间。
"""

from __future__ import annotations

import math

import numpy as np

from .config import (
    BULLET_SPEED,
    FIRE_COOLDOWN,
    TANK_SPEED,
)

# 归一化尺度
_NORM_POS = 1200.0     # 场地对角线量级
_NORM_DIST = 1200.0
_NORM_VEL = BULLET_SPEED
_RAY_MAX = 600.0

# 射线方向（相对车头的角度偏移）
RAY_ANGLES = [k * math.tau / 16.0 for k in range(16)]
MAX_BULLET_FEATURES = 4

OBS_DIM = 11 + MAX_BULLET_FEATURES * 6 + len(RAY_ANGLES)


def _walls_array(maze) -> np.ndarray:
    """迷宫墙矩形 -> (N, 4) 的 x1, y1, x2, y2 数组。"""
    return np.array(
        [(w.left, w.top, w.right, w.bottom) for w in maze.walls],
        dtype=np.float32,
    )


def ray_distances(origin, angle: float, walls: np.ndarray,
                  max_d: float = _RAY_MAX) -> np.ndarray:
    """从 origin 向 16 个方向发射射线，返回第一个墙面的距离（截断到 max_d）。"""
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
    dist = np.where(hit, t_enter, max_d).min(axis=1)
    return dist.astype(np.float32)


def _rotate(vx: float, vy: float, angle: float):
    """世界坐标 -> ego 坐标（forward, right）。"""
    c, s = math.cos(angle), math.sin(angle)
    return vx * c + vy * s, -vx * s + vy * c


def build_observation(match, tank) -> np.ndarray:
    """tank 视角的一帧观测。"""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    i = 0

    obs[i] = tank.speed / TANK_SPEED
    i += 1
    obs[i] = min(1.0, max(0.0, tank.cooldown / FIRE_COOLDOWN))
    i += 1

    enemies = [o for o in match.tanks if o.alive and o is not tank]
    enemy = None
    if enemies:
        enemy = min(enemies, key=lambda o: (o.pos - tank.pos).length_squared())

    walls = getattr(tank, "_obs_walls", None)
    if walls is None or getattr(tank, "_obs_maze", None) is not match.maze:
        walls = _walls_array(match.maze)
        tank._obs_walls = walls
        tank._obs_maze = match.maze

    if enemy is not None:
        dx = enemy.pos.x - tank.pos.x
        dy = enemy.pos.y - tank.pos.y
        dist = math.hypot(dx, dy)
        fwd, right = _rotate(dx, dy, tank.angle)
        vfwd, vright = _rotate(enemy.velocity.x, enemy.velocity.y, tank.angle)
        los = match.maze.line_clear(tank.pos, enemy.pos)
        threat = 0.0
        if los and dist > 1e-3:
            ef = enemy.forward
            threat = max(0.0, (ef.x * dx + ef.y * dy) / dist)
        obs[i:i + 8] = (1.0, fwd / _NORM_POS, right / _NORM_POS,
                        vfwd / _NORM_VEL, vright / _NORM_VEL,
                        dist / _NORM_DIST, 1.0 if los else 0.0, threat)
    i += 8

    # 最近的几发炮弹
    bullets = sorted(
        (b for b in match.bullets if not b.dead),
        key=lambda b: (b.pos - tank.pos).length_squared(),
    )[:MAX_BULLET_FEATURES]
    obs[i] = len(bullets) / 5.0
    i += 1
    for b in bullets:
        dx = b.pos.x - tank.pos.x
        dy = b.pos.y - tank.pos.y
        fwd, right = _rotate(dx, dy, tank.angle)
        vfwd, vright = _rotate(b.vel.x, b.vel.y, tank.angle)
        d = math.hypot(dx, dy)
        threat = 0.0
        if d > 1e-3:
            threat = max(0.0, (-dx * b.vel.x - dy * b.vel.y) / (d * BULLET_SPEED))
        obs[i:i + 6] = (fwd / _NORM_POS, right / _NORM_POS,
                        vfwd / _NORM_VEL, vright / _NORM_VEL,
                        1.0 if b.owner is not tank else 0.0, threat)
        i += 6

    rays = ray_distances((tank.pos.x, tank.pos.y), tank.angle, walls)
    obs[i:i + len(rays)] = rays / _RAY_MAX
    return obs


def build_observation_np(match, tank) -> np.ndarray:
    return build_observation(match, tank)
