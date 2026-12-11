"""V3 状态编码：5 通道语义栅格图 + 结构化向量。

栅格图给 CNN 学迷宫结构，向量给 MLP 学精确的坐标、速度、弹道与回合信息。
两路都来自同一帧 match 状态，训练与部署共用。
"""

from __future__ import annotations

import math

import numpy as np

from tankbattle.config import (
    BULLET_LIFE,
    BULLET_SPEED,
    FIRE_COOLDOWN,
    MAX_BULLETS,
    TANK_SPEED,
    WIDTH,
    HEIGHT,
)
from tankbattle.entities import TANK_HALF_LEN, TANK_HALF_W, BARREL_HIT_R
from .geometry import RAY_ANGLES, ray_distances

from .config import MAP_CHANNELS, MAP_H, MAP_W, MAP_CELL, VEC_DIM

MAX_BULLET_SLOTS = 10   # 双方最多 5+5 发；槽位按炮弹 uid 固定，不会随数量变化错位
_NORM_POS = 1200.0
_NORM_DIST = 1200.0
_NORM_VEL = BULLET_SPEED
_RAY_MAX = 600.0


def _rotate(vx: float, vy: float, angle: float) -> tuple[float, float]:
    """世界坐标 -> ego 坐标（forward, right）。"""
    c, s = math.cos(angle), math.sin(angle)
    return vx * c + vy * s, -vx * s + vy * c


class ObsBuilder:
    """把一局比赛编码成 (map, vec)。墙的栅格每回合缓存一次。"""

    def __init__(self, cell: float = MAP_CELL, map_h: int = MAP_H, map_w: int = MAP_W) -> None:
        self.cell = float(cell)
        self.map_h = int(map_h)
        self.map_w = int(map_w)
        self._walls_key = None
        self._walls_grid = None
        self._walls_arr = None

    # ------------------------------------------------------------ 栅格图
    def _ensure_walls(self, match) -> None:
        key = id(match.maze)
        if self._walls_key == key:
            return
        grid = np.zeros((self.map_h, self.map_w), dtype=np.float32)
        cs = self.cell
        for rect in match.maze.walls:
            c0 = max(0, int(rect.left // cs))
            c1 = min(self.map_w, int(math.ceil(rect.right / cs)))
            r0 = max(0, int(rect.top // cs))
            r1 = min(self.map_h, int(math.ceil(rect.bottom / cs)))
            if c1 > c0 and r1 > r0:
                grid[r0:r1, c0:c1] = 1.0
        self._walls_grid = grid
        self._walls_arr = np.array(
            [(w.left, w.top, w.right, w.bottom) for w in match.maze.walls],
            dtype=np.float32,
        )
        self._walls_key = key

    def _fill_box(self, ch: np.ndarray, cx: float, cy: float, angle: float,
                  half_len: float, half_w: float) -> None:
        """把旋转矩形光栅化进某一通道（只遍历外接框内的小块格子）。"""
        cs = self.cell
        c, s = math.cos(angle), math.sin(angle)
        ex = abs(half_len * c) + abs(half_w * s)
        ey = abs(half_len * s) + abs(half_w * c)
        x0 = max(0, int((cx - ex) // cs))
        x1 = min(self.map_w, int((cx + ex) // cs) + 1)
        y0 = max(0, int((cy - ey) // cs))
        y1 = min(self.map_h, int((cy + ey) // cs) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) * cs - cx
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) * cs - cy
        gx, gy = np.meshgrid(xs, ys)
        fwd = gx * c + gy * s
        right = -gx * s + gy * c
        mask = (np.abs(fwd) <= half_len) & (np.abs(right) <= half_w)
        sub = ch[y0:y1, x0:x1]
        np.maximum(sub, mask.astype(np.float32), out=sub)

    def _splat(self, ch: np.ndarray, x: float, y: float) -> None:
        cs = self.cell
        c = int(x // cs)
        r = int(y // cs)
        if 0 <= r < self.map_h and 0 <= c < self.map_w:
            ch[r, c] = 1.0

    def build_map(self, match, tank) -> np.ndarray:
        self._ensure_walls(match)
        grid = np.zeros((self.map_channels, self.map_h, self.map_w), dtype=np.float32)
        grid[0] = self._walls_grid
        if tank.alive:
            self._fill_box(grid[1], tank.pos.x, tank.pos.y, tank.angle,
                           TANK_HALF_LEN, TANK_HALF_W)
        for other in match.tanks:
            if other is not tank and other.alive:
                self._fill_box(grid[2], other.pos.x, other.pos.y, other.angle,
                               TANK_HALF_LEN, TANK_HALF_W)
        for b in match.bullets:
            if b.dead:
                continue
            self._splat(grid[3 if b.owner is tank else 4], b.pos.x, b.pos.y)
        return grid

    @property
    def map_channels(self) -> int:
        return MAP_CHANNELS

    # ------------------------------------------------------------ 向量
    def build_vector(self, match, tank) -> np.ndarray:
        obs = np.zeros(VEC_DIM, dtype=np.float32)
        i = 0
        # ---- 自身
        obs[i + 0] = tank.pos.x / WIDTH
        obs[i + 1] = tank.pos.y / HEIGHT
        obs[i + 2] = math.sin(tank.angle)
        obs[i + 3] = math.cos(tank.angle)
        obs[i + 4] = tank.speed / TANK_SPEED
        obs[i + 5] = min(1.0, max(0.0, tank.cooldown / FIRE_COOLDOWN))
        ammo = sum(1 for b in match.bullets if not b.dead and b.owner is tank)
        obs[i + 6] = ammo / MAX_BULLETS
        muzzle = tank.pos + tank.forward * (TANK_HALF_LEN + 4.0)
        obs[i + 7] = 1.0 if match.maze.circle_blocked(muzzle, BARREL_HIT_R) else 0.0
        obs[i + 8] = 1.0 if tank.alive else 0.0
        i += 9

        # ---- 敌人
        enemies = [o for o in match.tanks if o.alive and o is not tank]
        if enemies:
            enemy = min(enemies, key=lambda o: (o.pos - tank.pos).length_squared())
            dx = enemy.pos.x - tank.pos.x
            dy = enemy.pos.y - tank.pos.y
            dist = math.hypot(dx, dy)
            fwd, right = _rotate(dx, dy, tank.angle)
            vf, vr = _rotate(enemy.velocity.x, enemy.velocity.y, tank.angle)
            los = match.maze.line_clear(tank.pos, enemy.pos)
            threat = 0.0
            if los and dist > 1e-3:
                # 敌人车头指向「我」时威胁最大：forward · (我 - 敌人)
                ef = enemy.forward
                to_me_x = tank.pos.x - enemy.pos.x
                to_me_y = tank.pos.y - enemy.pos.y
                threat = max(0.0, (ef.x * to_me_x + ef.y * to_me_y) / dist)
            obs[i:i + 10] = (1.0, fwd / _NORM_POS, right / _NORM_POS,
                             vf / _NORM_VEL, vr / _NORM_VEL,
                             math.sin(enemy.angle - tank.angle),
                             math.cos(enemy.angle - tank.angle),
                             min(1.0, dist / _NORM_DIST), 1.0 if los else 0.0, threat)
        i += 10

        # ---- 固定 10 个炮弹槽：槽位 = 炮弹 uid % 10，同一发炮弹永远在同一槽
        # （修复按距离排序、子弹数量一变槽位特征整体错位的问题）。
        bullets = [b for b in match.bullets if not b.dead]
        for k, b in enumerate(bullets):
            uid = getattr(b, "uid", None)
            slot = uid % MAX_BULLET_SLOTS if isinstance(uid, int) else k
            dx = b.pos.x - tank.pos.x
            dy = b.pos.y - tank.pos.y
            fwd, right = _rotate(dx, dy, tank.angle)
            vf, vr = _rotate(b.vel.x, b.vel.y, tank.angle)
            base = i + slot * 6
            obs[base + 0] = fwd / _NORM_POS
            obs[base + 1] = right / _NORM_POS
            obs[base + 2] = vf / _NORM_VEL
            obs[base + 3] = vr / _NORM_VEL
            obs[base + 4] = 1.0 if b.owner is not tank else 0.0
            obs[base + 5] = min(1.0, b.life / BULLET_LIFE)
        i += MAX_BULLET_SLOTS * 6
        obs[i] = min(1.0, len(bullets) / (MAX_BULLETS * 2))
        i += 1

        # ---- 16 方向墙体距离
        if tank.alive:
            rays = ray_distances((tank.pos.x, tank.pos.y), tank.angle, self._walls_arr)
            obs[i:i + len(rays)] = rays / _RAY_MAX
        i += len(RAY_ANGLES)

        # ---- 回合信息
        path_dist = 1.0
        if enemies:
            try:
                cells = match.maze.path(match.maze.cell_at(tank.pos),
                                        match.maze.cell_at(enemies[0].pos))
            except (KeyError, IndexError):
                cells = None
            if cells:
                path_dist = min(1.0, len(cells) / 40.0)
        obs[i + 0] = min(1.0, match.round_time / 60.0)
        obs[i + 1] = 1.0 if match.phase == "live" else 0.0
        obs[i + 2] = 1.0 if match.phase == "settle" else 0.0
        obs[i + 3] = path_dist
        obs[i + 4] = (tank.score - (enemies[0].score if enemies else 0)) / 5.0
        obs[i + 5] = min(1.0, max(0.0, match.phase_t / 2.4))
        i += 6
        return obs

    def build(self, match, tank) -> dict:
        return {"map": self.build_map(match, tank), "vec": self.build_vector(match, tank)}
