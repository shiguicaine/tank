"""电脑对手：网格寻路 + 走廊对射，按难度调整枪法。"""

from __future__ import annotations

import math
import random

from .config import BULLET_RADIUS, BULLET_SPEED, TURN_SPEED, Difficulty, TANK_RADIUS
from .entities import InputState, bullet_would_self_hit


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= math.tau
    while a < -math.pi:
        a += math.tau
    return a


class Bot:
    def __init__(self, tank, rng: random.Random, difficulty: Difficulty) -> None:
        self.tank = tank
        self.rng = rng
        self.diff = difficulty
        self.phase = rng.uniform(0.0, math.tau)
        self.bias = rng.uniform(-1.0, 1.0) * difficulty.aim_bias
        self.reverse_timer = 0.0
        self.curiosity = rng.uniform(0.02, 0.06)
        self.aim_aligned = 0.0
        self.fire_delay = rng.uniform(*difficulty.fire_delay)
        self.reaction = difficulty.reaction * rng.uniform(0.8, 1.2)
        self.los_time = 0.0
        self.path = None
        self.path_goal = None
        self.path_timer = 0.0
        self.last_pos = None
        self.no_progress = 0.0
        self.no_los_near = 0.0

    # ------------------------------------------------------------ 主逻辑
    def think(self, match, dt: float) -> InputState:
        inp = InputState()
        tank = self.tank
        if not tank.alive:
            return inp

        # 只剩自己时也要动：躲流弹（不能开火，match 会拦）
        if getattr(match, "phase", "live") == "settle":
            return self._settle_dodge(match, tank)

        enemies = [o for o in match.tanks if o.alive and o is not tank]
        if not enemies:
            return inp
        target = min(enemies, key=lambda o: (o.pos - tank.pos).length_squared())
        maze = match.maze

        delta = target.pos - tank.pos
        dist = max(1.0, delta.length())
        los = maze.line_clear(tank.pos, target.pos)
        self.los_time = self.los_time + dt if los else 0.0

        wobble = math.sin(match.time * 2.3 + self.phase) * self.diff.aim_wobble
        aim_angle = self._aim_angle(tank, target, dist)

        if los:
            desired = aim_angle + self.bias + wobble
        else:
            path_dir = self._path_direction(maze, tank, target, dt)
            desired = path_dir if path_dir is not None else math.atan2(delta.y, delta.x)

        # 贴脸但看不到对方时，多半是卡在拐角互相顶牛：倒一下车打破僵局
        if los or dist > 220:
            self.no_los_near = 0.0
        else:
            self.no_los_near += dt
            if self.no_los_near > 1.2 and self.reverse_timer <= 0.0:
                self.no_los_near = 0.0
                self.reverse_timer = self.rng.uniform(0.45, 0.85)
                self.path_timer = 0.0
                self.fire_delay = 0.0

        diff = wrap_angle(desired - tank.angle)
        if abs(diff) > 0.035:
            if diff > 0:
                inp.right = True
            else:
                inp.left = True

        if self.reverse_timer > 0.0:
            self.reverse_timer -= dt
            inp.down = True
            self._maybe_fire(inp, tank, aim_angle, los, maze, dt)
            return inp

        forward = tank.forward
        ahead_clear = maze.line_clear(
            tank.pos + forward * (TANK_RADIUS + 3),
            tank.pos + forward * 46,
        )

        if los and dist < self.diff.standoff:
            # 拉开一点距离再继续对射（倒车不改变炮口朝向）
            if dist < self.diff.standoff * 0.65:
                inp.down = True
        elif abs(diff) < 0.38 and ahead_clear:
            inp.up = True

        self._check_progress(dt, tank, inp)
        self._maybe_fire(inp, tank, aim_angle, los, maze, dt)
        return inp

    def _settle_dodge(self, match, tank) -> InputState:
        """只剩自己时：朝远离最近来袭炮弹的方向挪，别站着挨流弹。"""
        inp = InputState()
        threat = None
        best = 1e9
        for bullet in match.bullets:
            if bullet.dead:
                continue
            delta = tank.pos - bullet.pos
            dist = delta.length()
            if dist > 220 or dist < 1e-6:
                continue
            if bullet.vel.dot(delta) <= 0:
                continue
            if dist < best:
                best = dist
                threat = bullet
        if threat is None:
            return inp
        away = tank.pos - threat.pos
        desired = math.atan2(away.y, away.x)
        diff = wrap_angle(desired - tank.angle)
        if abs(diff) > 0.45:
            inp.right = diff > 0
            inp.left = diff < 0
        else:
            inp.up = True
        return inp

    def _aim_angle(self, tank, target, dist: float) -> float:
        """带提前量的瞄准角：子弹飞行时间 + 自己转到位的时间。"""
        base = math.atan2(target.pos.y - tank.pos.y, target.pos.x - tank.pos.x)
        turn_t = abs(wrap_angle(base - tank.angle)) / TURN_SPEED
        travel = dist / BULLET_SPEED + turn_t
        aim_point = target.pos
        if self.diff.lead > 0.0:
            aim_point = target.pos + target.velocity * (travel * self.diff.lead)
        delta = aim_point - tank.pos
        return math.atan2(delta.y, delta.x)

    def _check_progress(self, dt: float, tank, inp: InputState) -> None:
        """真的走不动时倒车脱困。"""
        if self.last_pos is None:
            self.last_pos = tank.pos.copy()
            return
        moved = (tank.pos - self.last_pos).length()
        if inp.up and moved < 1.5:
            self.no_progress += dt
        else:
            self.no_progress = max(0.0, self.no_progress - dt * 2.0)
        self.last_pos = tank.pos.copy()
        if self.no_progress > 0.45:
            self.no_progress = 0.0
            self.reverse_timer = self.rng.uniform(0.4, 0.75)
            self.path_timer = 0.0

    # ------------------------------------------------------------ 寻路
    def _path_direction(self, maze, tank, target, dt: float):
        cell = maze.cell_at(tank.pos)
        goal = maze.cell_at(target.pos)
        self.path_timer -= dt
        if (self.path is None or self.path_goal != goal or self.path_timer <= 0.0
                or self.path[0] != cell):
            self.path = maze.path(cell, goal) or [cell]
            self.path_goal = goal
            self.path_timer = 0.45
        if len(self.path) > 1:
            a = maze.cell_center(self.path[0])
            b = maze.cell_center(self.path[1])
            return math.atan2(b.y - a.y, b.x - a.x)
        return None

    # ------------------------------------------------------------ 开火
    def _maybe_fire(self, inp: InputState, tank, aim_angle: float,
                    los: bool, maze, dt: float) -> None:
        aim_err = abs(wrap_angle(aim_angle - tank.angle))
        muzzle = tank.muzzle
        ready = (
            aim_err <= self.diff.aim_tolerance
            and not maze.circle_blocked(muzzle, BULLET_RADIUS + 2)
            and maze.line_clear(tank.pos, muzzle)
        )
        if not ready:
            self.aim_aligned = 0.0
            return
        self.aim_aligned += dt
        if self.aim_aligned < self.fire_delay:
            return
        if los:
            if self.los_time < self.reaction:
                return
        else:
            if self.rng.random() >= self.diff.bank:
                return
            if bullet_would_self_hit(maze, muzzle, tank.forward, tank.pos):
                # 这发会弹回来打自己，缓一下换个角度
                self.aim_aligned = 0.0
                self.fire_delay = self.rng.uniform(0.2, 0.45)
                return
        inp.fire = True
        self.aim_aligned = 0.0
        self.fire_delay = self.rng.uniform(*self.diff.fire_delay)
