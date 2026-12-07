"""坦克、炮弹、粒子与碰撞。"""

from __future__ import annotations

import math
import random
from collections import deque

import pygame

from .config import (
    ACCEL,
    BARREL_LEN,
    BULLET_LIFE,
    BULLET_RADIUS,
    BULLET_SPEED,
    FLOOR,
    MAX_BOUNCES,
    SHADOW,
    TANK_RADIUS,
    TANK_REVERSE_SPEED,
    TANK_SPEED,
    TURN_SPEED,
    WHITE,
    mix,
    shade,
)


class InputState:
    __slots__ = ("up", "down", "left", "right", "fire")

    def __init__(self, up=False, down=False, left=False, right=False, fire=False):
        self.up = up
        self.down = down
        self.left = left
        self.right = right
        self.fire = fire


# ------------------------------------------------------------------ 几何工具
def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def circle_rect_contact(pos: pygame.Vector2, radius: float, rect: pygame.Rect):
    """圆与矩形相交时返回 (法线x, 法线y, 推出距离)。"""
    cx = _clamp(pos.x, rect.left, rect.right)
    cy = _clamp(pos.y, rect.top, rect.bottom)
    dx, dy = pos.x - cx, pos.y - cy
    d2 = dx * dx + dy * dy
    if d2 > radius * radius:
        return None
    if d2 > 1e-9:
        d = math.sqrt(d2)
        return dx / d, dy / d, radius - d
    # 圆心落在矩形内部：从最近的一条边推出去
    left = pos.x - rect.left
    right = rect.right - pos.x
    top = pos.y - rect.top
    bottom = rect.bottom - pos.y
    best = min(left, right, top, bottom)
    if best == left:
        return -1.0, 0.0, left + radius
    if best == right:
        return 1.0, 0.0, right + radius
    if best == top:
        return 0.0, -1.0, top + radius
    return 0.0, 1.0, bottom + radius


def bullet_would_self_hit(maze, start, direction, shooter_pos,
                          max_bounces: int = MAX_BOUNCES,
                          max_distance: float = BULLET_SPEED * BULLET_LIFE,
                          step: float = 10.0) -> bool:
    """粗略模拟炮弹轨迹，判断这发会不会绕回来打到自己。

    只在赌弹墙（看不到敌人）时用，开销可控。
    """
    pos = pygame.Vector2(start)
    vel = pygame.Vector2(direction)
    if vel.length_squared() == 0:
        return False
    vel.scale_to_length(step)
    bounces = 0
    travelled = 0.0
    own_radius = (TANK_RADIUS + BULLET_RADIUS + 3.0) ** 2
    while travelled < max_distance and bounces <= max_bounces:
        pos += vel
        travelled += step
        if travelled > 55.0 and (pos - shooter_pos).length_squared() < own_radius:
            return True
        for wall in maze.walls:
            contact = circle_rect_contact(pos, BULLET_RADIUS, wall)
            if contact is None:
                continue
            nx, ny, depth = contact
            pos.x += nx * depth
            pos.y += ny * depth
            normal = pygame.Vector2(nx, ny)
            if vel.dot(normal) < 0.0:
                vel.reflect_ip(normal)
                bounces += 1
                if bounces > max_bounces:
                    return False
    return False


def simulate_bullet(maze, pos, direction, horizon: float,
                    dt: float = 1.0 / 60.0,
                    speed: float = BULLET_SPEED,
                    radius: float = BULLET_RADIUS,
                    max_bounces: int = MAX_BOUNCES):
    """逐步复刻 Bullet.update 的墙内弹道（不考虑坦克），用于 AI 预测。

    和真实炮弹的落点误差为 0（同样的子步长、同样的 circle_rect_contact、
    同样的推出后反射顺序）。返回 [(t, x, y, vx, vy, bounces), ...]。
    """
    p = pygame.Vector2(pos)
    v = pygame.Vector2(direction)
    if v.length_squared() == 0.0:
        return [(0.0, p.x, p.y, 0.0, 0.0, 0)]
    v.scale_to_length(speed)
    out = [(0.0, p.x, p.y, v.x, v.y, 0)]
    t = 0.0
    bounces = 0
    while t < horizon - 1e-9:
        slice_dt = min(dt, horizon - t)
        substeps = max(1, int(math.ceil(speed * slice_dt / 6.0)))
        step_dt = slice_dt / substeps
        for _ in range(substeps):
            p += v * step_dt
            t += step_dt
            for wall in maze.walls:
                contact = circle_rect_contact(p, radius, wall)
                if contact is None:
                    continue
                nx, ny, depth = contact
                p.x += nx * depth
                p.y += ny * depth
                normal = pygame.Vector2(nx, ny)
                if v.dot(normal) < 0.0:
                    v.reflect_ip(normal)
                    bounces += 1
                    if bounces > max_bounces:
                        out.append((t, p.x, p.y, v.x, v.y, bounces))
                        return out
            out.append((t, p.x, p.y, v.x, v.y, bounces))
    return out


def resolve_circle(pos: pygame.Vector2, radius: float, walls) -> None:
    """把圆推出所有墙体。"""
    for wall in walls:
        hit = circle_rect_contact(pos, radius, wall)
        if hit is not None:
            nx, ny, depth = hit
            pos.x += nx * depth
            pos.y += ny * depth


# 坦克碰撞箱：车体 + 炮管的矩形（车头到炮口 35、车尾到后缘 14、半宽 14）
TANK_HALF_LEN = TANK_RADIUS + BARREL_LEN
TANK_HALF_W = TANK_RADIUS
# 转向时炮管的粗细（判定用，略大于实际绘制）
BARREL_HIT_R = 6.0


def _box_axes(angle: float):
    fwd = pygame.Vector2(math.cos(angle), math.sin(angle))
    right = pygame.Vector2(-fwd.y, fwd.x)
    return (pygame.Vector2(1.0, 0.0), pygame.Vector2(0.0, 1.0), fwd, right)


def tank_box_points(center, angle: float):
    """车体 + 炮管的矩形：车头到炮口 35，车尾到车体后缘 14。"""
    c = pygame.Vector2(center)
    fwd = pygame.Vector2(math.cos(angle), math.sin(angle))
    right = pygame.Vector2(-fwd.y, fwd.x)
    front = c + fwd * TANK_HALF_LEN
    back = c - fwd * TANK_HALF_W
    return [front + right * TANK_HALF_W, front - right * TANK_HALF_W,
            back - right * TANK_HALF_W, back + right * TANK_HALF_W]


def _sat_mtv(points, axes, rect: pygame.Rect):
    """分离轴定理：返回把 points 推出 rect 的最小平移向量；不相交返回 None。"""
    corners = (
        (rect.left, rect.top),
        (rect.right, rect.top),
        (rect.right, rect.bottom),
        (rect.left, rect.bottom),
    )
    best_axis = None
    best_depth = float("inf")
    for ax in axes:
        axx, axy = ax.x, ax.y
        pmin = pmax = points[0].x * axx + points[0].y * axy
        for p in points[1:]:
            d = p.x * axx + p.y * axy
            if d < pmin:
                pmin = d
            elif d > pmax:
                pmax = d
        rmin = min(cx * axx + cy * axy for cx, cy in corners)
        rmax = max(cx * axx + cy * axy for cx, cy in corners)
        overlap = min(pmax, rmax) - max(pmin, rmin)
        if overlap <= 0.0:
            return None
        if overlap < best_depth:
            best_depth = overlap
            best_axis = ax
    center = pygame.Vector2(0.0, 0.0)
    for p in points:
        center += p
    center /= len(points)
    if best_axis.dot(center - pygame.Vector2(rect.center)) < 0.0:
        best_axis = -best_axis
    return best_axis * best_depth


def _box_probe(points):
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return pygame.Rect(int(min(xs)) - 1, int(min(ys)) - 1,
                       int(max(xs) - min(xs)) + 2, int(max(ys) - min(ys)) + 2)


def tank_box_hit(pos, angle: float, walls) -> bool:
    """车体 + 炮管的矩形是否碰到墙体。"""
    points = tank_box_points(pos, angle)
    probe = _box_probe(points)
    axes = _box_axes(angle)
    for wall in walls:
        if not probe.colliderect(wall):
            continue
        if _sat_mtv(points, axes, wall) is not None:
            return True
    return False


def resolve_tank_box(pos, angle: float, walls) -> None:
    """把车体 + 炮管的矩形推出所有墙体（就地修改 pos）。"""
    axes = _box_axes(angle)
    for _ in range(3):
        points = tank_box_points(pos, angle)
        probe = _box_probe(points)
        push = pygame.Vector2(0.0, 0.0)
        for wall in walls:
            if not probe.colliderect(wall):
                continue
            hit = _sat_mtv(points, axes, wall)
            if hit is not None:
                push += hit
        if push.length_squared() < 1e-6:
            return
        pos += push


def barrel_blocked(pos, angle: float, walls) -> bool:
    """炮管（车心到炮口的一条粗线）是否碰到墙体。"""
    fwd = pygame.Vector2(math.cos(angle), math.sin(angle))
    for d in (TANK_RADIUS, 22.0, 28.0, TANK_HALF_LEN):
        p = pos + fwd * d
        for wall in walls:
            if circle_rect_contact(p, BARREL_HIT_R, wall) is not None:
                return True
    return False


def free_turn(pos, angle: float, target: float, walls) -> float:
    """炮管会撞墙时只转到能转的角度（二分逼近），保证炮管不插进墙里。"""
    if not barrel_blocked(pos, target, walls):
        return target
    lo, hi = 0.0, 1.0
    for _ in range(6):
        mid = (lo + hi) * 0.5
        if barrel_blocked(pos, angle + (target - angle) * mid, walls):
            hi = mid
        else:
            lo = mid
    return angle + (target - angle) * lo


TURN_SLIDE_MAX = 8.0


def turn_and_slide(pos, angle: float, target: float, walls):
    """转向时如果车体/炮管会蹭墙，先尝试把坦克往外挪一点点再转；挪不动就只转安全角度。

    返回 (新位置, 新角度)。
    """
    if not tank_box_hit(pos, target, walls):
        return pos, target
    moved = pygame.Vector2(pos)
    resolve_tank_box(moved, target, walls)
    if ((moved - pos).length() <= TURN_SLIDE_MAX
            and not tank_box_hit(moved, target, walls)):
        return moved, target
    return pos, free_turn(pos, angle, target, walls)


def _rect_poly(center, fwd, right, length: float, width: float):
    hl, hw = length / 2.0, width / 2.0
    return [
        center + fwd * hl + right * hw,
        center + fwd * hl - right * hw,
        center - fwd * hl - right * hw,
        center - fwd * hl + right * hw,
    ]


# ------------------------------------------------------------------ 坦克
class Tank:
    def __init__(self, slot: int, name: str, color, is_bot: bool = False) -> None:
        self.slot = slot
        self.name = name
        self.color = color
        self.is_bot = is_bot
        self.is_minion = False
        self.spawn_grace = 0.0
        self.respawn_timer = 0.0
        self.ai_label = ""
        self.score = 0
        self.kills = 0
        self.deaths = 0
        self.pos = pygame.Vector2(0, 0)
        self.angle = 0.0
        self.speed = 0.0
        self.cooldown = 0.0
        self.flash = 0.0
        self.tread = 0.0
        self.alive = False
        self.last_input = InputState()

    # 状态
    def reset(self, pos, angle: float) -> None:
        self.pos = pygame.Vector2(pos)
        self.angle = angle
        self.speed = 0.0
        self.cooldown = 0.0
        self.flash = 0.0
        self.tread = 0.0
        self.alive = True

    @property
    def forward(self) -> pygame.Vector2:
        return pygame.Vector2(math.cos(self.angle), math.sin(self.angle))

    @property
    def right(self) -> pygame.Vector2:
        return pygame.Vector2(-math.sin(self.angle), math.cos(self.angle))

    @property
    def velocity(self) -> pygame.Vector2:
        return self.forward * self.speed

    @property
    def muzzle(self) -> pygame.Vector2:
        return self.pos + self.forward * (TANK_RADIUS + BARREL_LEN)

    # 逻辑
    def update(self, dt: float, inp: InputState, match) -> None:
        if not self.alive:
            return
        turn = (1 if inp.right else 0) - (1 if inp.left else 0)
        if turn:
            # 炮管扫到墙就只转到贴墙为止，炮管任何时刻都不会插进墙里
            self.pos, self.angle = turn_and_slide(
                self.pos, self.angle, self.angle + turn * TURN_SPEED * dt,
                match.maze.walls)

        target_speed = 0.0
        if inp.up:
            target_speed = TANK_SPEED
        elif inp.down:
            target_speed = -TANK_REVERSE_SPEED
        self.speed += (target_speed - self.speed) * min(1.0, ACCEL * dt)
        if target_speed == 0.0 and abs(self.speed) < 2.0:
            self.speed = 0.0

        walls = match.maze.walls
        forward = self.forward
        # 碰撞箱按「车体 + 炮管」的矩形算：车头（前进时是炮口）或车尾顶到墙，
        # 这一步就不许再走，坦克提前停下。转向同样受它限制（见上）。
        sign = 1.0 if self.speed >= 0.0 else -1.0
        reach = TANK_HALF_LEN if sign > 0.0 else TANK_HALF_W
        step = self.pos + forward * self.speed * dt
        if self.speed and match.maze.circle_blocked(
                step + forward * (reach * sign), 2.0):
            step = self.pos  # 撞墙：这一步作废，坦克提前停下
        resolve_circle(step, TANK_RADIUS, walls)
        self.pos = step

        self.tread += self.speed * dt
        self.cooldown = max(0.0, self.cooldown - dt)
        self.flash = max(0.0, self.flash - dt)
        if inp.fire:
            match.try_fire(self)

    # 绘制
    def draw(self, surface: pygame.Surface, cam: pygame.Vector2) -> None:
        if not self.alive:
            return
        c = self.pos + cam
        f = self.forward
        r = self.right
        radius = TANK_RADIUS
        dark = shade(self.color, -0.5)
        color = self.color

        pygame.draw.circle(surface, SHADOW, (c.x + 3, c.y + 4), int(radius + 3))

        # 履带
        tread_off = radius * 0.76
        tread_len = radius * 2.15
        tread_w = radius * 0.62
        for side in (-1, 1):
            tc = c + r * (tread_off * side)
            poly = _rect_poly(tc, f, r, tread_len, tread_w)
            pygame.draw.polygon(surface, (43, 49, 61), poly)
            pygame.draw.polygon(surface, (28, 33, 42), poly, 1)
            for k in range(4):
                off = ((self.tread * 0.45 + k * tread_len / 4.0) % tread_len) - tread_len / 2.0
                p1 = tc + f * off + r * (tread_w * 0.42)
                p2 = tc + f * off - r * (tread_w * 0.42)
                pygame.draw.line(surface, (66, 74, 89), p1, p2, 1)

        # 炮管
        recoil = 3.0 if self.flash > 0 else 0.0
        muzzle_dist = radius + BARREL_LEN
        barrel_start = radius * 0.5
        barrel_center = c + f * ((barrel_start + muzzle_dist) / 2.0 - recoil)
        poly = _rect_poly(barrel_center, f, r, muzzle_dist - barrel_start, radius * 0.44)
        pygame.draw.polygon(surface, dark, poly)
        pygame.draw.polygon(surface, shade(self.color, -0.15), poly, 1)
        tip = c + f * (muzzle_dist - 2.0 - recoil)
        pygame.draw.circle(surface, shade(self.color, -0.25), tip, radius * 0.2)
        pygame.draw.circle(surface, shade(self.color, 0.35), tip, radius * 0.09)

        # 车体
        pygame.draw.circle(surface, dark, c, int(radius))
        pygame.draw.circle(surface, color, c, int(radius) - 2)
        pygame.draw.circle(surface, shade(color, 0.22), c + pygame.Vector2(-3.5, -3.5), radius * 0.3)

        # 炮塔
        pygame.draw.circle(surface, shade(color, -0.3), c, int(radius * 0.52))
        pygame.draw.circle(surface, shade(color, 0.12), c, int(radius * 0.4))
        pygame.draw.circle(surface, shade(color, -0.35), c, 2)

        # 复活无敌盾
        if self.spawn_grace > 0.0:
            pygame.draw.circle(surface, (255, 255, 255), c, int(radius + 5), 2)
            pygame.draw.circle(surface, shade(color, 0.45), c, int(radius + 5), 3)

        # 炮口火光
        if self.flash > 0:
            k = self.flash / 0.06
            base = c + f * (muzzle_dist - recoil)
            size = 4.0 + 8.0 * k
            pygame.draw.polygon(
                surface,
                (255, 186, 70),
                [base + r * size * 0.7, base + f * (size * 1.5), base - r * size * 0.7],
            )
            pygame.draw.circle(surface, (255, 240, 200), base, 3)


# ------------------------------------------------------------------ 炮弹
class Bullet:
    def __init__(self, pos, direction, owner: Tank) -> None:
        self.pos = pygame.Vector2(pos)
        self.vel = pygame.Vector2(direction) * BULLET_SPEED
        self.owner = owner
        self.color = owner.color
        self.bounces = 0
        self.life = BULLET_LIFE
        self.dead = False
        self.spawn_grace = 0.07
        self.trail: deque[pygame.Vector2] = deque(maxlen=11)
        for i in range(6):
            self.trail.append(self.pos - self.vel.normalize() * (i * 3.0))

    def update(self, dt: float, match) -> None:
        if self.dead:
            return
        self.life -= dt
        if self.life <= 0.0:
            self.dead = True
            return

        steps = max(1, int(math.ceil(self.vel.length() * dt / 6.0)))
        sdt = dt / steps
        for _ in range(steps):
            self.pos += self.vel * sdt
            self._hit_walls(match)
            if self.dead:
                return
            self.spawn_grace = max(0.0, self.spawn_grace - sdt)
            self._hit_tanks(match)
            if self.dead:
                return

        self.trail.appendleft(self.pos.copy())

    def _hit_walls(self, match) -> None:
        hit_any = False
        for wall in match.maze.walls:
            contact = circle_rect_contact(self.pos, BULLET_RADIUS, wall)
            if contact is None:
                continue
            nx, ny, depth = contact
            self.pos.x += nx * depth
            self.pos.y += ny * depth
            normal = pygame.Vector2(nx, ny)
            if self.vel.dot(normal) < 0.0:
                if self.bounces >= MAX_BOUNCES:
                    # 反弹次数用尽，这一次撞击直接击碎炮弹
                    match.on_bullet_expire(self)
                    self.dead = True
                    return
                self.vel.reflect_ip(normal)
                self.bounces += 1
                hit_any = True
                match.on_ricochet(self, normal)
        if hit_any:
            match.audio.play("bounce")

    def _hit_tanks(self, match) -> None:
        for tank in match.tanks:
            if not tank.alive:
                continue
            if tank.spawn_grace > 0.0:
                continue
            if tank is self.owner and self.spawn_grace > 0.0:
                continue
            if (tank.pos - self.pos).length_squared() <= (TANK_RADIUS + BULLET_RADIUS) ** 2:
                self.dead = True
                match.kill_tank(tank, self)
                return

    def draw(self, surface: pygame.Surface, cam: pygame.Vector2) -> None:
        if self.dead:
            return
        points = [p + cam for p in self.trail]
        points.append(self.pos + cam)
        n = len(points)
        for i in range(n - 1):
            t = 1.0 - i / max(1, n - 1)
            pygame.draw.line(
                surface,
                mix(FLOOR, self.color, 0.3 + 0.6 * t),
                points[i],
                points[i + 1],
                2,
            )

        c = self.pos + cam
        pygame.draw.circle(surface, shade(self.color, -0.6), c, 6)
        pygame.draw.circle(surface, mix(self.color, WHITE, 0.15), c, 4)
        pygame.draw.circle(surface, WHITE, c, 2)


# ------------------------------------------------------------------ 粒子
class Particle:
    __slots__ = ("kind", "pos", "vel", "life", "max_life", "color", "size", "growth", "drag")

    def __init__(self, kind, pos, vel, life, color, size, growth=0.0, drag=0.0):
        self.kind = kind
        self.pos = pygame.Vector2(pos)
        self.vel = pygame.Vector2(vel)
        self.life = life
        self.max_life = life
        self.color = color
        self.size = size
        self.growth = growth
        self.drag = drag


class Particles:
    def __init__(self) -> None:
        self.items: list[Particle] = []
        self.rng = random.Random(1234)

    def clear(self) -> None:
        self.items.clear()

    def _spark(self, pos, color, count, speed, life, spread=math.pi * 2, base_angle=0.0):
        for _ in range(count):
            a = base_angle + self.rng.uniform(-spread / 2, spread / 2)
            v = self.rng.uniform(speed * 0.35, speed)
            self.items.append(
                Particle(
                    "spark",
                    pos,
                    (math.cos(a) * v, math.sin(a) * v),
                    self.rng.uniform(life * 0.5, life),
                    color,
                    1.6,
                    drag=6.0,
                )
            )

    def muzzle(self, pos, forward, color) -> None:
        base = math.atan2(forward.y, forward.x)
        self._spark(pos, (255, 232, 170), 7, 210.0, 0.16, spread=0.9, base_angle=base)
        self.items.append(Particle("flash", pos, (0, 0), 0.08, (255, 248, 220), 13.0))

    def ricochet(self, pos, normal, color) -> None:
        base = math.atan2(normal.y, normal.x)
        self._spark(pos, mix(color, WHITE, 0.4), 6, 150.0, 0.22, spread=1.7, base_angle=base)

    def explosion(self, pos, color) -> None:
        self.items.append(Particle("flash", pos, (0, 0), 0.12, (255, 236, 200), 17.0))
        self.items.append(Particle("ring", pos, (0, 0), 0.3, (255, 206, 146), 9.0, growth=115.0))
        self.items.append(Particle("ring", pos, (0, 0), 0.46, mix(color, WHITE, 0.55), 5.0, growth=150.0))
        for _ in range(30):
            a = self.rng.uniform(0, math.pi * 2)
            v = self.rng.uniform(70, 340)
            offset = pygame.Vector2(math.cos(a) * 4.0, math.sin(a) * 4.0)
            self.items.append(
                Particle(
                    "spark",
                    pos + offset,
                    (math.cos(a) * v, math.sin(a) * v),
                    self.rng.uniform(0.28, 0.75),
                    self.rng.choice((color, (255, 196, 92), (255, 240, 210))),
                    self.rng.uniform(1.4, 2.8),
                    drag=3.2,
                )
            )
        for _ in range(9):
            a = self.rng.uniform(0, math.pi * 2)
            v = self.rng.uniform(10, 65)
            self.items.append(
                Particle(
                    "smoke",
                    pos + pygame.Vector2(math.cos(a) * 5, math.sin(a) * 5),
                    (math.cos(a) * v, math.sin(a) * v),
                    self.rng.uniform(0.45, 0.95),
                    (128, 132, 140),
                    self.rng.uniform(4, 9),
                    growth=11.0,
                    drag=2.6,
                )
            )

    def dust(self, pos, color) -> None:
        self._spark(pos, color, 4, 80.0, 0.18)

    def update(self, dt: float) -> None:
        alive = []
        for p in self.items:
            p.life -= dt
            if p.life <= 0:
                continue
            p.pos += p.vel * dt
            if p.drag:
                p.vel *= max(0.0, 1.0 - p.drag * dt)
            if p.kind == "smoke":
                p.size += p.growth * dt
            alive.append(p)
        self.items = alive

    def draw(self, surface: pygame.Surface, cam: pygame.Vector2) -> None:
        for p in self.items:
            if p.kind != "smoke":
                continue
            t = max(0.0, p.life / p.max_life)
            pos = p.pos + cam
            radius = max(1, int(p.size))
            pygame.draw.circle(surface, mix(FLOOR, p.color, 0.12 + 0.2 * t), pos, radius)
            pygame.draw.circle(surface, mix(FLOOR, p.color, 0.2 + 0.26 * t), pos, max(1, int(radius * 0.6)))

        for p in self.items:
            if p.kind == "smoke":
                continue
            t = max(0.0, p.life / p.max_life)
            pos = p.pos + cam
            if p.kind == "spark":
                end = pos - p.vel * 0.02
                pygame.draw.line(surface, mix(FLOOR, p.color, 0.35 + 0.65 * t), pos, end, 2)
            elif p.kind == "ring":
                radius = p.size + p.growth * (1.0 - t)
                pygame.draw.circle(surface, mix(FLOOR, p.color, t * 0.9), pos, int(radius), 2)
            elif p.kind == "flash":
                radius = max(2, int(p.size * (0.4 + 0.6 * t)))
                pygame.draw.circle(surface, (255, 112, 34), pos, radius)
                pygame.draw.circle(surface, (255, 176, 64), pos, max(1, int(radius * 0.72)))
                pygame.draw.circle(surface, (255, 238, 178), pos, max(1, int(radius * 0.4)))
