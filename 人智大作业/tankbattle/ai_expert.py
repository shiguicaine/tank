"""专家级 AI：短时域精确弹道 + 提前量瞄准 + 自身流弹规避 + settle 走位。

设计要点（只做决策，不碰物理参数）：

- 弹道预测：用 entities 的同一套圆-矩形碰撞逐步推演（与引擎 0.00px 对齐）。
  长时域解析近似（AABB/大步长）会越走越偏，因此只跑短时域：敌方弹 0.9s、
  自己的回旋弹 2.5s；开火前做 0.9s 官方精确检查 + 2.5s 逐步扩展检查。
- 瞄准：对可见目标解提前量交点，残差控制在单帧转身步长以内再开火；慢弹只打
  1.4 秒飞行内的近中距离。
- 威胁：每帧把场上所有在飞炮弹（包括 owner=自己）按真实位置/速度向前推演，
  和自己「原地不动 / 保持速度直行」两条参考轨迹比最近距离。
- 规避：对九种输入组合做 0.9s 前向仿真，选间距最大的动作；自己的回旋弹
  则提前 2.5s 找一个安全格撤离。
- settle：只剩自己时不能开火，但引擎仍调用 act，这里继续走位躲真实流弹。
- 混战纪律：自己的弹在飞时不主动乱走、不同屏堆弹；按敌人弹夹/比分选目标。
"""

from __future__ import annotations

import math
import random
import time as _time

import pygame

from .agents import Agent
from .config import (
    ACCEL,
    BULLET_LIFE,
    BULLET_RADIUS,
    BULLET_SPEED,
    MAX_BOUNCES,
    MAX_BULLETS,
    TANK_RADIUS,
    TANK_REVERSE_SPEED,
    TANK_SPEED,
    TURN_SPEED,
)
from .entities import InputState, circle_rect_contact, simulate_bullet

TAU = math.tau
HIT_R = TANK_RADIUS + BULLET_RADIUS          # 炮弹命中坦克的中心距阈值
SPAWN_AHEAD = TANK_RADIUS + 22.0 - 2.0       # 与 Match.try_fire 的生成点一致
MAX_TRAVEL = BULLET_SPEED * BULLET_LIFE      # 炮弹最大行程

# 决策参数
FIRE_LATERAL = 16.0        # 允许的横向瞄准误差（像素）
FIRE_ANGLE_TOL = 0.060     # 允许的角度残差（弧度）
NEAR_RANGE = 175.0         # 小于它开始倒车拉开距离
FAR_RANGE = 330.0          # 大于它主动压近
BOUNCE_MAX_RANGE = 460.0   # 借墙射击的最大目标距离（慢弹飞不了太远）
BOUNCE_SCAN_INTERVAL = 0.15
HOLD_DIST = 260.0          # 看不到敌人且距离小于它时，停下守住路口
HOLD_TIMEOUT = 0.7         # 守着不动的上限，超时主动压近防止僵持
CLOSE_RANGE = 160.0        # 低于它且瞄不准时打断接触
BOUNCE_MAX_AIM = 0.8       # 借墙解最多瞄这么久，打不出去就换打法
HUNT_AFTER = 12.0          # 回合僵持超过这个时间就主动压上

# 弹道预测：和引擎逐步同构，只跑短时域（长时域解析近似会漂）
DODGE_HORIZON = 0.9        # 每帧躲闪时域
DODGE_DT = 1.0 / 30.0
TRACE_CAP = MAX_BOUNCES + 2          # 旧解析弹道推演上限（只用于机会弹扫描）
ENEMY_HORIZON = 0.9        # 敌方在飞弹看多远
OWN_HORIZON = 2.5          # 自己的弹回得慢，提前 2.5 秒撤离
FIRE_CHECK_HORIZON = 0.9   # 开火时精确自伤检查窗口
FIRE_CHECK_R = HIT_R + 12.0
OWN_SAFE_R = HIT_R + 16.0
ENEMY_SAFE_R = HIT_R + 8.0
ESC_SAFE_R = HIT_R + 18.0
OWN_BULLET_CAP = 2         # 自己同时在飞的炮弹上限（少留隐患）
FIRE_TRAVEL_CAP = 1.4      # 慢弹只在 1.4 秒飞行内开火
NEAR_ENEMY_MOVE = 240.0    # 自己的弹在飞时，只有近战才允许主动平移
FAN_MAX_DIST = 900.0
_FAN_ANGLES = [i * TAU / 48.0 for i in range(48)]


def _wrap(a: float) -> float:
    while a > math.pi:
        a -= TAU
    while a < -math.pi:
        a += TAU
    return a


# ------------------------------------------------------------------ 墙体索引
class _Grid:
    """把墙按格子索引，供「点 / 小圆附近」的碰撞查询使用。"""

    __slots__ = ("cell", "grid", "walls")

    def __init__(self, walls, cell: float = 72.0) -> None:
        self.cell = cell
        self.walls = walls
        grid: dict[tuple[int, int], list] = {}
        for w in walls:
            c0 = int(math.floor(w.left / cell))
            c1 = int(math.floor((w.right - 0.01) / cell))
            r0 = int(math.floor(w.top / cell))
            r1 = int(math.floor((w.bottom - 0.01) / cell))
            for c in range(c0, c1 + 1):
                for r in range(r0, r1 + 1):
                    grid.setdefault((c, r), []).append(w)
        self.grid = grid

    def near(self, x: float, y: float, radius: float):
        cell = self.cell
        c0 = int(math.floor((x - radius) / cell))
        c1 = int(math.floor((x + radius) / cell))
        r0 = int(math.floor((y - radius) / cell))
        r1 = int(math.floor((y + radius) / cell))
        if (c1 - c0 + 1) * (r1 - r0 + 1) > 12:
            return self.walls
        out = []
        grid = self.grid
        for c in range(c0, c1 + 1):
            for r in range(r0, r1 + 1):
                bucket = grid.get((c, r))
                if bucket:
                    out.extend(bucket)
        return out


def _blocked(index: _Grid, x: float, y: float, radius: float) -> bool:
    for w in index.near(x, y, radius):
        cx = w.left if x < w.left else (w.right if x > w.right else x)
        cy = w.top if y < w.top else (w.bottom if y > w.bottom else y)
        dx = x - cx
        dy = y - cy
        if dx * dx + dy * dy < radius * radius:
            return True
    return False


def _push_out(index: _Grid, pos: pygame.Vector2, radius: float) -> None:
    """与 entities.resolve_circle 等价的局部推挤。"""
    for w in index.near(pos.x, pos.y, radius):
        cx = pos.x if pos.x < w.left else (w.right if pos.x > w.right else pos.x)
        cy = pos.y if pos.y < w.top else (w.bottom if pos.y > w.bottom else pos.y)
        dx = pos.x - cx
        dy = pos.y - cy
        d2 = dx * dx + dy * dy
        if d2 > radius * radius:
            continue
        if d2 > 1e-9:
            d = math.sqrt(d2)
            # 只推开露出墙面的那一小段
            push = radius - d
            pos.x += dx / d * push
            pos.y += dy / d * push
        else:
            left = pos.x - w.left
            right = w.right - pos.x
            top = pos.y - w.top
            bottom = w.bottom - pos.y
            best = min(left, right, top, bottom)
            if best == left:
                pos.x = w.left - radius
            elif best == right:
                pos.x = w.right + radius
            elif best == top:
                pos.y = w.top - radius
            else:
                pos.y = w.bottom + radius


def _hit_normal(w: pygame.Rect, px: float, py: float, dx: float, dy: float):
    """根据射线方向与命中点，选出「迎面」的那一面法线。

    不依赖命中点恰好落在某条边上（pygame clipline 会做整数取整，偏差可达 1px），
    只在这个方向上可能迎面的两面里挑离命中点更近的一面。
    """
    best_d = 1e9
    nx = 0.0
    ny = 0.0
    if dx > 1e-9:
        d = abs(px - w.left)
        if d < best_d:
            best_d = d
            nx, ny = -1.0, 0.0
    elif dx < -1e-9:
        d = abs(px - w.right)
        if d < best_d:
            best_d = d
            nx, ny = 1.0, 0.0
    if dy > 1e-9:
        d = abs(py - w.top)
        if d < best_d:
            best_d = d
            nx, ny = 0.0, -1.0
    elif dy < -1e-9:
        d = abs(py - w.bottom)
        if d < best_d:
            best_d = d
            nx, ny = 0.0, 1.0
    return nx, ny


def _trace(walls, sx: float, sy: float, angle: float,
           max_dist: float, bounces_left: int):
    """沿 angle 追踪炮弹中心，返回 [(x0,y0,x1,y1,t0,t1), ...]（时间单位：秒）。"""
    dx = math.cos(angle)
    dy = math.sin(angle)
    px, py = sx, sy
    dist = 0.0
    segs = []
    inv = 1.0 / BULLET_SPEED
    for _ in range(TRACE_CAP):
        if dist >= max_dist - 0.05:
            break
        remain = max_dist - dist
        ex = px + dx * remain
        ey = py + dy * remain
        best_t = remain + 1.0
        hx = hy = 0.0
        hit_w = None
        for w in walls:
            x0 = w.left
            y0 = w.top
            x1 = w.right
            y1 = w.bottom
            # 起点已经在膨胀矩形内部：这是贴墙/刚反射的情形，忽略这面墙
            if x0 < px < x1 and y0 < py < y1:
                continue
            clip = w.clipline((px, py), (ex, ey))
            if not clip:
                continue
            p0 = clip[0]
            t = (p0[0] - px) * dx + (p0[1] - py) * dy
            if t <= 1e-6 or t >= best_t:
                continue
            best_t = t
            hit_w = w
            hx = float(p0[0])
            hy = float(p0[1])
        if hit_w is None:
            segs.append((px, py, ex, ey, dist * inv, (dist + remain) * inv))
            break
        segs.append((px, py, hx, hy, dist * inv, (dist + best_t) * inv))
        if bounces_left <= 0:
            break
        nx, ny = _hit_normal(hit_w, hx, hy, dx, dy)
        dot = dx * nx + dy * ny
        if dot >= 0.0:
            # 理论上不会发生；退化为反向
            nx, ny = -nx, -ny
            dot = -dot
        dx -= 2.0 * dot * nx
        dy -= 2.0 * dot * ny
        px = hx + dx * 0.08
        py = hy + dy * 0.08
        dist += best_t
        bounces_left -= 1
    return segs


def _segment_clear(walls, x0: float, y0: float, x1: float, y1: float) -> bool:
    """线段是否不与墙体相交（用于射线/可见性判定，walls 已按炮弹半径膨胀）。"""
    a = (x0, y0)
    b = (x1, y1)
    for w in walls:
        if w.clipline(a, b):
            return False
    return True


def _path_hit(segs, ex: float, ey: float, vx: float, vy: float,
              lead: float, step: float = 12.0, stop_below: float = 0.0):
    """轨迹与匀速移动目标（带提前量）的最近距离与到达时间。"""
    best = 1e9
    best_t = 0.0
    stop2 = stop_below * stop_below if stop_below > 0.0 else 0.0
    for (x0, y0, x1, y1, t0, t1) in segs:
        length = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(length / step))
        for i in range(n + 1):
            f = i / n
            t = t0 + (t1 - t0) * f
            x = x0 + (x1 - x0) * f
            y = y0 + (y1 - y0) * f
            dx = x - (ex + vx * t * lead)
            dy = y - (ey + vy * t * lead)
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
                best_t = t
                if stop2 and d2 <= stop2:
                    return math.sqrt(d2), t
    return math.sqrt(best) if best < 1e8 else 999.0, best_t


def _path_clearance(segs, x0: float, y0: float, vx: float, vy: float,
                    t_from: float = 0.12, step: float = 16.0,
                    reject_below: float = 0.0) -> float:
    """轨迹在 t_from 之后与「坦克保持当前速度直行」参考线的最近距离。"""
    best = 1e9
    stop2 = reject_below * reject_below if reject_below > 0.0 else 0.0
    for (sx, sy, ex, ey, t0, t1) in segs:
        length = math.hypot(ex - sx, ey - sy)
        n = max(1, int(length / step))
        for i in range(n + 1):
            f = i / n
            t = t0 + (t1 - t0) * f
            if t < t_from:
                continue
            dx = sx + (ex - sx) * f - (x0 + vx * t)
            dy = sy + (ey - sy) * f - (y0 + vy * t)
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
                if stop2 and d2 <= stop2:
                    return math.sqrt(d2)
    return math.sqrt(best) if best < 1e8 else 999.0


def _seg_hit_time(seg, origin, now, px, py, vx, vy, radius,
                  t_lo, t_hi):
    """线段弹道 vs 匀速移动坦克，返回首次进入 radius 的时间（绝对值）。

    seg 的时间是相对 origin 的；now 也是绝对时间。只查 [now+t_lo, now+t_hi]。
    """
    x0, y0, x1, y1, t0, t1 = seg
    dur = t1 - t0
    if dur <= 1e-9:
        return None
    a0 = origin + t0
    a1 = origin + t1
    start = a0 if a0 > now + t_lo else now + t_lo
    end = a1 if a1 < now + t_hi else now + t_hi
    if start > end:
        return None
    f = (start - a0) / dur
    bx = x0 + (x1 - x0) * f
    by = y0 + (y1 - y0) * f
    vbx = (x1 - x0) / dur
    vby = (y1 - y0) / dur
    dt0 = start - now
    ax = bx - (px + vx * dt0)
    ay = by - (py + vy * dt0)
    c = ax * ax + ay * ay - radius * radius
    if c <= 0.0:
        return start
    rx = vbx - vx
    ry = vby - vy
    a = rx * rx + ry * ry
    if a < 1e-12:
        return None
    b = 2.0 * (ax * rx + ay * ry)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    s = (-b - sq) / (2.0 * a)
    if s < 0.0:
        s = (-b + sq) / (2.0 * a)
    if s < 0.0 or s > (end - start):
        return None
    return start + s


def _first_hit_time(segs, origin, now, px, py, vx, vy, radius, t_lo, t_hi):
    """整条弹道里最早会命中参考轨迹的时间。"""
    if not segs:
        return None
    best = None
    for seg in segs:
        t = _seg_hit_time(seg, origin, now, px, py, vx, vy, radius, t_lo, t_hi)
        if t is not None and (best is None or t < best):
            best = t
    return best


def _pos_at(segs, t):
    for (x0, y0, x1, y1, t0, t1) in segs:
        if t <= t1:
            if t <= t0 or t1 - t0 < 1e-9:
                return x0, y0
            f = (t - t0) / (t1 - t0)
            return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
    return None


def _vel_at(segs, t):
    for (x0, y0, x1, y1, t0, t1) in segs:
        if t <= t1:
            if t1 - t0 < 1e-9:
                return 0.0, 0.0
            inv = 1.0 / (t1 - t0)
            return (x1 - x0) * inv, (y1 - y0) * inv
    return 0.0, 0.0


def _seg_point_dist2(x0, y0, x1, y1, px, py):
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        ex = x0 - px
        ey = y0 - py
        return ex * ex + ey * ey
    t = ((px - x0) * dx + (py - y0) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    ex = x0 + dx * t - px
    ey = y0 + dy * t - py
    return ex * ex + ey * ey


def _path_point_min2(segs, px, py, t_from=0.15):
    """弹道（t_from 之后）到某个点的最近距离平方。"""
    best = 1e18
    for (x0, y0, x1, y1, t0, t1) in segs:
        if t1 < t_from:
            continue
        d = _seg_point_dist2(x0, y0, x1, y1, px, py)
        if d < best:
            best = d
    return best


# 所有 AI 共享的炮弹弹道缓存：同一条轨迹只推演一次
_PATH_MAZE = [None]
_PATH_CACHE = {}


class _WallList:
    __slots__ = ("walls",)


class _Shot:
    __slots__ = ("angle", "travel", "miss", "kind")

    def __init__(self, angle: float, travel: float, miss: float, kind: str) -> None:
        self.angle = angle
        self.travel = travel
        self.miss = miss
        self.kind = kind


# ------------------------------------------------------------------ 主类
class ExpertBotAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._maze = None
        self._grid = None
        self._walls_infl = None
        self._round = -1
        # 炮弹轨迹缓存：id(bullet) -> (bullet, segs, origin_time)
        self._bcache: dict[int, tuple] = {}
        # 导航
        self._nav_path = None
        self._nav_goal = None
        self._nav_t = 0.0
        self._stuck = 0.0
        self._reverse_t = 0.0
        self._last_pos = None
        # 借墙射击
        self._bounce: _Shot | None = None
        self._bounce_t = -999.0
        self._bounce_target = None
        # 规避状态
        self._dodge_action = None
        self._idle_t = 0.0
        self._bounce_aim_t = 0.0
        self._hunt = False
        self._scan_i = 0
        self._fan = (None, -999.0, None)
        self._escape_cell = None
        self._escape_until = 0.0
        self._escape_heading = None
        self._escape_heading_t = 0.0
        # 统计（供外部评测读取）
        self.stats = {"calls": 0, "time": 0.0, "max": 0.0,
                      "fire_direct": 0, "fire_bounce": 0, "hold_frames": 0,
                      "hunt_frames": 0, "evade_frames": 0,
                      "rej_own": 0, "rej_align": 0, "rej_muzzle": 0,
                      "rej_self": 0, "rej_travel": 0, "fire_ok": 0,
                      "rej_miss": 0,
                      "sol_frames": 0, "sol_direct": 0, "sol_bounce": 0}

    # -------------------------------------------------------------- 生命周期
    def _ensure_round(self, match) -> None:
        maze = match.maze
        if maze is self._maze:
            return
        self._maze = maze
        self._round = match.round_no
        self._grid = _Grid(maze.walls)
        infl = [
            pygame.Rect(w.x - BULLET_RADIUS, w.y - BULLET_RADIUS,
                        w.w + 2 * BULLET_RADIUS, w.h + 2 * BULLET_RADIUS)
            for w in maze.walls
        ]
        self._walls_infl = infl
        self._bcache.clear()
        self._nav_path = None
        self._nav_goal = None
        self._nav_t = 0.0
        self._stuck = 0.0
        self._reverse_t = 0.0
        self._last_pos = None
        self._bounce = None
        self._bounce_t = -999.0
        self._bounce_target = None
        self._dodge_action = None
        self._idle_t = 0.0
        self._bounce_aim_t = 0.0
        self._hunt = False
        self._scan_i = 0
        self._fan = (None, -999.0, None)
        self._escape_cell = None
        self._escape_until = 0.0
        self._escape_heading = None
        self._escape_heading_t = 0.0

    # -------------------------------------------------------------- 主逻辑
    def act(self, match, tank, dt: float) -> InputState:
        _t0 = _time.perf_counter()
        try:
            out = self._act(match, tank, dt)
        finally:
            cost = _time.perf_counter() - _t0
            self.stats["calls"] += 1
            self.stats["time"] += cost
            if cost > self.stats["max"]:
                self.stats["max"] = cost
        return out

    def _act(self, match, tank, dt: float) -> InputState:
        if not tank.alive:
            return InputState()
        phase = getattr(match, "phase", "live")
        if phase not in ("live", "settle"):
            return InputState()
        self._ensure_round(match)
        now = match.time
        if phase == "settle":
            # settle：只剩自己（或对手已死）也要走位躲流弹，不能站桩
            return self._act_settle(match, tank, dt)

        enemies = [t for t in match.tanks if t.alive and t is not tank]
        if not enemies:
            return InputState()

        # 1) 直射解（每帧都算，很便宜）
        best_shot = None
        best_enemy = None
        for e in enemies:
            shot = self._solve_direct(tank, e)
            if shot is not None and (
                    best_shot is None
                    or shot.travel < best_shot.travel - 0.05
                    or (abs(shot.travel - best_shot.travel) <= 0.05
                        and shot.miss < best_shot.miss)):
                best_shot = shot
                best_enemy = e

        # 2) 无直射时：锁定一个借墙/机会解，瞄准期间不换角度（避免转不过来）
        #    4 人混战里盲射回旋弹自伤代价太高，只用直射
        ffa = len(match.tanks) >= 3
        if best_shot is None and not ffa:
            locked = self._bounce
            if locked is not None:
                if (now - self._bounce_t > 0.85
                        or self._bounce_target is None
                        or not self._bounce_target.alive
                        or (self._bounce_target.pos - tank.pos).length()
                        > BOUNCE_MAX_RANGE + 160.0):
                    self._bounce = None
                    locked = None
            if locked is None and now - self._bounce_t > BOUNCE_SCAN_INTERVAL:
                cand = self._solve_bounce(match, tank, enemies, now)
                if cand is None:
                    cand, cand_enemy = self._scan_fan(match, tank, enemies)
                    if cand is not None:
                        self._bounce_target = cand_enemy
                if cand is not None:
                    self._bounce = cand
                    self._bounce_t = now
            if self._bounce is not None:
                best_shot = self._bounce
                best_enemy = self._bounce_target

        # 借墙解瞄太久还打不出去，说明几何在漂：放弃它去换位置
        if best_shot is not None and best_shot.kind == "bounce":
            self._bounce_aim_t += dt
            if self._bounce_aim_t > BOUNCE_MAX_AIM:
                best_shot = None
                self._bounce = None
                self._bounce_aim_t = 0.0
        else:
            self._bounce_aim_t = 0.0

        if best_shot is None:
            self._idle_t += dt
        else:
            self._idle_t = 0.0
            self.stats["sol_frames"] += 1
            self.stats["sol_" + best_shot.kind] += 1

        # 长时间僵持：不再守点，主动找对手
        if match.round_time > HUNT_AFTER:
            self._hunt = True
        if self._hunt:
            self.stats["hunt_frames"] += 1
            if best_shot is not None and best_shot.kind == "bounce":
                best_shot = None
                self._bounce = None
            self._idle_t = HOLD_TIMEOUT

        # 3) 威胁：一次短时域精确推演同时覆盖敌方近弹和自己 2.5 秒内的
        #    回旋弹（自己的弹 owner 也是自己，必须当威胁）。
        timeline, imm, samples = self._assess_threats(match, tank, now)
        own_entries = [z for z in timeline if z[4]]
        if own_entries:
            self.stats["evade_frames"] += 1
            t_self = own_entries[0][0]
            pts = own_entries[0][2]
            cen = self._find_escape_cell(match, tank, pts, t_self)
            if imm:
                inp = self._act_evade(match, tank, timeline, imm, samples,
                                      None, dt)
            else:
                d = (cen - tank.pos).length() if cen is not None else 0.0
                if cen is not None and d > 20.0:
                    inp = self._steer_to(tank, cen, dt)
                else:
                    inp = InputState()
            # 撤离路上炮口正好对准有效射击就顺手打一发（_try_fire 会自检）
            if best_shot is not None:
                turn = (1 if inp.right else 0) - (1 if inp.left else 0)
                if self._try_fire(match, tank, best_shot, best_enemy, turn, dt,
                                  allow_self_check=(best_shot.kind == "bounce")):
                    inp.fire = True
            return inp

        # 4) 近弹威胁（0.9 秒内会命中自己）
        desired_angle = best_shot.angle if best_shot is not None else None
        if imm:
            self.stats["evade_frames"] += 1
            inp = self._act_evade(match, tank, timeline, imm, samples,
                                  desired_angle, dt)
            if best_shot is not None:
                turn = (1 if inp.right else 0) - (1 if inp.left else 0)
                if self._try_fire(match, tank, best_shot, best_enemy, turn, dt,
                                  allow_self_check=(best_shot.kind == "bounce")):
                    inp.fire = True
            return inp

        self._dodge_action = None

        # 5) 正常行动
        if best_shot is not None:
            inp = self._act_engage(match, tank, best_shot, best_enemy, dt)
        else:
            # 看不见敌人又不远：守住路口，等它自己走进枪口
            nearest = min(enemies, key=lambda e: (e.pos - tank.pos).length_squared())
            dist = (nearest.pos - tank.pos).length()
            los = match.maze.line_clear(tank.pos, nearest.pos)
            if not los and 120.0 < dist < HOLD_DIST and self._idle_t < HOLD_TIMEOUT:
                self.stats["hold_frames"] += 1
                inp = self._act_hold(match, tank, nearest, dt)
            else:
                inp = self._act_navigate(match, tank, enemies, dt)

        # 自己的弹在飞时别乱走（远离敌人时只转向/开火，不主动平移），
        # 避免自己开进 8 秒寿命的返回弹道。
        own_count = sum(1 for b in match.bullets
                        if not b.dead and b.owner is tank)
        if own_count > 0:
            nearest = min(enemies, key=lambda e: (e.pos - tank.pos).length_squared())
            if (nearest.pos - tank.pos).length() > NEAR_ENEMY_MOVE:
                inp.up = False
                inp.down = False
        return inp

    # -------------------------------------------------------------- 直射
    def _solve_direct(self, tank, enemy) -> _Shot | None:
        """对可见目标做带提前量的直射解。

        提前量不是盲目取 1.0：目标移动会让瞄准射线贴着墙角时被挡住。这里对
        0.0~1.0 的若干提前量分别求交，选出「弹道畅通 + 横向偏差够小」的解。
        """
        walls = self._walls_infl
        sx = tank.pos.x
        sy = tank.pos.y
        ex = enemy.pos.x
        ey = enemy.pos.y
        vx = enemy.velocity.x
        vy = enemy.velocity.y
        if vx * vx + vy * vy < 1.0:
            vx = vy = 0.0
        dist = math.hypot(ex - sx, ey - sy)
        if dist < 1.0:
            return None
        best = None
        for lead in (1.0, 0.78, 0.55, 0.3, 0.0):
            t = max(0.0, (dist - SPAWN_AHEAD) / BULLET_SPEED)
            px = ex
            py = ey
            for _ in range(4):
                px = ex + vx * t * lead
                py = ey + vy * t * lead
                d = math.hypot(px - sx, py - sy)
                t = max(0.0, (d - SPAWN_AHEAD) / BULLET_SPEED)
            dx = px - sx
            dy = py - sy
            length = math.hypot(dx, dy)
            if length < 1.0:
                return None
            ux = dx / length
            uy = dy / length
            mx = sx + ux * SPAWN_AHEAD
            my = sy + uy * SPAWN_AHEAD
            if _blocked(self._grid, mx, my, BULLET_RADIUS + 1.0):
                continue
            # 炮弹真正需要的射程：到目标未来位置在射线上的投影
            fx = ex + vx * t
            fy = ey + vy * t
            proj = (fx - sx) * ux + (fy - sy) * uy
            if proj < SPAWN_AHEAD:
                proj = SPAWN_AHEAD
            # 只检查到交会点之前，墙后面的部分不影响命中
            if not _segment_clear(walls, mx, my,
                                  sx + ux * proj, sy + uy * proj):
                continue
            # 横向偏差：目标未来位置到射线的垂直距离
            perp = abs((fx - sx) * uy - (fy - sy) * ux)
            if perp > 13.5:
                continue
            shot = _Shot(math.atan2(uy, ux), t, perp, "direct")
            if best is None or perp < best.miss:
                best = shot
            if perp < 6.0:
                return shot
        return best

    # -------------------------------------------------------------- 借墙弹射
    def _solve_bounce(self, match, tank, enemies, now) -> _Shot | None:
        walls = self._walls_infl
        sx = tank.pos.x
        sy = tank.pos.y
        best = None
        best_enemy = None
        budget = 3
        ordered = sorted(enemies, key=lambda e: (e.pos - tank.pos).length_squared())
        for e in ordered:
            if budget <= 0:
                break
            d = (e.pos - tank.pos).length()
            if d > BOUNCE_MAX_RANGE or d < 30.0:
                continue
            vx = e.velocity.x
            vy = e.velocity.y
            t_guess = (d * 1.35) / BULLET_SPEED
            lead_x = e.pos.x + vx * t_guess * 0.5
            lead_y = e.pos.y + vy * t_guess * 0.5
            found = None
            for _attempt in range(2):
                angles = self._mirror_angles(sx, sy, lead_x, lead_y)
                for ang in angles:
                    if budget <= 0:
                        break
                    budget -= 1
                    segs = _trace(walls, sx + math.cos(ang) * SPAWN_AHEAD,
                                  sy + math.sin(ang) * SPAWN_AHEAD,
                                  ang, 1200.0, MAX_BOUNCES)
                    if not segs:
                        continue
                    miss, travel = _path_hit(segs, e.pos.x, e.pos.y, vx, vy, 0.5,
                                             step=16.0, stop_below=17.0)
                    if miss > 17.0 or travel > 2.2:
                        continue
                    clear = _path_clearance(segs, tank.pos.x, tank.pos.y,
                                            tank.velocity.x, tank.velocity.y,
                                            0.15, reject_below=HIT_R + 6.0)
                    if clear < HIT_R + 6.0:
                        continue
                    if found is None or travel < found.travel:
                        found = _Shot(ang, travel, miss, "bounce")
                if found is None:
                    break
                new_lx = e.pos.x + vx * found.travel * 0.5
                new_ly = e.pos.y + vy * found.travel * 0.5
                if abs(new_lx - lead_x) < 2.0 and abs(new_ly - lead_y) < 2.0:
                    break
                lead_x, lead_y = new_lx, new_ly
            if found is not None:
                if best is None or found.travel < best.travel:
                    best = found
                    best_enemy = e
        if best is not None:
            self._bounce_target = best_enemy
        return best

    def _scan_fan(self, match, tank, enemies):
        """机会弹：每帧轮询两个炮口角，找任何能命中敌人的弹道（含借墙）。"""
        walls = self._walls_infl
        sx = tank.pos.x
        sy = tank.pos.y
        best = None
        best_enemy = None
        for _ in range(2):
            ang = _FAN_ANGLES[self._scan_i]
            self._scan_i = (self._scan_i + 1) % len(_FAN_ANGLES)
            mx = sx + math.cos(ang) * SPAWN_AHEAD
            my = sy + math.sin(ang) * SPAWN_AHEAD
            if _blocked(self._grid, mx, my, BULLET_RADIUS + 1.0):
                continue
            segs = _trace(walls, mx, my, ang, FAN_MAX_DIST, MAX_BOUNCES)
            if not segs:
                continue
            for e in enemies:
                if not e.alive:
                    continue
                miss, travel = _path_hit(segs, e.pos.x, e.pos.y,
                                         e.velocity.x, e.velocity.y, 1.0,
                                         step=16.0, stop_below=HIT_R - 1.0)
                if miss > HIT_R - 1.0 or travel > 1.6:
                    continue
                if best is None or travel < best.travel:
                    best = _Shot(ang, travel, miss, "bounce")
                    best_enemy = e
        return best, best_enemy

    def _can_escape(self, match, tank, segs, t_impact):
        """这颗弹会绕回来：附近有没有一个够安全、来得及赶到的格子。

        4 人混战/8 秒寿命下，"先打再撤"的误差代价太高（实测自伤主要来自
        这里），最终版改为严格拒绝会绕回自己附近的弹道。
        """
        return False
        maze = match.maze
        cell = maze.cell_at(tank.pos)
        tx = tank.pos.x
        ty = tank.pos.y
        best = None
        best_reach = 1e9
        candidates = [cell] + maze.neighbors(cell)
        for c in candidates:
            cen = maze.cell_center(c)
            d2 = _path_point_min2(segs, cen.x, cen.y, 0.15)
            if d2 < ESC_SAFE_R * ESC_SAFE_R:
                continue
            reach = math.hypot(cen.x - tx, cen.y - ty) / TANK_SPEED + 0.32
            if reach < t_impact - 0.35 and reach < best_reach:
                best_reach = reach
                best = cen
        if best is None:
            return False
        self._escape_cell = best
        self._escape_until = match.time + max(1.0, min(3.0, t_impact))
        return True

    def _mirror_angles(self, sx: float, sy: float, tx: float, ty: float):
        """镜像法枚举一次弹墙的精确角度（按路径长度排序，去重后返回）。"""
        walls = self._walls_infl
        out = []
        for w in walls:
            # 只考虑离双方不太远的墙
            if (w.left > max(sx, tx) + 280.0 or w.right < min(sx, tx) - 280.0
                    or w.top > max(sy, ty) + 280.0
                    or w.bottom < min(sy, ty) - 280.0):
                continue
            # 四面镜像
            for side in range(4):
                if side == 0:            # 左面 x = left，法线 (-1,0)
                    L = w.left
                    nx, ny = -1.0, 0.0
                    if abs(tx - L) < 1.0:
                        continue
                    t2x = 2.0 * L - tx
                    t2y = ty
                    den = t2x - sx
                    if abs(den) < 1e-6:
                        continue
                    f = (L - sx) / den
                    if not (0.0 < f < 1.0):
                        continue
                    px = L
                    py = sy + f * (t2y - sy)
                    if py < w.top - 1.0 or py > w.bottom + 1.0:
                        continue
                elif side == 1:          # 右面
                    L = w.right
                    nx, ny = 1.0, 0.0
                    if abs(tx - L) < 1.0:
                        continue
                    t2x = 2.0 * L - tx
                    t2y = ty
                    den = t2x - sx
                    if abs(den) < 1e-6:
                        continue
                    f = (L - sx) / den
                    if not (0.0 < f < 1.0):
                        continue
                    px = L
                    py = sy + f * (t2y - sy)
                    if py < w.top - 1.0 or py > w.bottom + 1.0:
                        continue
                elif side == 2:          # 上面
                    L = w.top
                    nx, ny = 0.0, -1.0
                    if abs(ty - L) < 1.0:
                        continue
                    t2x = tx
                    t2y = 2.0 * L - ty
                    den = t2y - sy
                    if abs(den) < 1e-6:
                        continue
                    f = (L - sy) / den
                    if not (0.0 < f < 1.0):
                        continue
                    px = sx + f * (t2x - sx)
                    py = L
                    if px < w.left - 1.0 or px > w.right + 1.0:
                        continue
                else:                    # 下面
                    L = w.bottom
                    nx, ny = 0.0, 1.0
                    if abs(ty - L) < 1.0:
                        continue
                    t2x = tx
                    t2y = 2.0 * L - ty
                    den = t2y - sy
                    if abs(den) < 1e-6:
                        continue
                    f = (L - sy) / den
                    if not (0.0 < f < 1.0):
                        continue
                    px = sx + f * (t2x - sx)
                    py = L
                    if px < w.left - 1.0 or px > w.right + 1.0:
                        continue
                # 起点、目标都必须在墙面外侧
                if nx * (sx - px) + ny * (sy - py) <= 1.0:
                    continue
                if nx * (tx - px) + ny * (ty - py) <= 1.0:
                    continue
                l1 = math.hypot(px - sx, py - sy)
                l2 = math.hypot(tx - px, ty - py)
                total = l1 + l2
                if total > 1500.0 or l1 < SPAWN_AHEAD * 0.6:
                    continue
                out.append((total, math.atan2(py - sy, px - sx)))
        if not out:
            return ()
        out.sort(key=lambda item: item[0])
        uniq = []
        last = None
        for _, ang in out:
            if last is None or abs(_wrap(ang - last)) > 0.012:
                uniq.append(ang)
                last = ang
                if len(uniq) >= 5:
                    break
        return uniq

    # -------------------------------------------------------------- 威胁评估
    def _sim_bullet(self, sx, sy, angle, horizon, radius=BULLET_RADIUS):
        """按引擎同一套圆-矩形碰撞逐步推演，返回 [(t,x,y), ...]。

        与 entities.simulate_bullet 的碰撞逻辑一致，但用墙体空间索引只查
        附近墙，短时域（<=2s）够快，可以每帧对在飞弹跑。
        """
        dx = math.cos(angle)
        dy = math.sin(angle)
        vx = dx * BULLET_SPEED
        vy = dy * BULLET_SPEED
        px = sx
        py = sy
        bounces = 0
        dt = 1.0 / 60.0
        pts = [(0.0, px, py)]
        grid = self._grid
        vec = pygame.Vector2()
        n = int(horizon * 60.0 + 0.5)
        for i in range(1, n + 1):
            px += vx * dt
            py += vy * dt
            for w in grid.near(px, py, radius + 1.5):
                vec.x = px
                vec.y = py
                hit = circle_rect_contact(vec, radius, w)
                if hit is None:
                    continue
                nx, ny, depth = hit
                px += nx * depth
                py += ny * depth
                if vx * nx + vy * ny < 0.0:
                    if bounces >= MAX_BOUNCES:
                        return pts
                    dot = vx * nx + vy * ny
                    vx -= 2.0 * dot * nx
                    vy -= 2.0 * dot * ny
                    bounces += 1
            pts.append((i * dt, px, py))
        return pts

    def _update_bullet_cache(self, match) -> None:
        # 旧的 8 秒解析弹道缓存已废弃（长时域 AABB 近似会漂），
        # 现在每帧用真实在飞弹位置做短时域逐步推演。
        self._bcache = {}

    @staticmethod
    def _hit_time(pts, px, py, tvx, tvy, radius, t_lo=0.05, coast=0.4):
        """弹道采样点 vs 原地/匀速直行的坦克，返回首次进入命中圈的时间。"""
        r2 = radius * radius
        for (t, x, y) in pts:
            if t < t_lo:
                continue
            dx = x - px
            dy = y - py
            if dx * dx + dy * dy <= r2:
                return t
            if t <= coast:
                dx = x - (px + tvx * t)
                dy = y - (py + tvy * t)
                if dx * dx + dy * dy <= r2:
                    return t
        return None

    def _assess_threats(self, match, tank, now):
        """敌方在飞弹：拿真实位置/速度向前精确推演 0.9 秒，判断会不会命中。"""
        timeline = []
        imm = []
        samples = []
        if not match.bullets:
            return timeline, imm, samples
        px = tank.pos.x
        py = tank.pos.y
        tvx = tank.velocity.x
        tvy = tank.velocity.y
        # 先做一次廉价的候选裁剪：自己的弹优先，再按距离取最近的几发，
        # 避免混战里十几发弹都跑逐步推演把单帧成本顶爆。
        cands = []
        for b in match.bullets:
            if b.dead:
                continue
            own = b.owner is tank
            horizon = OWN_HORIZON if own else ENEMY_HORIZON
            reach = BULLET_SPEED * horizon + HIT_R + 20.0
            dx = b.pos.x - px
            dy = b.pos.y - py
            d2 = dx * dx + dy * dy
            if d2 > reach * reach:
                continue
            cands.append((d2 - (40000.0 if own else 0.0), b, own, horizon))
        if not cands:
            return timeline, imm, samples
        if len(cands) > 4:
            cands.sort(key=lambda z: z[0])
            cands = cands[:4]
        for _key, b, own, horizon in cands:
            radius = OWN_SAFE_R if own else ENEMY_SAFE_R
            speed = b.vel.length()
            if speed < 1e-6:
                continue
            ang = math.atan2(b.vel.y, b.vel.x)
            pts = self._sim_bullet(b.pos.x, b.pos.y, ang, horizon)
            t = self._hit_time(pts, px, py, tvx, tvy, radius, 0.03, 0.4)
            if t is None:
                continue
            timeline.append((t, b, pts, 0.0, own))
        if not timeline:
            return timeline, imm, samples
        timeline.sort(key=lambda item: item[0])
        ns = int(DODGE_HORIZON / DODGE_DT) + 1
        for t, b, pts, _origin, _own in timeline:
            if t > DODGE_HORIZON:
                break
            if len(imm) >= 3:
                break
            arr = [None] * ns
            for k in range(ns):
                idx = k * 2
                if idx < len(pts):
                    arr[k] = (pts[idx][1], pts[idx][2])
            imm.append(b)
            samples.append(arr)
        return timeline, imm, samples

    def _steer_to(self, tank, target, dt, tol=0.65):
        inp = InputState()
        desired = math.atan2(target.y - tank.pos.y, target.x - tank.pos.x)
        diff = _wrap(desired - tank.angle)
        step = TURN_SPEED * dt
        if diff > step * 0.5:
            inp.right = True
        elif diff < -step * 0.5:
            inp.left = True
        if abs(diff) < tol:
            inp.up = True
        return inp

    def _find_escape_cell(self, match, tank, pts, t_hit):
        """在 2 秒自弹弹道附近找一个够安全、来得及赶到的格子。"""
        maze = match.maze
        cell = maze.cell_at(tank.pos)
        best = None
        best_reach = 1e9
        for c in [cell] + maze.neighbors(cell):
            cen = maze.cell_center(c)
            dmin = 1e18
            for (t, x, y) in pts:
                if t < 0.1:
                    continue
                d = (x - cen.x) ** 2 + (y - cen.y) ** 2
                if d < dmin:
                    dmin = d
            if dmin < ESC_SAFE_R * ESC_SAFE_R:
                continue
            reach = (math.hypot(cen.x - tank.pos.x, cen.y - tank.pos.y)
                     / TANK_SPEED + 0.35)
            if reach < t_hit - 0.15 and reach < best_reach:
                best_reach = reach
                best = cen
        return best

    def _own_long_threat(self, match, tank):
        """自己的弹在 2 秒内会不会命中自己（含匀速直行参考）。"""
        if not match.bullets:
            return None
        px = tank.pos.x
        py = tank.pos.y
        tvx = tank.velocity.x
        tvy = tank.velocity.y
        reach = BULLET_SPEED * OWN_HORIZON + HIT_R + 20.0
        best = None
        for b in match.bullets:
            if b.dead or b.owner is not tank:
                continue
            dx = b.pos.x - px
            dy = b.pos.y - py
            if dx * dx + dy * dy > reach * reach:
                continue
            speed = b.vel.length()
            if speed < 1e-6:
                continue
            ang = math.atan2(b.vel.y, b.vel.x)
            pts = self._sim_bullet(b.pos.x, b.pos.y, ang, OWN_HORIZON)
            t = self._hit_time(pts, px, py, tvx, tvy, OWN_SAFE_R, 0.03, 0.5)
            if t is not None and (best is None or t < best[0]):
                best = (t, pts)
        return best

    def _act_settle(self, match, tank, dt):
        """settle 阶段：只剩自己时只走位躲流弹，不开火。"""
        timeline, imm, samples = self._assess_threats(match, tank, match.time)
        if imm:
            dodge = self._plan_dodge(match, tank, imm, samples, None, dt)
            if dodge is not None:
                up, down, left, right = dodge
                return InputState(up=up, down=down, left=left, right=right)
        return InputState()

    def _act_evade(self, match, tank, timeline, imm, samples, desired_angle, dt):
        """近弹微操；更远的弹只做「离开这条弹道」的方向选择。"""
        if imm:
            dodge = self._plan_dodge(match, tank, imm, samples, desired_angle, dt)
            if dodge is not None:
                up, down, left, right = dodge
                return InputState(up=up, down=down, left=left, right=right)
        if not timeline:
            return InputState()
        pts = timeline[0][2]
        samples2 = [(p[1], p[2]) for p in pts[::2]]
        if not samples2:
            return InputState()
        bx = tank.pos.x
        by = tank.pos.y
        best_h = None
        best_score = -1e9
        for k in range(12):
            heading = k * (TAU / 12.0)
            cx = math.cos(heading)
            cy = math.sin(heading)
            free = 0.0
            for d in (26.0, 46.0, 66.0):
                if not _blocked(self._grid, bx + cx * d, by + cy * d,
                                TANK_RADIUS + 2.0):
                    free += d
                else:
                    break
            if free < 24.0:
                continue
            worst = 1e9
            for j in range(1, 7):
                ft = min(pts[-1][0], j * 0.11)
                fx = bx + cx * TANK_SPEED * ft
                fy = by + cy * TANK_SPEED * ft
                for (sx, sy) in samples2:
                    dx = fx - sx
                    dy = fy - sy
                    dd = dx * dx + dy * dy
                    if dd < worst:
                        worst = dd
            worst = math.sqrt(worst) if worst < 1e8 else 0.0
            score = worst + free * 0.12 - abs(_wrap(heading - tank.angle)) * 2.0
            if score > best_score:
                best_score = score
                best_h = heading
        if best_h is None:
            best_h = _wrap(tank.angle + math.pi * 0.5)
        return self._steer_to(
            tank,
            pygame.Vector2(bx + math.cos(best_h) * 60.0,
                           by + math.sin(best_h) * 60.0),
            dt, 0.55)

    # -------------------------------------------------------------- 规避
    def _plan_dodge(self, match, tank, threats, samples, desired_angle, dt):
        # 九种输入组合：(up, down, left, right)
        actions = [
            (False, False, False, False),
            (True, False, False, False),
            (False, True, False, False),
            (True, False, True, False),
            (True, False, False, True),
            (False, True, True, False),
            (False, True, False, True),
            (False, False, True, False),
            (False, False, False, True),
        ]
        if len(threats) > 3:
            threats = threats[:3]
            samples = samples[:3]
        steps = len(samples[0])
        sx = tank.pos.x
        sy = tank.pos.y
        ang0 = tank.angle
        spd0 = tank.speed
        grid = self._grid
        best_score = -1e9
        best = None
        best_clear = -1e9
        for act in actions:
            up, down, left, right = act
            turn = (1 if right else 0) - (1 if left else 0)
            target_speed = TANK_SPEED if up else (-TANK_REVERSE_SPEED if down else 0.0)
            ang = ang0
            spd = spd0
            px = sx
            py = sy
            worst = 1e9
            pos = pygame.Vector2(px, py)
            for k in range(1, steps):
                ang += turn * TURN_SPEED * DODGE_DT
                spd += (target_speed - spd) * min(1.0, ACCEL * DODGE_DT)
                pos.x += math.cos(ang) * spd * DODGE_DT
                pos.y += math.sin(ang) * spd * DODGE_DT
                if k % 2 == 0:
                    _push_out(grid, pos, TANK_RADIUS)
                for arr in samples:
                    pt = arr[k]
                    if pt is None:
                        continue
                    dx = pt[0] - pos.x
                    dy = pt[1] - pos.y
                    c = math.hypot(dx, dy) - HIT_R
                    if c < worst:
                        worst = c
            score = worst * 10.0
            if desired_angle is not None:
                score -= abs(_wrap(ang - desired_angle)) * 2.5
            # 保持原有动作有一点惯性，避免抖动
            if self._dodge_action == act:
                score += 3.0
            if score > best_score:
                best_score = score
                best = act
                best_clear = worst
        if best is None:
            return None
        # 如果无论如何都会被命中，选择间距最大的
        self._dodge_action = best
        return best

    # -------------------------------------------------------------- 交火
    def _act_engage(self, match, tank, shot, enemy, dt):
        inp = InputState()
        diff = _wrap(shot.angle - tank.angle)
        step = TURN_SPEED * dt
        turn = 0
        if diff > step * 0.5:
            turn = 1
        elif diff < -step * 0.5:
            turn = -1
        predicted = tank.angle + turn * step
        err = abs(_wrap(shot.angle - predicted))

        sx = tank.pos.x
        sy = tank.pos.y
        dist = math.hypot(enemy.pos.x - sx, enemy.pos.y - sy) if enemy is not None else 300.0

        # 距离控制：倒车不改变炮口指向，适合边打边退
        if shot.kind == "direct":
            if dist < NEAR_RANGE and turn == 0:
                inp.down = True
            elif dist > FAR_RANGE and err < 0.35:
                inp.up = True

        if turn > 0:
            inp.right = True
        elif turn < 0:
            inp.left = True

        allow_self = shot.kind == "bounce"
        if self._try_fire(match, tank, shot, enemy, turn, dt,
                          allow_self_check=allow_self):
            inp.fire = True
            self.stats["fire_" + shot.kind] += 1
            self._bounce_aim_t = 0.0
            if shot.kind == "bounce":
                self._bounce = None
            return inp
        if shot.kind == "bounce" and err < 0.09:
            # 已经对准却打不出去（过期/会自伤）：丢掉这个解重新找
            self._bounce = None
        # 近距离又瞄不准：别站着对枪，先横切脱离视线
        if (shot.kind == "direct" and dist < CLOSE_RANGE and err > 0.10
                and not inp.down):
            return self._act_break_contact(match, tank, enemy, dt)
        return inp

    def _act_hold(self, match, tank, enemy, dt):
        """停下守住敌人最可能出现的路口，炮口预先对准入口。"""
        inp = InputState()
        maze = match.maze
        cell = maze.cell_at(tank.pos)
        goal = maze.cell_at(enemy.pos)
        path = maze.path(cell, goal)
        if path and len(path) > 1:
            entrance = maze.cell_center(path[1])
            desired = math.atan2(entrance.y - tank.pos.y,
                                 entrance.x - tank.pos.x)
        else:
            desired = math.atan2(enemy.pos.y - tank.pos.y,
                                 enemy.pos.x - tank.pos.x)
        diff = _wrap(desired - tank.angle)
        step = TURN_SPEED * dt
        if diff > step * 0.5:
            inp.right = True
        elif diff < -step * 0.5:
            inp.left = True
        return inp

    def _act_break_contact(self, match, tank, enemy, dt):
        """近距离脱离：选一个横向、畅通的方向开走，而不是站在原地对枪。"""
        maze = match.maze
        away = math.atan2(tank.pos.y - enemy.pos.y, tank.pos.x - enemy.pos.x)
        cell = maze.cell_at(tank.pos)
        best_heading = away
        best_score = -1e9
        candidates = [away + math.pi * 0.5, away - math.pi * 0.5, away,
                      away + math.pi * 0.75, away - math.pi * 0.75]
        for heading in candidates:
            dx = math.cos(heading)
            dy = math.sin(heading)
            free = 0.0
            for dist in (24.0, 44.0, 64.0):
                if not _blocked(self._grid, tank.pos.x + dx * dist,
                                tank.pos.y + dy * dist, TANK_RADIUS + 2.0):
                    free += dist
                else:
                    break
            score = free
            if free >= 44.0:
                score += 12.0
            if score > best_score:
                best_score = score
                best_heading = heading
        inp = InputState()
        diff = _wrap(best_heading - tank.angle)
        step = TURN_SPEED * dt
        if diff > step * 0.5:
            inp.right = True
        elif diff < -step * 0.5:
            inp.left = True
        if abs(diff) < 0.5:
            inp.up = True
        return inp

    def _try_fire(self, match, tank, shot, enemy, turn, dt, allow_self_check):
        if tank.cooldown > 0.0 or not tank.alive:
            return False
        own = 0
        for b in match.bullets:
            if not b.dead and b.owner is tank:
                own += 1
        if own >= OWN_BULLET_CAP:
            self.stats["rej_own"] += 1
            return False
        if allow_self_check and own >= 2:
            # 借墙冷枪同屏最多两发
            self.stats["rej_own"] += 1
            return False
        step = TURN_SPEED * dt
        predicted = tank.angle + turn * step
        err = abs(_wrap(shot.angle - predicted))
        if err > FIRE_ANGLE_TOL:
            self.stats["rej_align"] += 1
            return False
        if enemy is None or not enemy.alive:
            return False
        dist = (enemy.pos - tank.pos).length()
        if dist * math.sin(err) > FIRE_LATERAL:
            return False
        mx = tank.pos.x + math.cos(predicted) * SPAWN_AHEAD
        my = tank.pos.y + math.sin(predicted) * SPAWN_AHEAD
        if _blocked(self._grid, mx, my, BULLET_RADIUS + 1.0):
            self.stats["rej_muzzle"] += 1
            return False
        # 慢弹飞 1.4 秒以上命中率太低，还容易留流弹
        if shot.travel > FIRE_TRAVEL_CAP:
            self.stats["rej_travel"] += 1
            return False
        px = tank.pos.x
        py = tank.pos.y
        tvx = tank.velocity.x
        tvy = tank.velocity.y
        # 官方短时域精确推演（墙体外扩裁剪，0.9 秒窗口足够判断起身自伤）
        reach = BULLET_SPEED * FIRE_CHECK_HORIZON + BULLET_RADIUS * 2.0 + 60.0
        cull = _WallList()
        cull.walls = [
            w for w in match.maze.walls
            if (w.right >= mx - reach and w.left <= mx + reach
                and w.bottom >= my - reach and w.top <= my + reach)
        ]
        samples = simulate_bullet(
            cull, (mx, my),
            (math.cos(predicted), math.sin(predicted)),
            FIRE_CHECK_HORIZON)
        for (t, x, y, _vx, _vy, _bn) in samples:
            if t < 0.10:
                continue
            dx = x - px
            dy = y - py
            if dx * dx + dy * dy <= FIRE_CHECK_R * FIRE_CHECK_R:
                self.stats["rej_self"] += 1
                return False
            if t <= 0.35:
                dx = x - (px + tvx * t)
                dy = y - (py + tvy * t)
                if dx * dx + dy * dy <= FIRE_CHECK_R * FIRE_CHECK_R:
                    self.stats["rej_self"] += 1
                    return False
        # 再用逐步同构推演把窗口扩到 2 秒（8 秒长时域会漂，不用）
        pts2 = self._sim_bullet(mx, my, predicted, 2.5)
        if self._hit_time(pts2, px, py, tvx, tvy, FIRE_CHECK_R, 0.10, 1.2) is not None:
            self.stats["rej_self"] += 1
            return False
        # 借墙/机会弹：用本帧真实炮口再验一次命中，避免打到过期的解
        if shot.kind == "bounce":
            pts3 = self._sim_bullet(mx, my, predicted, 1.7)
            ok = False
            for (t, x, y) in pts3:
                for e in match.tanks:
                    if not e.alive or e is tank:
                        continue
                    ex = e.pos.x + e.velocity.x * t
                    ey = e.pos.y + e.velocity.y * t
                    if (x - ex) ** 2 + (y - ey) ** 2 <= (HIT_R - 1.0) ** 2:
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                self.stats["rej_miss"] += 1
                return False
        self.stats["fire_ok"] += 1
        return True

    # -------------------------------------------------------------- 导航/走位
    def _enemy_ammo(self, match, enemy):
        n = 0
        for b in match.bullets:
            if not b.dead and b.owner is enemy:
                n += 1
        return n

    def _pick_target(self, match, tank, enemies):
        """用公开状态选目标：距离 + 对方是否还能开火 + 对方比分（追领先者）。"""
        best = None
        best_score = 1e18
        for e in enemies:
            d = (e.pos - tank.pos).length()
            ammo = self._enemy_ammo(match, e)
            hot = 0.0 if (ammo >= MAX_BULLETS or e.cooldown > 0.05) else 70.0
            score = d + hot - 28.0 * e.score
            if score < best_score:
                best_score = score
                best = e
        return best

    def _act_navigate(self, match, tank, enemies, dt):
        inp = InputState()
        maze = match.maze
        target = self._pick_target(match, tank, enemies)
        cell = maze.cell_at(tank.pos)
        goal = maze.cell_at(target.pos)

        # 有直线视野时直接朝目标开
        if maze.line_clear(tank.pos, target.pos):
            desired = math.atan2(target.pos.y - tank.pos.y,
                                 target.pos.x - tank.pos.x)
        else:
            self._nav_t -= dt
            if (self._nav_path is None or self._nav_goal != goal
                    or self._nav_t <= 0.0 or cell not in self._nav_path):
                self._nav_path = maze.path(cell, goal) or [cell]
                self._nav_goal = goal
                self._nav_t = 0.35
            path = self._nav_path
            waypoint = None
            if len(path) > 1:
                for idx in range(1, len(path)):
                    c = maze.cell_center(path[idx])
                    if (c - tank.pos).length() > 34.0:
                        waypoint = c
                        break
            if waypoint is None:
                waypoint = target.pos
            desired = math.atan2(waypoint.y - tank.pos.y, waypoint.x - tank.pos.x)

        diff = _wrap(desired - tank.angle)
        step = TURN_SPEED * dt

        # 卡住脱困
        if self._reverse_t > 0.0:
            self._reverse_t -= dt
            inp.down = True
            if abs(diff) > 0.3:
                if diff > 0:
                    inp.right = True
                else:
                    inp.left = True
            return inp

        if abs(diff) > step * 0.5:
            if diff > 0:
                inp.right = True
            else:
                inp.left = True

        forward = tank.forward
        ahead_x = tank.pos.x + forward.x * (TANK_RADIUS + 26.0)
        ahead_y = tank.pos.y + forward.y * (TANK_RADIUS + 26.0)
        ahead_clear = not _blocked(self._grid, ahead_x, ahead_y, 2.0)
        if abs(diff) < 0.42 and ahead_clear:
            inp.up = True

        self._check_stuck(tank, inp, dt)
        return inp

    def _check_stuck(self, tank, inp, dt) -> None:
        if self._last_pos is None:
            self._last_pos = tank.pos.copy()
            return
        moved = (tank.pos - self._last_pos).length()
        self._last_pos = tank.pos.copy()
        if (inp.up or inp.down) and moved < 1.2:
            self._stuck += dt
        else:
            self._stuck = max(0.0, self._stuck - dt * 2.0)
        if self._stuck > 0.4:
            self._stuck = 0.0
            self._reverse_t = 0.42
            self._nav_path = None
            inp.up = False
            inp.down = True
