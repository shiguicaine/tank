"""进阶 AI：弹道解算 + 威胁规避 + 距离控制。

只读公开状态、只通过 InputState 操作坦克，不修改任何物理参数。

核心思路：
1. 弹道推演：按真实子弹半径与反射规则把炮口射线向前推演最多 3 次
   反弹，同时代入双方当前速度，判断这一发会不会命中、多久命中。
2. 开火纪律：每次扣扳机前，用「本帧转向之后」的真实炮口方向再推演
   一次，确认能命中，且整条弹道不会折返打到自己的位置（含撞墙停住
   的未来位置），否则不开火。
3. 借墙冷枪：没有视线时逐帧轮询采样炮口角度（摊薄到多帧），寻找
   一次或多次反弹后仍能命中的角度，并保留一小段时间持续瞄准。
4. 对枪走位：视线内保持中距离、面朝对手倒车（炮口始终指着人），
   对方的直射会被距离和持续位移拖慢；探测到来袭炮弹会命中自己时，
   立刻转向垂直方向闪避。
5. 寻路：没有任何射击机会时用网格 BFS 逼近对手，卡住时倒车脱困。

性能：实测 4 个本 AI 同屏时单次 act 平均约 0.73ms、p95 1.7ms、p99 2.6ms；
常规帧只做短时域解析推演，只有开火/可疑弹才调用引擎级 simulate_bullet。
不做 8 秒全寿命精确预测（那样单发要 15ms 且多次反弹后不可信）。
"""

from __future__ import annotations

import math
import random

import pygame

try:  # 既支持以包内模块导入（评测器），也支持把项目根目录加进 sys.path 后直接导入
    from tankbattle.agents import Agent
    from tankbattle.config import (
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
    from tankbattle.entities import InputState, resolve_circle, simulate_bullet
except ImportError:  # pragma: no cover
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
    from .entities import InputState, resolve_circle, simulate_bullet

TAU = math.tau
HIT_R = TANK_RADIUS + BULLET_RADIUS          # 18.0：子弹中心与坦克中心的命中距离
SPAWN_DIST = TANK_RADIUS + 20.0              # 34.0：与 game.try_fire 的炮口出生点一致
BULLET_V = BULLET_SPEED
BULLET_RANGE = BULLET_SPEED * BULLET_LIFE    # 一发炮弹一辈子最多飞的距离
FULL_TRACE = BULLET_RANGE + 80.0             # 全寿命只用于开火纪律，不做预测
AIM_MAX_TIME = 3.5                           # 只把 3.5s 内能命中的解当射击机会
AIM_RANGE = BULLET_SPEED * AIM_MAX_TIME + 120.0
SCAN_RANGE = min(AIM_RANGE, 820.0)           # 主动借墙瞄准的推演距离
THREAT_HORIZON = 0.9                         # 每帧威胁评估时域（真实弹位置/速度）
FIRE_CHECK_TIME = 0.9                        # 开火自伤检查时域
SCAN_ANGLES = 120                            # 借墙冷枪的角度采样数（3° 一档）
SCAN_BUDGET = 6                              # 每帧最多推演的射线数
SCAN_BUDGET_CACHED = 3                       # 已有候选解时只做少量刷新
# 压住自己的在飞弹数量：弹夹 5 发全打出去只会给自己制造回旋弹
OWN_CAP_FFA = 2
OWN_CAP_DUEL = 2
STANDOFF = 260.0
THREAT_OWN = True                 # 自己的回旋弹也参与威胁评估


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= TAU
    while a < -math.pi:
        a += TAU
    return a


# ---------------------------------------------------------------- 弹道推演
def _trace(walls, x, y, dx, dy, max_dist, max_bounces=MAX_BOUNCES):
    """模拟引擎的圆弹碰撞并推演折线，返回 [(sx,sy,dx,dy,length), ...]。

    walls 的元素是 (膨胀AABB..., 原始矩形...) 8 元组：先用膨胀 AABB 快
    速求交，再用「到原始矩形的最近点」还原真实接触法线（直边是轴对齐，
    转角是斜的），并按半径把圆心推到表面。这样比轴对齐反射更接近引擎的
    circle_rect_contact；但多次反弹后仍会受离散步长影响，所以只用于短
    时域判定和瞄准，不承诺 8 秒精确。
    """
    segs = []
    bounces = 0
    rb = BULLET_RADIUS
    while max_dist > 1.0:
        best = max_dist
        hx = hy = None
        bw = None
        for w in walls:
            l, t, r, b = w[0], w[1], w[2], w[3]
            if dx > 1e-9:
                tx0 = (l - x) / dx
                tx1 = (r - x) / dx
            elif dx < -1e-9:
                tx0 = (r - x) / dx
                tx1 = (l - x) / dx
            else:
                if x < l or x > r:
                    continue
                tx0 = -1e18
                tx1 = 1e18
            if dy > 1e-9:
                ty0 = (t - y) / dy
                ty1 = (b - y) / dy
            elif dy < -1e-9:
                ty0 = (b - y) / dy
                ty1 = (t - y) / dy
            else:
                if y < t or y > b:
                    continue
                ty0 = -1e18
                ty1 = 1e18
            tmin = tx0 if tx0 > ty0 else ty0
            tmax = tx1 if tx1 < ty1 else ty1
            if tmin > tmax or tmin <= 1e-5 or tmin >= best:
                continue
            best = tmin
            hx = x + dx * tmin
            hy = y + dy * tmin
            bw = w
        if hx is None:
            segs.append((x, y, dx, dy, max_dist))
            break
        segs.append((x, y, dx, dy, best))
        if bounces >= max_bounces:
            break
        # 真实接触法线：原始矩形上的最近点
        rl, rt, rr, rbb = bw[4], bw[5], bw[6], bw[7]
        cx = rl if hx < rl else (rr if hx > rr else hx)
        cy = rt if hy < rt else (rbb if hy > rbb else hy)
        nx = hx - cx
        ny = hy - cy
        d = math.hypot(nx, ny)
        if d > 1e-6:
            nx /= d
            ny /= d
        else:
            # 圆心落在矩形内（极少见）：沿入射反方向推
            nx = -dx
            ny = -dy
            d = 0.0
        push = (rb - d) + 0.02
        hx += nx * push
        hy += ny * push
        bounces += 1
        x, y = hx, hy
        dot = dx * nx + dy * ny
        if dot < 0.0:
            dx -= 2.0 * dot * nx
            dy -= 2.0 * dot * ny
            ln = math.hypot(dx, dy)
            if ln < 1e-9:
                break
            dx /= ln
            dy /= ln
        max_dist -= best
    return segs


def _seg_hit(seg, ex, ey, evx, evy, hit_r, t0=0.0):
    """子弹沿线段匀速、目标也匀速时，首次进入命中圈的弧长 s。

    t0 是线段起点的绝对时刻，目标位置会按 ev * t0 推进后再求交。
    """
    x, y, dx, dy, length = seg
    ax = x - (ex + evx * t0)
    ay = y - (ey + evy * t0)
    bx = dx - evx / BULLET_V
    by = dy - evy / BULLET_V
    a = bx * bx + by * by
    c = ax * ax + ay * ay - hit_r * hit_r
    if c <= 0.0:
        return 0.0, 0.0
    if a < 1e-12:
        return None
    b = 2.0 * (ax * bx + ay * by)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    s = (-b - sq) / (2.0 * a)
    if s < 0.0:
        s = (-b + sq) / (2.0 * a)
    if s < 0.0 or s > length:
        return None
    return s, 0.0


def _point_at(segs, s):
    """沿推演折线走弧长 s，返回 (x, y, seg_index, seg_offset, seg_time_offset)。"""
    t = 0.0
    for i, seg in enumerate(segs):
        length = seg[4]
        if s <= length:
            return (seg[0] + seg[2] * s, seg[1] + seg[3] * s, i, s, t)
        s -= length
        t += length / BULLET_V
    return None


class _MazeCache:
    __slots__ = ("walls", "raw")

    def __init__(self, maze):
        self.raw = maze
        # (膨胀后的 AABB, 原始矩形)：用于快速求交 + 还原真实接触法线
        self.walls = [
            (w.left - BULLET_RADIUS, w.top - BULLET_RADIUS,
             w.right + BULLET_RADIUS, w.bottom + BULLET_RADIUS,
             w.left, w.top, w.right, w.bottom)
            for w in maze.walls
        ]


def _point_blocked(cache, x, y, margin=1.0):
    r = BULLET_RADIUS + margin
    for w in cache.walls:
        if w[4] - r <= x <= w[6] + r and w[5] - r <= y <= w[7] + r:
            return True
    return False


class _TankState:
    """每辆坦克一份、跨帧保留的决策状态（换回合时重置）。"""

    __slots__ = (
        "round_no", "maze", "cache", "scan_i", "scan_angles", "bounce_sol",
        "path", "path_goal", "path_timer", "last_pos", "stuck",
        "reverse_timer", "dodge_timer", "dodge_heading", "solution_age",
        "bullet_tracks", "prev_inp",
    )

    def __init__(self):
        self.round_no = -1
        self.maze = None
        self.cache = None
        self.scan_i = 0
        self.scan_angles = [i * TAU / SCAN_ANGLES for i in range(SCAN_ANGLES)]
        self.bounce_sol = None
        self.path = None
        self.path_goal = None
        self.path_timer = 0.0
        self.last_pos = None
        self.stuck = 0.0
        self.reverse_timer = 0.0
        self.dodge_timer = 0.0
        self.dodge_heading = None
        self.solution_age = 0.0
        self.bullet_tracks = {}
        self.prev_inp = InputState()


class AdvancedBotAgent(Agent):
    """基于弹道推演与距离控制的进阶 AI。"""

    _STATE_ATTR = "_advanced_ai_state"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.states = {}   # 兜底：万一坦克对象不允许写属性

    # ------------------------------------------------------------ 主入口
    def act(self, match, tank, dt: float) -> InputState:
        out = self._act(match, tank, dt)
        st = getattr(tank, self._STATE_ATTR, None)
        if st is not None:
            st.prev_inp = out
        return out

    def _act(self, match, tank, dt: float) -> InputState:
        st = getattr(tank, self._STATE_ATTR, None)
        if st is None:
            st = self.states.get(id(tank))
            if st is None:
                st = _TankState()
                try:
                    setattr(tank, self._STATE_ATTR, st)
                except Exception:
                    self.states[id(tank)] = st
        if not tank.alive:
            return InputState()
        if st.round_no != match.round_no or st.maze is not match.maze:
            self._reset_round(st, match)

        maze = match.maze
        if match.phase == "settle":
            return self._settle_act(match, tank, st, dt)

        enemies = [o for o in match.tanks if o.alive and o is not tank]
        if not enemies:
            return InputState()

        inp = InputState()
        target = self._choose_target(match, tank, enemies)
        los = maze.line_clear(tank.pos, target.pos)

        # 1) 威胁检测：敌方在飞炮弹是否会命中自己 → 横向闪避。
        #    注定来不及的近距离弹不闪，直接对枪抢时间；正在闪避时不重复改向。
        threat = self._threat(match, tank, st)
        if threat is not None and threat[2] > 0.2 and st.dodge_timer <= 0.0:
            self._start_dodge(match, tank, st, threat)
        if st.dodge_timer > 0.0 and st.dodge_heading is not None:
            st.dodge_timer -= dt
            self._steer(inp, tank, st.dodge_heading, 0.05)
            if abs(wrap_angle(st.dodge_heading - tank.angle)) < 0.4:
                if self._ahead_clear(maze, tank, tank.angle, 42.0):
                    inp.up = True
            return inp

        # 2) 射击解：有视线用带提前量的直射，无视线找借墙角度
        direct = self._direct_aim(tank, target) if los else None
        bounce = None
        if not los:
            bounce = self._scan_bounce(maze, tank, st, enemies)
            if bounce is not None:
                st.bounce_sol = bounce
                st.solution_age = 0.0
            elif st.bounce_sol is not None:
                st.solution_age += dt
                b_enemy = st.bounce_sol[1]
                if st.solution_age > 0.8 or not b_enemy.alive:
                    st.bounce_sol = None
            if bounce is None and st.bounce_sol is not None:
                bounce = st.bounce_sol
        else:
            st.bounce_sol = None

        solution = direct if direct is not None else bounce

        # 3) 有解：转向 / 走位 / 校验后开火
        if solution is not None:
            aim, aim_enemy = solution
            self._steer(inp, tank, aim, 0.025)
            self._combat_move(inp, maze, tank, aim_enemy)
            # Tank.update 会先按本帧输入转向再开火，校验必须用转向后的炮口角
            turn = (1 if inp.right else 0) - (1 if inp.left else 0)
            heading = tank.angle + turn * TURN_SPEED * dt
            if abs(wrap_angle(aim - heading)) < 0.075:
                pos_after, speed_after = self._predict_post_update(
                    match, tank, inp, heading, dt)
                if self._try_fire(match, tank, st, enemies, heading,
                                  pos_after, speed_after, inp):
                    inp.fire = True
            return inp

        # 4) 无解：沿 BFS 路径逼近；被卡住就倒车脱困
        if st.reverse_timer > 0.0:
            st.reverse_timer -= dt
            inp.down = True
            return inp
        nav = self._nav_dir(maze, tank, st, target, dt)
        if nav is None:
            return inp
        self._steer(inp, tank, nav, 0.02)
        if self._ahead_clear(maze, tank, tank.angle, 40.0):
            inp.up = True
        self._check_stuck(tank, st, dt)
        return inp

    # ------------------------------------------------------------ 每回合初始化
    def _reset_round(self, st: _TankState, match) -> None:
        st.round_no = match.round_no
        st.maze = match.maze
        st.cache = _MazeCache(match.maze)
        st.scan_i = 0
        st.bounce_sol = None
        st.path = None
        st.path_goal = None
        st.path_timer = 0.0
        st.last_pos = None
        st.stuck = 0.0
        st.reverse_timer = 0.0
        st.dodge_timer = 0.0
        st.dodge_heading = None
        st.solution_age = 0.0
        st.bullet_tracks = {}

    # ------------------------------------------------------------ 工具
    def _choose_target(self, match, tank, enemies):
        """距离优先；装填/在飞弹/比分只做很轻的平手裁决，避免为了强杀乱冲。"""
        def score(o):
            db = (o.pos - tank.pos).length_squared()
            if o.velocity.length_squared() > 1.0:
                db += 40.0
            # 以下信息都读：对方冷却、在飞弹数、比分（权重很小，只打平手）
            db += 0.02 if o.cooldown > 0.12 else 0.0
            inflight = 0
            for b in match.bullets:
                if b.owner is o and not b.dead:
                    inflight += 1
            db += 0.05 * inflight - 0.02 * o.score
            return db
        return min(enemies, key=score)

    def _ahead_clear(self, maze, tank, heading, dist):
        f = (math.cos(heading), math.sin(heading))
        a = (tank.pos.x + f[0] * (TANK_RADIUS + 2.0),
             tank.pos.y + f[1] * (TANK_RADIUS + 2.0))
        b = (tank.pos.x + f[0] * dist, tank.pos.y + f[1] * dist)
        return maze.line_clear(a, b)

    def _steer(self, inp, tank, desired, tol):
        d = wrap_angle(desired - tank.angle)
        if d > tol:
            inp.right = True
        elif d < -tol:
            inp.left = True

    # ------------------------------------------------------------ 瞄准与开火
    def _direct_aim(self, tank, enemy):
        """视线可达时，求带速度预判的炮口角度。"""
        ex, ey = enemy.pos.x, enemy.pos.y
        evx, evy = enemy.velocity.x, enemy.velocity.y
        px, py = tank.pos.x, tank.pos.y
        ang = math.atan2(ey - py, ex - px)
        # 迭代：提前量 = 子弹飞行时间 + 自己转到位的时间
        t = 0.0
        for _ in range(4):
            sx = px + math.cos(ang) * SPAWN_DIST
            sy = py + math.sin(ang) * SPAWN_DIST
            flight = math.hypot(ex + evx * t - sx, ey + evy * t - sy) / BULLET_V
            ang = math.atan2(ey + evy * flight - sy, ex + evx * flight - sx)
            turn_t = abs(wrap_angle(ang - tank.angle)) / TURN_SPEED
            t = flight + turn_t
        return ang, enemy

    def _scan_bounce(self, maze, tank, st, enemies):
        """没有视线时逐帧轮询若干炮口角度，找能借墙命中的解。"""
        if st.cache is None:
            st.cache = _MazeCache(maze)
        walls = st.cache.walls
        best = None
        budget = SCAN_BUDGET_CACHED if st.bounce_sol is not None else SCAN_BUDGET
        n = len(st.scan_angles)
        px, py = tank.pos.x, tank.pos.y
        for _ in range(budget):
            ang = st.scan_angles[st.scan_i]
            st.scan_i = (st.scan_i + 1) % n
            ca, sa = math.cos(ang), math.sin(ang)
            sx = px + ca * SPAWN_DIST
            sy = py + sa * SPAWN_DIST
            if _point_blocked(st.cache, sx, sy):
                continue
            segs = _trace(walls, sx, sy, ca, sa, SCAN_RANGE)
            cand = self._hits_from_segs(segs, enemies, AIM_MAX_TIME)
            if cand is not None:
                t_hit, enemy, seg_i = cand
                score = t_hit + seg_i * 0.22
                if best is None or score < best[0]:
                    best = (score, ang, enemy)
        if best is not None:
            return best[1], best[2]
        return None

    def _hits_from_segs(self, segs, enemies, max_time=AIM_MAX_TIME, hit_r=HIT_R - 1.0):
        """沿推演出的折线找最早命中的敌人（目标按当前速度外推）。"""
        t0 = 0.0
        for seg_i, seg in enumerate(segs):
            for enemy in enemies:
                if not enemy.alive:
                    continue
                ev = enemy.velocity
                hit = _seg_hit(seg, enemy.pos.x, enemy.pos.y, ev.x, ev.y,
                               hit_r, t0)
                if hit is not None:
                    t_hit = t0 + hit[0] / BULLET_V
                    if t_hit <= max_time:
                        return t_hit, enemy, seg_i
            t0 += seg[4] / BULLET_V
        return None

    def _predict_post_update(self, match, tank, inp, heading, dt):
        """复现 Tank.update 本帧的移动，得到真正开火时的车体位置与速度。

        Tank.update 的顺序是：先转向、再加速、再位移、再推出墙体，最后 try_fire。
        开火校验必须用这个位置，否则贴墙时几像素的偏差会让弹道完全不同。
        """
        target_speed = 0.0
        if inp.up:
            target_speed = TANK_SPEED
        elif inp.down:
            target_speed = -TANK_REVERSE_SPEED
        speed = tank.speed + (target_speed - tank.speed) * min(1.0, ACCEL * dt)
        if target_speed == 0.0 and abs(speed) < 2.0:
            speed = 0.0
        pos = tank.pos + pygame.Vector2(math.cos(heading), math.sin(heading)) * (speed * dt)
        resolve_circle(pos, TANK_RADIUS, match.maze.walls)
        return pos, speed

    def _try_fire(self, match, tank, st, enemies, heading, pos_after, speed_after, inp):
        """开火前校验：短时域精确弹道（0.8~1.25s）确认命中且不自伤。"""
        if tank.cooldown > 0.0:
            return False
        own_live = 0
        for b in match.bullets:
            if b.owner is tank and not b.dead:
                own_live += 1
        alive_tanks = 0
        for t in match.tanks:
            if t.alive:
                alive_tanks += 1
        cap = OWN_CAP_DUEL if alive_tanks <= 2 else OWN_CAP_FFA
        if own_live >= min(cap, MAX_BULLETS):
            return False
        fx = math.cos(heading)
        fy = math.sin(heading)
        sx = pos_after.x + fx * SPAWN_DIST
        sy = pos_after.y + fy * SPAWN_DIST
        # game.try_fire 现在炮口被堵就哑火返回 None，这里必须先对齐
        if match.maze.circle_blocked(pygame.Vector2(sx, sy), BULLET_RADIUS + 1.0):
            return False
        # 解析弹道粗判：找当前朝向有没有机会，直射/借墙分开处理
        segs = _trace(st.cache.walls, sx, sy, fx, fy, SCAN_RANGE)
        cand = self._hits_from_segs(segs, enemies, AIM_MAX_TIME, HIT_R - 3.0)
        if cand is None:
            return False
        t_est, enemy, seg_i = cand
        # 贴脸墙的第一段反弹几乎必然回到自己：不打
        if segs[0][4] < 20.0 and segs[0][4] < t_est * BULLET_V:
            return False
        espeed = enemy.velocity.length()
        dist = (enemy.pos - pos_after).length()
        px, py = pos_after.x, pos_after.y
        tvx = fx * speed_after
        tvy = fy * speed_after
        future = self._future_points(tank, inp, heading, speed_after, 1.0)
        if seg_i == 0:
            # 直射：解析直线足够准，长距离也允许（对 base:hard 的 270px 对枪）
            if alive_tanks <= 2:
                if espeed > 90.0 or t_est > 3.2:
                    return False
            elif (espeed > 30.0 and t_est > 1.0 and dist > 220.0) or t_est > 3.2:
                return False
            if not self._self_safe_analytic(segs, future, px, py, tvx, tvy):
                return False
            return True
        # 借墙弹：用引擎逐步模拟验证（短时域），超过 1.25s 不赌
        if t_est > 1.1 or espeed > 20.0:
            return False
        if own_live >= 1:
            return False              # 自己的弹还在飞时控制补弹
        horizon = min(1.35, t_est + 0.2)
        samples = simulate_bullet(match.maze, (sx, sy), (fx, fy), horizon)
        hit_t, hit_enemy = self._samples_hit(samples, enemies)
        if hit_t is None or hit_t > 1.25:
            return False
        if not self._self_safe_samples(samples, future, px, py, tvx, tvy,
                                       min(1.0, hit_t)):
            return False
        return True

    def _samples_hit(self, samples, enemies):
        """在精确模拟样本里找最早的敌人命中时刻。"""
        for i in range(len(samples) - 1):
            t0, x0, y0, vx0, vy0, _ = samples[i]
            t1, x1, y1, _, _, _ = samples[i + 1]
            ddx, ddy = x1 - x0, y1 - y0
            length = math.hypot(ddx, ddy)
            if length < 1e-9:
                continue
            seg = (x0, y0, ddx / length, ddy / length, length)
            best = None
            for enemy in enemies:
                if not enemy.alive:
                    continue
                ev = enemy.velocity
                hit = _seg_hit(seg, enemy.pos.x, enemy.pos.y, ev.x, ev.y,
                               HIT_R - 3.0, t0)
                if hit is not None:
                    ht = t0 + hit[0] / BULLET_V
                    if best is None or ht < best:
                        best = ht
            if best is not None:
                return best, None
        return None, None

    @staticmethod
    def _sample_pos(samples, t):
        """线性插值取 t 时刻的弹道位置。"""
        if not samples:
            return None
        if t <= samples[0][0]:
            return samples[0][1], samples[0][2]
        if t >= samples[-1][0]:
            return samples[-1][1], samples[-1][2]
        lo, hi = 0, len(samples) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if samples[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, x0, y0 = samples[lo][0], samples[lo][1], samples[lo][2]
        t1, x1, y1 = samples[hi][0], samples[hi][1], samples[hi][2]
        if t1 <= t0:
            return x0, y0
        k = (t - t0) / (t1 - t0)
        return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k

    def _self_safe_analytic(self, segs, future, px, py, tvx, tvy):
        """解析弹道 vs 未来车体轨迹（开火后 1s 内）。"""
        margin = HIT_R + 13.0
        for ft, cx, cy in future:
            bp = _point_at(segs, ft * BULLET_V)
            if bp is None:
                break
            cand = ((cx, cy), (px + tvx * ft, py + tvy * ft), (px, py))
            for qx, qy in cand:
                ddx = bp[0] - qx
                ddy = bp[1] - qy
                if ddx * ddx + ddy * ddy < margin * margin and ft > 0.071:
                    return False
        return True

    def _self_safe_samples(self, samples, future, px, py, tvx, tvy, limit_t):
        """精确弹道样本 vs 未来车体轨迹。"""
        margin = HIT_R + 13.0
        for ft, cx, cy in future:
            if ft > limit_t:
                break
            bp = self._sample_pos(samples, ft)
            if bp is None:
                break
            cand = ((cx, cy), (px + tvx * ft, py + tvy * ft), (px, py))
            for qx, qy in cand:
                ddx = bp[0] - qx
                ddy = bp[1] - qy
                if ddx * ddx + ddy * ddy < margin * margin and ft > 0.071:
                    return False
        return True

    def _future_points(self, tank, inp, heading, speed_after, horizon):
        """按本帧输入继续走 horizon 秒的近似车体轨迹（每 1/30s 一个点）。"""
        turn = (1 if inp.right else 0) - (1 if inp.left else 0)
        if inp.up:
            target = TANK_SPEED
        elif inp.down:
            target = -TANK_REVERSE_SPEED
        else:
            target = 0.0
        angle = heading
        speed = speed_after
        x, y = tank.pos.x, tank.pos.y
        step = 1.0 / 30.0
        pts = [(0.0, x, y)]
        n = int(horizon / step)
        for i in range(1, n + 1):
            angle += turn * TURN_SPEED * step
            speed += (target - speed) * min(1.0, ACCEL * step)
            if target == 0.0 and abs(speed) < 2.0:
                speed = 0.0
            x += math.cos(angle) * speed * step
            y += math.sin(angle) * speed * step
            pts.append((i * step, x, y))
        return pts

    # ------------------------------------------------------------ 威胁规避
    def _clear_dist(self, st, tank, heading, max_dist):
        """朝 heading 方向到第一堵墙的大致距离，用于挑选闪避方向。"""
        ca, sa = math.cos(heading), math.sin(heading)
        sx = tank.pos.x + ca * (TANK_RADIUS + 1.0)
        sy = tank.pos.y + sa * (TANK_RADIUS + 1.0)
        if _point_blocked(st.cache, sx, sy):
            return 0.0
        return _trace(st.cache.walls, sx, sy, ca, sa, max_dist)[0][4]

    def _start_dodge(self, match, tank, st, threat):
        """在「躲开弹道」和「有路可走」之间挑一个最合适的逃逸方向。"""
        tx, ty, timpact = threat
        base = math.atan2(ty, tx)      # 炮弹前进方向；垂直方向横移效果最好
        best_h = None
        best_score = -1.0
        best_clear = -1.0
        for off in (math.pi / 2, -math.pi / 2, math.pi / 3, -math.pi / 3,
                    2 * math.pi / 3, -2 * math.pi / 3, math.pi):
            h = base + off
            clear = self._clear_dist(st, tank, h, 110.0)
            lateral = abs(math.sin(h - base))
            score = min(clear, 90.0) * lateral
            if score > best_score:
                best_score = score
                best_h = h
                best_clear = clear
        if best_score < 3.0:
            # 垂直方向都堵死：沿炮弹前进方向逃，至少能把命交给下一个路口
            h = base
            clear = self._clear_dist(st, tank, h, 110.0)
            if clear > 12.0:
                best_h = h
            elif best_clear < 12.0:
                # 四面楚歌：按相位固定选垂直方向，至少别原地不动
                choose = 1 if math.sin(match.time * 1.7 + tank.slot) > 0 else -1
                best_h = base + choose * math.pi / 2
        st.dodge_heading = best_h
        st.dodge_timer = 0.6

    def _track_samples(self, st, bullet, horizon):
        """精确弹道样本缓存：同一发弹在 0.8s 内复用它上一次的推演。"""
        sp = bullet.vel.length()
        if sp < 1e-6:
            return None, 0
        age = BULLET_LIFE - bullet.life
        ent = st.bullet_tracks.get(bullet)
        if ent is not None:
            samples, born_age, hz = ent
            if hz >= horizon and len(samples) >= 3:
                step = samples[1][0] - samples[0][0]
                if step > 1e-6:
                    idx = int((age - born_age) / step)
                    if 0 <= idx < len(samples) - 2:
                        sx, sy = samples[idx][1], samples[idx][2]
                        if (sx - bullet.pos.x) ** 2 + (sy - bullet.pos.y) ** 2 <= 9.0:
                            return samples, idx
        samples = simulate_bullet(st.cache.raw, (bullet.pos.x, bullet.pos.y),
                                  (bullet.vel.x / sp, bullet.vel.y / sp), horizon)
        st.bullet_tracks[bullet] = (samples, age, horizon)
        return samples, 0

    @staticmethod
    def _interp_pts(pts, t):
        n = len(pts)
        if n == 0:
            return None
        if t <= pts[0][0]:
            return pts[0][1], pts[0][2]
        if t >= pts[-1][0]:
            return pts[-1][1], pts[-1][2]
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pts[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, x0, y0 = pts[lo]
        t1, x1, y1 = pts[hi]
        if t1 <= t0:
            return x0, y0
        k = (t - t0) / (t1 - t0)
        return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k

    def _threat(self, match, tank, st, horizon=THREAT_HORIZON):
        """短时域威胁：精确样本 + 「按本帧输入继续走」的时间对齐轨迹。

        自己的回旋弹也纳入；解析短筛后只对可疑弹跑引擎级模拟。
        """
        if st.cache is None or not match.bullets:
            return None
        if match.round_time > 45.0:
            horizon += 0.2          # 后半回合更保守一点（使用比赛时间信息）
        if len(st.bullet_tracks) > 36:
            st.bullet_tracks = {b: v for b, v in st.bullet_tracks.items()
                                if not b.dead}
        px, py = tank.pos.x, tank.pos.y
        vx = tank.velocity.x
        vy = tank.velocity.y
        fut = self._future_points(tank, st.prev_inp, tank.angle, tank.speed, horizon)
        reach = horizon * BULLET_V + HIT_R + 30.0
        reach2 = reach * reach
        best = None
        for b in match.bullets:
            if b.dead:
                continue
            own = b.owner is tank
            if own and not THREAT_OWN:
                continue
            dbx = b.pos.x - px
            dby = b.pos.y - py
            if b.life < 0.03:
                continue              # 这发弹下一帧就到期，已无威胁
            if dbx * dbx + dby * dby > reach2:
                continue
            sp = b.vel.length()
            if sp < 1e-6:
                continue
            hz = horizon
            # 解析短时域预筛：贵在精确模拟，先用便宜弹道排除
            segs = _trace(st.cache.walls, b.pos.x, b.pos.y,
                          b.vel.x / sp, b.vel.y / sp, hz * BULLET_V + 6.0)
            quick_m = HIT_R + 30.0
            quick_m2 = quick_m * quick_m
            quick = False
            nq = int(hz * 20.0) + 1
            for k in range(nq + 1):
                qt = k / 20.0
                qp = _point_at(segs, qt * BULLET_V)
                if qp is None:
                    break
                fp = self._interp_pts(fut, qt)
                qx1 = px + vx * qt
                qy1 = py + vy * qt
                for qx, qy in ((fp[0], fp[1]), (qx1, qy1), (px, py)):
                    ddx = qp[0] - qx
                    ddy = qp[1] - qy
                    if ddx * ddx + ddy * ddy < quick_m2:
                        quick = True
                        break
                if quick:
                    break
            if not quick:
                continue
            samples, idx = self._track_samples(st, b, hz)
            if samples is None:
                continue
            base_t = samples[idx][0]
            margin = HIT_R + (5.0 if own else 7.0) + min(b.bounces, 6) * 0.2
            for i in range(idx, len(samples) - 1):
                t = samples[i][0] - base_t
                if t > hz:
                    break
                if t < 0.0:
                    continue
                bx, by = samples[i][1], samples[i][2]
                fp = self._interp_pts(fut, t)
                sx = px + vx * t
                sy = py + vy * t
                hit = False
                for qx, qy in ((fp[0], fp[1]), (sx, sy), (px, py)):
                    ddx = bx - qx
                    ddy = by - qy
                    if ddx * ddx + ddy * ddy < margin * margin:
                        hit = True
                        break
                if hit:
                    _, _, _, vbx, vby, _ = samples[i]
                    vl = math.hypot(vbx, vby) or 1.0
                    if best is None or t < best[2]:
                        best = (vbx / vl, vby / vl, t)
                    break
        return best

    def _settle_act(self, match, tank, st, dt):
        """结算阶段：只剩自己时引擎仍会调用 act，只躲流弹、不能开火。"""
        inp = InputState()
        threat = self._threat(match, tank, st, horizon=1.6)
        if threat is not None and st.dodge_timer <= 0.0:
            self._start_dodge(match, tank, st, threat)
        if st.dodge_timer > 0.0 and st.dodge_heading is not None:
            st.dodge_timer -= dt
            self._steer(inp, tank, st.dodge_heading, 0.05)
            if abs(wrap_angle(st.dodge_heading - tank.angle)) < 0.4:
                if self._ahead_clear(match.maze, tank, tank.angle, 42.0):
                    inp.up = True
            return inp
        # 没有即将命中的弹：原地等待。乱走更容易自己走进回旋弹道。
        return inp

    # ------------------------------------------------------------ 走位
    def _combat_move(self, inp, maze, tank, enemy):
        """对枪走位：远则压近，中距离面朝对手倒车，退路被堵则前压。"""
        dist = (enemy.pos - tank.pos).length()
        if dist > STANDOFF + 120.0:
            if self._ahead_clear(maze, tank, tank.angle, 46.0):
                inp.up = True
            return
        if self._ahead_clear(maze, tank, tank.angle + math.pi, 62.0):
            inp.down = True
        elif self._ahead_clear(maze, tank, tank.angle, 46.0):
            inp.up = True

    def _check_stuck(self, tank, st, dt):
        """一段时间内几乎没有位移就倒车脱困。"""
        if st.last_pos is None:
            st.last_pos = tank.pos.copy()
            return
        if (tank.pos - st.last_pos).length() < 1.0:
            st.stuck += dt
        else:
            st.stuck = max(0.0, st.stuck - dt * 2.0)
        st.last_pos = tank.pos.copy()
        if st.stuck > 0.5:
            st.stuck = 0.0
            st.reverse_timer = 0.5
            st.path_timer = 0.0

    # ------------------------------------------------------------ 寻路
    def _nav_dir(self, maze, tank, st, target, dt):
        cell = maze.cell_at(tank.pos)
        goal = maze.cell_at(target.pos)
        st.path_timer -= dt
        if (st.path is None or st.path_goal != goal or st.path_timer <= 0.0
                or st.path[0] != cell):
            st.path = maze.path(cell, goal) or [cell]
            st.path_goal = goal
            st.path_timer = 0.4
        path = st.path
        if len(path) > 1:
            b = maze.cell_center(path[1])
            d = b - tank.pos
            if d.length_squared() > 9.0:
                return math.atan2(d.y, d.x)
            a = maze.cell_center(path[1])
            return math.atan2(b.y - a.y, b.x - a.x)
        d = target.pos - tank.pos
        if d.length_squared() > 4.0:
            return math.atan2(d.y, d.x)
        return None
