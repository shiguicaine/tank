"""经典坦克动荡式场地：薄墙迷宫 + 宽走廊。

用 DFS 生成一张连通迷宫，再随机打通一些墙形成环路和 2x2 小房间，
四角出生点各额外开一个口子，保证不会一出生就被堵死。
"""

from __future__ import annotations

import math
import random
from collections import deque

import pygame

from .config import (
    ARENA,
    BORDER_THICK,
    TARGET_CELL,
    WALL_THICK,
)


class Maze:
    def __init__(
        self,
        arena: pygame.Rect,
        inner: pygame.Rect,
        walls: list[pygame.Rect],
        spawns: list[pygame.Vector2],
        cols: int,
        rows: int,
        cell_w: float,
        cell_h: float,
        east: list[list[bool]],
        south: list[list[bool]],
    ) -> None:
        self.arena = arena
        self.inner = inner
        self.walls = walls
        self.spawns = spawns
        self.cols = cols
        self.rows = rows
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.east = east    # east[r][c]   (c, r) 与 (c+1, r) 通
        self.south = south  # south[r][c]  (c, r) 与 (c, r+1) 通

    # ------------------------------------------------------------ 查询
    def cell_at(self, pos) -> tuple[int, int]:
        c = int((pos[0] - self.inner.x) // self.cell_w)
        r = int((pos[1] - self.inner.y) // self.cell_h)
        return max(0, min(self.cols - 1, c)), max(0, min(self.rows - 1, r))

    def cell_center(self, cell: tuple[int, int]) -> pygame.Vector2:
        c, r = cell
        return pygame.Vector2(
            self.inner.x + (c + 0.5) * self.cell_w,
            self.inner.y + (r + 0.5) * self.cell_h,
        )

    def neighbors(self, cell: tuple[int, int]):
        c, r = cell
        out = []
        if c + 1 < self.cols and self.east[r][c]:
            out.append((c + 1, r))
        if c > 0 and self.east[r][c - 1]:
            out.append((c - 1, r))
        if r + 1 < self.rows and self.south[r][c]:
            out.append((c, r + 1))
        if r > 0 and self.south[r - 1][c]:
            out.append((c, r - 1))
        return out

    def path(self, start: tuple[int, int], goal: tuple[int, int]):
        """网格 BFS，返回格子序列（含起点终点），不可达返回 None。"""
        if start == goal:
            return [start]
        prev = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for nxt in self.neighbors(cell):
                if nxt in prev:
                    continue
                prev[nxt] = cell
                if nxt == goal:
                    out = [nxt]
                    while prev[out[-1]] is not None:
                        out.append(prev[out[-1]])
                    out.reverse()
                    return out
                queue.append(nxt)
        return None

    # ------------------------------------------------------------ 碰撞
    def line_clear(self, a, b) -> bool:
        for wall in self.walls:
            if wall.clipline(a, b):
                return False
        return True

    def circle_blocked(self, pos: pygame.Vector2, radius: float) -> bool:
        for wall in self.walls:
            cx = min(max(pos.x, wall.left), wall.right)
            cy = min(max(pos.y, wall.top), wall.bottom)
            dx, dy = pos.x - cx, pos.y - cy
            if dx * dx + dy * dy < radius * radius:
                return True
        return False


def _border(arena: pygame.Rect) -> list[pygame.Rect]:
    t = BORDER_THICK
    return [
        pygame.Rect(arena.x, arena.y, arena.w, t),
        pygame.Rect(arena.x, arena.bottom - t, arena.w, t),
        pygame.Rect(arena.x, arena.y, t, arena.h),
        pygame.Rect(arena.right - t, arena.y, t, arena.h),
    ]


def _carve(east, south, cols, rows, rng: random.Random) -> None:
    visited = [[False] * cols for _ in range(rows)]
    visited[0][0] = True
    stack = [(0, 0)]
    while stack:
        c, r = stack[-1]
        options = []
        if c > 0 and not visited[r][c - 1]:
            options.append((c - 1, r))
        if c + 1 < cols and not visited[r][c + 1]:
            options.append((c + 1, r))
        if r > 0 and not visited[r - 1][c]:
            options.append((c, r - 1))
        if r + 1 < rows and not visited[r + 1][c]:
            options.append((c, r + 1))
        if not options:
            stack.pop()
            continue
        nc, nr = rng.choice(options)
        if nc == c + 1:
            east[r][c] = True
        elif nc == c - 1:
            east[r][nc] = True
        elif nr == r + 1:
            south[r][c] = True
        else:
            south[nr][c] = True
        visited[nr][nc] = True
        stack.append((nc, nr))


def _open_edge(east, south, cols, rows, rng, cell) -> None:
    c, r = cell
    options = []
    if c > 0:
        options.append(("w", c - 1, r))
    if c + 1 < cols:
        options.append(("e", c, r))
    if r > 0:
        options.append(("n", c, r - 1))
    if r + 1 < rows:
        options.append(("s", c, r))
    if not options:
        return
    kind, a, b = rng.choice(options)
    if kind == "e":
        east[r][c] = True
    elif kind == "w":
        east[r][c - 1] = True
    elif kind == "s":
        south[r][c] = True
    else:
        south[r - 1][c] = True


def _build_walls(arena: pygame.Rect, inner: pygame.Rect, cols: int, rows: int,
                 cw: float, ch: float, east, south) -> list[pygame.Rect]:
    walls = _border(arena)
    t = WALL_THICK
    half = t / 2.0

    # 竖墙：c = 1..cols-1，按连续段合并
    for c in range(1, cols):
        r = 0
        while r < rows:
            if east[r][c - 1]:
                r += 1
                continue
            start = r
            while r < rows and not east[r][c - 1]:
                r += 1
            x = inner.x + c * cw
            y0 = inner.y + start * ch
            y1 = inner.y + r * ch
            walls.append(pygame.Rect(round(x - half), round(y0 - half),
                                     t, round(y1 - y0 + t)))

    # 横墙：r = 1..rows-1
    for r in range(1, rows):
        c = 0
        while c < cols:
            if south[r - 1][c]:
                c += 1
                continue
            start = c
            while c < cols and not south[r - 1][c]:
                c += 1
            y = inner.y + r * ch
            x0 = inner.x + start * cw
            x1 = inner.x + c * cw
            walls.append(pygame.Rect(round(x0 - half), round(y - half),
                                     round(x1 - x0 + t), t))
    return walls


def _spawn_angle(maze: Maze, cell, arena: pygame.Rect) -> float:
    """出生时朝向“离场地中心最近的那个可走方向”。"""
    center = maze.cell_center(cell)
    toward = pygame.Vector2(arena.center) - center
    best_angle = math.atan2(toward.y, toward.x) if toward.length() > 0 else 0.0
    neighbors = maze.neighbors(cell)
    if not neighbors:
        return best_angle
    best = max(
        neighbors,
        key=lambda n: (maze.cell_center(n) - center).normalize().dot(toward.normalize())
        if toward.length() > 0 else 0.0,
    )
    delta = maze.cell_center(best) - center
    if delta.length() > 0:
        return math.atan2(delta.y, delta.x)
    return best_angle


def generate(rng: random.Random, arena: pygame.Rect = ARENA,
             cols: int | None = None, rows: int | None = None,
             loop: float = 0.18, rooms: tuple[int, int] = (2, 4)) -> Maze:
    inner = arena.inflate(-2 * BORDER_THICK, -2 * BORDER_THICK)
    if cols is None:
        cols = max(9, round(inner.w / TARGET_CELL))
    if rows is None:
        rows = max(6, round(inner.h / TARGET_CELL))
    cw = inner.w / cols
    ch = inner.h / rows

    east = [[False] * (cols - 1) for _ in range(rows)]
    south = [[False] * cols for _ in range(rows - 1)]

    _carve(east, south, cols, rows, rng)

    # 打通一部分墙，制造环路，避免全是死胡同
    for r in range(rows):
        for c in range(cols - 1):
            if not east[r][c] and rng.random() < loop:
                east[r][c] = True
    for r in range(rows - 1):
        for c in range(cols):
            if not south[r][c] and rng.random() < loop:
                south[r][c] = True

    # 几个 2x2 小房间，给弹墙留空间
    for _ in range(rng.randint(*rooms)):
        c = rng.randint(0, max(0, cols - 2))
        r = rng.randint(0, max(0, rows - 2))
        east[r][c] = True
        south[r][c] = True
        east[r + 1][c] = True
        south[r][c + 1] = True

    maze = Maze(arena, inner, [], [], cols, rows, cw, ch, east, south)

    corners = [(0, 0), (cols - 1, 0), (cols - 1, rows - 1), (0, rows - 1)]
    for cell in corners:
        _open_edge(east, south, cols, rows, rng, cell)

    maze.spawns = [maze.cell_center(cell) for cell in corners]
    maze.walls = _build_walls(arena, inner, cols, rows, cw, ch, east, south)
    maze.spawn_angles = [_spawn_angle(maze, cell, arena) for cell in corners]
    return maze
