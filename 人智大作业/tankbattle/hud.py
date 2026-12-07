"""画面绘制：背景、迷宫、HUD、菜单与各种覆盖层。"""

from __future__ import annotations

import math

import pygame

from .config import (
    ACCENT,
    ARENA,
    BG_BOTTOM,
    BG_TOP,
    DANGER,
    FLOOR,
    FLOOR_LINE,
    HEIGHT,
    HUD_BG,
    HUD_H,
    HUD_LINE,
    KEY_HINTS,
    TEXT,
    TEXT_DIM,
    TEXT_FAINT,
    VERSION,
    SHADOW,
    WALL,
    WALL_EDGE,
    WALL_TOP,
    WHITE,
    WIDTH,
    mix,
    shade,
)
from .opponents import bot_profiles_for, get_opponent
from .fonts import Fonts, draw_text

_glow_cache: dict[tuple, pygame.Surface] = {}


def soft_text(fonts: Fonts, text: str, size: int, color, alpha: int) -> pygame.Surface:
    """缩小平滑再放大，得到一层廉价辉光。"""
    key = (text, size, tuple(color))
    base = _glow_cache.get(key)
    if base is None:
        base = fonts.render(text, size, color, bold=True)
        small = pygame.transform.smoothscale(
            base, (max(1, int(base.get_width() * 0.3)), max(1, int(base.get_height() * 0.3)))
        )
        base = pygame.transform.smoothscale(small, base.get_size())
        _glow_cache[key] = base
    out = base.copy()
    out.set_alpha(alpha)
    return out


def build_background() -> pygame.Surface:
    surf = pygame.Surface((WIDTH, HEIGHT))
    for y in range(HEIGHT):
        t = y / (HEIGHT - 1)
        pygame.draw.line(surf, mix(BG_TOP, BG_BOTTOM, t), (0, y), (WIDTH, y))
    vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for i in range(6):
        alpha = 5 - i // 2
        pygame.draw.rect(
            vignette, (0, 0, 0, max(1, alpha)),
            (i * 18, i * 12, WIDTH - i * 36, HEIGHT - i * 24), 18,
        )
    surf.blit(vignette, (0, 0))
    return surf


def blur_surface(surface: pygame.Surface, factor: float = 0.22) -> pygame.Surface:
    """缩小再放大，做一层廉价模糊，用于菜单背景。"""
    small = pygame.transform.smoothscale(
        surface,
        (max(1, int(surface.get_width() * factor)), max(1, int(surface.get_height() * factor))),
    )
    return pygame.transform.smoothscale(small, surface.get_size())


def build_world(maze) -> pygame.Surface:
    """静态场地层：地板 + 网格线 + 薄墙（透明背景，便于震屏位移）。"""
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    inner = maze.inner

    pygame.draw.rect(surf, FLOOR, ARENA)
    for c in range(maze.cols + 1):
        x = round(inner.x + c * maze.cell_w)
        pygame.draw.line(surf, FLOOR_LINE, (x, inner.top), (x, inner.bottom))
    for r in range(maze.rows + 1):
        y = round(inner.y + r * maze.cell_h)
        pygame.draw.line(surf, FLOOR_LINE, (inner.left, y), (inner.right, y))

    border = maze.walls[:4]
    walls = maze.walls[4:]

    # 墙投影
    for wall in walls:
        pygame.draw.rect(surf, SHADOW, wall.move(2, 4), border_radius=4)
    # 墙体
    for wall in walls:
        pygame.draw.rect(surf, WALL, wall, border_radius=3)
        if wall.w >= wall.h:
            pygame.draw.line(surf, WALL_TOP, (wall.left + 3, wall.top + 1),
                             (wall.right - 3, wall.top + 1), 1)
        else:
            pygame.draw.line(surf, WALL_TOP, (wall.left + 1, wall.top + 3),
                             (wall.left + 1, wall.bottom - 3), 1)

    # 外框
    for wall in border:
        pygame.draw.rect(surf, WALL, wall)
    pygame.draw.rect(surf, WALL_EDGE, ARENA, 1)
    return surf


def draw_hud(surface: pygame.Surface, fonts: Fonts, match, muted: bool = False) -> None:
    pygame.draw.rect(surface, HUD_BG, (0, 0, WIDTH, HUD_H))
    pygame.draw.line(surface, HUD_LINE, (0, HUD_H - 1), (WIDTH, HUD_H - 1))

    chip_w, chip_h = 132, 42
    x = 22
    for tank in match.tanks:
        dead = not tank.alive and match.phase in ("countdown", "live", "settle", "round_over")
        color = shade(tank.color, -0.35) if dead else tank.color
        rect = pygame.Rect(x, 10, chip_w, chip_h)
        pygame.draw.rect(surface, WHITE, rect, border_radius=8)
        pygame.draw.rect(surface, HUD_LINE, rect, 1, border_radius=8)
        pygame.draw.rect(surface, color, (rect.x + 1, rect.y + 7, 4, chip_h - 14), border_radius=2)
        draw_text(surface, fonts, tank.name, 16, color,
                  topleft=(rect.x + 15, rect.y + 5), bold=True)
        sub = (tank.ai_label or "电脑") if tank.is_bot else "玩家"
        draw_text(surface, fonts, sub, 11,
                  TEXT_FAINT if dead else TEXT_DIM, topleft=(rect.x + 15, rect.y + 24))
        draw_text(surface, fonts, str(tank.score), 26,
                  TEXT if not dead else mix(FLOOR, TEXT, 0.45),
                  midright=(rect.right - 12, rect.centery), bold=True)
        x += chip_w + 10

    draw_text(surface, fonts, f"第 {match.round_no} 回合", 15, TEXT_DIM,
              midright=(WIDTH - 22, 23))
    keys = bot_profiles_for(match.cfg)
    if match.cfg.humans == 0:
        label = "观战"
    elif not keys:
        label = ""
    elif len(set(keys)) == 1:
        label = get_opponent(keys[0]).name
    else:
        label = "混合对手"
    parts = [f"先到 {match.target} 分"]
    if label:
        parts.append(label)
    if muted:
        parts.append("已静音")
    draw_text(surface, fonts, " · ".join(parts), 12, TEXT_FAINT,
              midright=(WIDTH - 22, 43))


def draw_settle(surface: pygame.Surface, fonts: Fonts, match) -> None:
    """只剩最后一辆坦克时，等流弹飞完。"""
    winner = match.settle_winner
    draw_text(surface, fonts, "等待流弹消失", 26, TEXT_DIM,
              center=(WIDTH // 2, HEIGHT // 2 - 18))
    if winner is not None:
        draw_text(surface, fonts, f"{winner.name} 撑住就赢，被流弹碰到则本回合平局", 13,
                  TEXT_FAINT, center=(WIDTH // 2, HEIGHT // 2 + 18))


def draw_countdown(surface: pygame.Surface, fonts: Fonts, match) -> None:
    t = match.phase_t
    if t > 0.3:
        n = max(1, min(3, int(math.ceil((t - 0.3) / 0.7))))
        frac = ((t - 0.3) % 0.7) / 0.7
        color = mix(TEXT_FAINT, TEXT, 1.0 - frac)
        draw_text(surface, fonts, str(n), 92, color, center=(WIDTH // 2, HEIGHT // 2 - 20),
                  bold=True, alpha=int(90 + 165 * (1.0 - frac)))
        draw_text(surface, fonts, "准备", 20, TEXT_DIM,
                  center=(WIDTH // 2, HEIGHT // 2 + 48), alpha=170)
    else:
        draw_text(surface, fonts, "开火！", 76, ACCENT, center=(WIDTH // 2, HEIGHT // 2),
                  bold=True, alpha=int(255 * min(1.0, t / 0.15 + 0.4)))


def draw_round_banner(surface: pygame.Surface, fonts: Fonts, match) -> None:
    card = pygame.Rect(WIDTH // 2 - 300, HEIGHT // 2 - 74, 600, 148)
    shadow = pygame.Surface((card.w + 24, card.h + 24), pygame.SRCALPHA)
    pygame.draw.rect(shadow, (40, 46, 58, 36), shadow.get_rect(), border_radius=24)
    surface.blit(shadow, (card.x - 12, card.y - 8))
    pygame.draw.rect(surface, (253, 253, 250), card, border_radius=20)
    pygame.draw.rect(surface, HUD_LINE, card, 1, border_radius=20)

    winner = match.winner
    if winner is not None:
        draw_text(surface, fonts, f"{winner.name} 得分", 48, shade(winner.color, -0.08),
                  center=(card.centerx, card.y + 52), bold=True)
        pygame.draw.line(surface, winner.color, (card.centerx - 110, card.y + 90),
                         (card.centerx + 110, card.y + 90), 2)
        draw_text(surface, fonts, f"{winner.score} / {match.target}", 18, TEXT_DIM,
                  center=(card.centerx, card.y + 114))
    elif getattr(match, "round_reason", "") == "stray":
        draw_text(surface, fonts, "被流弹收走", 42, DANGER,
                  center=(card.centerx, card.y + 62), bold=True)
        draw_text(surface, fonts, "最后存活的坦克被流弹击毁，本回合平局", 15, TEXT_DIM,
                  center=(card.centerx, card.y + 106))
    elif getattr(match, "round_reason", "") == "timeout":
        draw_text(surface, fonts, "时间到", 44, TEXT,
                  center=(card.centerx, card.y + 62), bold=True)
        draw_text(surface, fonts, "一回合太久，本回合不计分", 15, TEXT_DIM,
                  center=(card.centerx, card.y + 106))
    else:
        draw_text(surface, fonts, "同归于尽", 44, DANGER,
                  center=(card.centerx, card.y + 62), bold=True)
        draw_text(surface, fonts, "双方同时被击毁，本回合不计分", 15, TEXT_DIM,
                  center=(card.centerx, card.y + 106))


def _button(surface: pygame.Surface, fonts: Fonts, rect: pygame.Rect, label: str,
            *, hovered: bool = False, primary: bool = False) -> None:
    if primary:
        bg = shade(ACCENT, 0.06 if hovered else -0.04)
        edge = shade(ACCENT, 0.38) if hovered else shade(ACCENT, 0.15)
        color = WHITE
    else:
        bg = (240, 243, 248) if hovered else WHITE
        edge = ACCENT if hovered else HUD_LINE
        color = TEXT
    pygame.draw.rect(surface, bg, rect, border_radius=10)
    pygame.draw.rect(surface, edge, rect, 2 if hovered else 1, border_radius=10)
    draw_text(surface, fonts, label, 18, color, center=rect.center, bold=True)


def pause_buttons():
    specs = (("继续", "resume"), ("重新开始", "restart"), ("返回菜单", "menu"))
    w, h, gap = 188, 48, 14
    total = len(specs) * w + (len(specs) - 1) * gap
    x = WIDTH // 2 - total // 2
    y = HEIGHT // 2 + 18
    return [
        (pygame.Rect(x + i * (w + gap), y, w, h), label, action)
        for i, (label, action) in enumerate(specs)
    ]


def pause_hit(pos):
    for rect, _, action in pause_buttons():
        if rect.collidepoint(pos):
            return action
    return None


def end_buttons():
    specs = (("再来一局", "again"), ("返回菜单", "menu"))
    w, h, gap = 200, 50, 20
    total = len(specs) * w + (len(specs) - 1) * gap
    x = WIDTH // 2 - total // 2
    y = 612
    return [
        (pygame.Rect(x + i * (w + gap), y, w, h), label, action)
        for i, (label, action) in enumerate(specs)
    ]


def end_hit(pos):
    for rect, _, action in end_buttons():
        if rect.collidepoint(pos):
            return action
    return None


def draw_end_buttons(surface: pygame.Surface, fonts: Fonts, hover_action=None) -> None:
    """结算页底部按钮。"""
    for rect, label, action in end_buttons():
        _button(surface, fonts, rect, label, hovered=(action == hover_action),
                primary=(action == "again"))


def draw_match_end(surface: pygame.Surface, fonts: Fonts, match, hover_action=None) -> None:
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((251, 251, 248, 240))
    surface.blit(overlay, (0, 0))

    winner = match.winner
    if winner is not None:
        glow = soft_text(fonts, f"{winner.name} 获胜", 76, winner.color, 55)
        surface.blit(glow, glow.get_rect(center=(WIDTH // 2, 232)))
        draw_text(surface, fonts, f"{winner.name} 获胜", 76, winner.color,
                  center=(WIDTH // 2, 230), bold=True)
        draw_text(surface, fonts, "赢下了整场比赛", 20, TEXT_DIM,
                  center=(WIDTH // 2, 292))

    ranked = sorted(match.tanks, key=lambda t: (-t.score, -t.kills))
    y = 366
    for i, tank in enumerate(ranked):
        row = pygame.Rect(WIDTH // 2 - 230, y - 20, 460, 44)
        pygame.draw.rect(surface, WHITE, row, border_radius=8)
        pygame.draw.rect(surface, HUD_LINE, row, 1, border_radius=8)
        pygame.draw.rect(surface, tank.color, (row.x + 2, row.y + 9, 5, 26), border_radius=2)
        draw_text(surface, fonts, f"{i + 1}.  {tank.name}", 20, TEXT,
                  topleft=(row.x + 20, row.y + 9))
        draw_text(surface, fonts, "电脑" if tank.is_bot else "玩家", 12, TEXT_FAINT,
                  topleft=(row.x + 120, row.y + 15))
        draw_text(surface, fonts, f"{tank.score} 分", 22, TEXT,
                  midright=(row.right - 18, row.centery), bold=True)
        y += 54

    for rect, label, action in end_buttons():
        _button(surface, fonts, rect, label, hovered=(action == hover_action),
                primary=(action == "again"))
    draw_text(surface, fonts, "Enter 再来一局    Esc 返回菜单", 13, TEXT_FAINT,
              center=(WIDTH // 2, 690))


def draw_pause(surface: pygame.Surface, fonts: Fonts, hover_action=None) -> None:
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((251, 251, 248, 222))
    surface.blit(overlay, (0, 0))
    draw_text(surface, fonts, "暂停", 60, TEXT, center=(WIDTH // 2, HEIGHT // 2 - 120),
              bold=True)
    draw_text(surface, fonts, "Esc 继续 · M 静音", 15, TEXT_DIM,
              center=(WIDTH // 2, HEIGHT // 2 - 68))
    for rect, label, action in pause_buttons():
        _button(surface, fonts, rect, label, hovered=(action == hover_action))


def _chip(fonts: Fonts, text: str, color, alpha: int = 225) -> pygame.Surface:
    img = fonts.render(text, 12, color)
    pad_x, pad_y = 7, 3
    chip = pygame.Surface((img.get_width() + pad_x * 2, img.get_height() + pad_y * 2),
                          pygame.SRCALPHA)
    rect = chip.get_rect()
    pygame.draw.rect(chip, (255, 255, 255, alpha), rect, border_radius=rect.h // 2)
    pygame.draw.rect(chip, (206, 208, 201, 235), rect, 1, border_radius=rect.h // 2)
    chip.blit(img, (pad_x, pad_y))
    return chip


def draw_start_legend(surface: pygame.Surface, fonts: Fonts, match) -> None:
    """倒计时期间在场地底部显示人类玩家的操作说明。"""
    humans = [t for t in match.tanks if not t.is_bot]
    if not humans:
        return
    chips = []
    for tank in humans:
        turn, fire = KEY_HINTS[tank.slot]
        chips.append(_chip(fonts, f"{tank.name}　{turn} · {fire}", shade(tank.color, -0.25), 240))
    rows = [chips[i:i + 2] for i in range(0, len(chips), 2)]
    row_h = chips[0].get_height() + 8
    bottom = ARENA.bottom - 14
    for r, row in enumerate(reversed(rows)):
        total_w = sum(c.get_width() for c in row) + 12 * (len(row) - 1)
        x = WIDTH // 2 - total_w // 2
        y = bottom - (r + 1) * row_h
        for chip in row:
            surface.blit(chip, (x, y))
            x += chip.get_width() + 12


def draw_name_tag(surface: pygame.Surface, fonts: Fonts, tank, cam: pygame.Vector2) -> None:
    img = fonts.render(tank.name, 11, shade(tank.color, -0.3))
    pad = 4
    tag = pygame.Surface((img.get_width() + pad * 2, img.get_height() + 2), pygame.SRCALPHA)
    rect = tag.get_rect()
    pygame.draw.rect(tag, (255, 255, 255, 205), rect, border_radius=rect.h // 2)
    pygame.draw.rect(tag, (208, 209, 202, 230), rect, 1, border_radius=rect.h // 2)
    tag.blit(img, (pad, 1))
    surface.blit(tag, tag.get_rect(midbottom=(tank.pos.x + cam.x, tank.pos.y + cam.y - 20)))


def menu_geometry():
    panel = pygame.Rect(WIDTH // 2 - 310, 244, 620, 370)
    rows = [pygame.Rect(panel.x + 14, y - 24, panel.w - 28, 54)
            for y in (288, 344, 400, 456)]
    start = pygame.Rect(panel.x + 120, 500, panel.w - 240, 52)
    advanced = pygame.Rect(panel.x + 120, 562, panel.w - 240, 38)
    return panel, rows, start, advanced


def menu_hit(pos):
    """鼠标位置 -> 菜单命中；行右侧 190px 内算调节箭头。"""
    panel, rows, start, advanced = menu_geometry()
    if start.collidepoint(pos):
        return {"kind": "start", "index": 4, "delta": 0}
    if advanced.collidepoint(pos):
        return {"kind": "advanced"}
    for i, rect in enumerate(rows):
        if rect.collidepoint(pos):
            left_zone = pygame.Rect(panel.right - 200, rect.y, 56, rect.h)
            right_zone = pygame.Rect(panel.right - 80, rect.y, 56, rect.h)
            delta = 0
            if left_zone.collidepoint(pos):
                delta = -1
            elif right_zone.collidepoint(pos):
                delta = 1
            return {"kind": "row", "index": i, "delta": delta}
    return None


def draw_menu(surface: pygame.Surface, fonts: Fonts, cfg, selected: int, t: float,
              menu_world: pygame.Surface | None, hover_index: int | None = None,
              hover_advanced: bool = False) -> None:
    if menu_world is None:
        surface.fill(BG_TOP)
    else:
        surface.blit(menu_world, (0, 0))
    dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    dim.fill((250, 250, 247, 224))
    surface.blit(dim, (0, 0))

    # 标题
    glow = soft_text(fonts, "坦克动荡", 88, (37, 99, 235), 38)
    surface.blit(glow, glow.get_rect(center=(WIDTH // 2, 138 + math.sin(t * 1.3) * 2)))
    draw_text(surface, fonts, "坦克动荡", 88, TEXT, center=(WIDTH // 2, 136), bold=True)
    pygame.draw.line(surface, ACCENT, (WIDTH // 2 - 150, 190), (WIDTH // 2 + 150, 190), 3)
    draw_text(surface, fonts, "T A N K   T R O U B L E", 20, TEXT_DIM,
              center=(WIDTH // 2, 212))

    panel, row_rects, start, advanced = menu_geometry()
    pygame.draw.rect(surface, WHITE, panel, border_radius=16)
    pygame.draw.rect(surface, HUD_LINE, panel, 1, border_radius=16)

    rows = [
        ("玩家人数", str(cfg.humans), "0 人观战"),
        ("电脑对手", str(cfg.bots), "空位交给电脑"),
        ("电脑水平", get_opponent(cfg.profile).name, "新槽位的默认水平"),
        ("获胜分数", str(cfg.target), "先到者赢下比赛"),
    ]
    for i, (label, value, note) in enumerate(rows):
        rect = row_rects[i]
        y = rect.centery
        if selected == i:
            pygame.draw.rect(surface, (238, 241, 246), rect, border_radius=10)
            pygame.draw.rect(surface, ACCENT, (rect.x, rect.y + 9, 4, rect.h - 18),
                             border_radius=2)
        elif hover_index == i:
            pygame.draw.rect(surface, (245, 247, 250), rect, border_radius=10)
        label_color = TEXT if selected == i else shade(TEXT, 0.12)
        draw_text(surface, fonts, label, 20, label_color, midleft=(panel.x + 34, y - 9))
        draw_text(surface, fonts, note, 11, TEXT_FAINT, midleft=(panel.x + 34, y + 18))
        value_color = ACCENT if selected == i else TEXT_DIM
        draw_text(surface, fonts, "<", 20, value_color,
                  center=(panel.right - 172, y - 1), bold=selected == i)
        draw_text(surface, fonts, value, 20, value_color,
                  center=(panel.right - 112, y - 1), bold=selected == i)
        draw_text(surface, fonts, ">", 20, value_color,
                  center=(panel.right - 52, y - 1), bold=selected == i)

    hovered_start = selected == 4 or hover_index == 4
    _button(surface, fonts, start, "开始观战" if cfg.humans == 0 else "开始战斗",
            hovered=hovered_start, primary=hovered_start)
    _button(surface, fonts, advanced, "高级设置", hovered=hover_advanced)

    draw_text(surface, fonts, "炮弹会一直弹到消失 —— 算好角度，也小心自己的流弹", 15, TEXT_DIM,
              center=(WIDTH // 2, 640))
    draw_text(surface, fonts, "P1 WASD 转向 · 空格 开火        P2 方向键 · Enter 开火",
              15, TEXT, center=(WIDTH // 2, 668))
    draw_text(surface, fonts, "P3 IJKL · U        P4 小键盘 8456 · 0",
              14, TEXT_DIM, center=(WIDTH // 2, 694))
    draw_text(surface, fonts,
              "↑↓选  ←→调  Enter开始  H高级",
              13, TEXT_FAINT, center=(WIDTH // 2, 722))
    draw_text(surface, fonts, "Esc 退出    F11 全屏    鼠标可以直接点选",
              12, TEXT_FAINT, center=(WIDTH // 2, 746))
    draw_text(surface, fonts, f"v{VERSION}", 11, TEXT_FAINT,
              topright=(WIDTH - 16, 10))


def advanced_geometry():
    panel = pygame.Rect(WIDTH // 2 - 300, 236, 600, 380)
    rows = [pygame.Rect(panel.x + 14, 292 + i * 58 - 24, panel.w - 28, 52)
            for i in range(4)]
    back = pygame.Rect(panel.centerx - 110, 544, 220, 44)
    return panel, rows, back


def advanced_hit(pos, bot_count):
    panel, rows, back = advanced_geometry()
    if back.collidepoint(pos):
        return {"kind": "back"}
    for i in range(min(bot_count, 4)):
        rect = rows[i]
        if rect.collidepoint(pos):
            left_zone = pygame.Rect(panel.right - 200, rect.y, 56, rect.h)
            right_zone = pygame.Rect(panel.right - 80, rect.y, 56, rect.h)
            delta = 0
            if left_zone.collidepoint(pos):
                delta = -1
            elif right_zone.collidepoint(pos):
                delta = 1
            return {"kind": "slot", "index": i, "delta": delta}
    return None


def draw_advanced(surface: pygame.Surface, fonts: Fonts, cfg, profiles, selected: int,
                  menu_world: pygame.Surface | None = None,
                  hover_index: int | None = None, hover_back: bool = False) -> None:
    if menu_world is None:
        surface.fill(BG_TOP)
    else:
        surface.blit(menu_world, (0, 0))
    dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    dim.fill((250, 250, 247, 224))
    surface.blit(dim, (0, 0))

    draw_text(surface, fonts, "高级设置", 46, TEXT, center=(WIDTH // 2, 152), bold=True)
    draw_text(surface, fonts, "每个电脑槽位可以单独选 AI 水平", 15, TEXT_DIM,
              center=(WIDTH // 2, 196))

    panel, row_rects, back = advanced_geometry()
    pygame.draw.rect(surface, WHITE, panel, border_radius=16)
    pygame.draw.rect(surface, HUD_LINE, panel, 1, border_radius=16)

    if cfg.bots <= 0:
        draw_text(surface, fonts, "现在没有电脑槽位", 20, TEXT_DIM,
                  center=(panel.centerx, panel.y + 120))
        draw_text(surface, fonts, "先把主菜单里的「电脑对手」调到 1 个以上", 14, TEXT_FAINT,
                  center=(panel.centerx, panel.y + 154))
    else:
        for i in range(min(cfg.bots, 4)):
            rect = row_rects[i]
            y = rect.centery
            if selected == i:
                pygame.draw.rect(surface, (238, 241, 246), rect, border_radius=10)
                pygame.draw.rect(surface, ACCENT, (rect.x, rect.y + 9, 4, rect.h - 18),
                                 border_radius=2)
            elif hover_index == i:
                pygame.draw.rect(surface, (245, 247, 250), rect, border_radius=10)
            draw_text(surface, fonts, f"B{i + 1}", 19, TEXT, midleft=(panel.x + 34, y - 1),
                      bold=True)
            draw_text(surface, fonts, "电脑槽位", 11, TEXT_FAINT,
                      midleft=(panel.x + 92, y + 1))
            value = get_opponent(profiles[i]).name if i < len(profiles) else cfg.profile
            color = ACCENT if selected == i else TEXT_DIM
            draw_text(surface, fonts, "<", 19, color, center=(panel.right - 172, y - 1),
                      bold=selected == i)
            draw_text(surface, fonts, value, 19, color, center=(panel.right - 112, y - 1),
                      bold=selected == i)
            draw_text(surface, fonts, ">", 19, color, center=(panel.right - 52, y - 1),
                      bold=selected == i)

    _button(surface, fonts, back, "返回", hovered=hover_back)
    draw_text(surface, fonts, "↑↓ 选槽位    ←→ 换水平    Esc/H 返回",
              13, TEXT_FAINT, center=(WIDTH // 2, 628))
    if cfg.humans > 0:
        hint = f"人类玩家固定在 P1~P{cfg.humans}，电脑从 B1 开始"
    else:
        hint = "观战模式：全部是电脑，每个槽位可以单独选水平"
    draw_text(surface, fonts, hint, 12, TEXT_FAINT, center=(WIDTH // 2, 654))
