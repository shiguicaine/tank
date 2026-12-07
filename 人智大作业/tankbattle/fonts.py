"""中文字体查找 + 文字绘制小工具。"""

from __future__ import annotations

import os

import pygame

# (常规, 粗体) 候选路径，按优先级排列
_CANDIDATES = [
    (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"),
    (r"C:\Windows\Fonts\simhei.ttf", None),
    (r"C:\Windows\Fonts\Deng.ttf", r"C:\Windows\Fonts\Dengb.ttf"),
    (r"C:\Windows\Fonts\simsun.ttc", None),
    ("/System/Library/Fonts/PingFang.ttc", None),
    ("/System/Library/Fonts/STHeiti Medium.ttc", None),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", None),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", None),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", None),
    ("/usr/share/fonts/truetype/arphic/uming.ttc", None),
]

_FAMILY_FALLBACK = (
    "microsoftyahei,simhei,pingfangsc,hiraginosansgb,"
    "notosanscjksc,notosanscjk,wenquanyimicrohei,arialunicodems"
)


def _find_fonts():
    for regular, bold in _CANDIDATES:
        if regular and os.path.isfile(regular):
            return regular, (bold if bold and os.path.isfile(bold) else regular)
    path = pygame.font.match_font(_FAMILY_FALLBACK)
    if path:
        return path, path
    return None, None


class Fonts:
    """按字号缓存字体，避免每帧重建。"""

    def __init__(self) -> None:
        self.regular_path, self.bold_path = _find_fonts()
        self.cjk = self.regular_path is not None
        self._cache = {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (int(size), bool(bold))
        font = self._cache.get(key)
        if font is None:
            path = self.bold_path if bold else self.regular_path
            if path:
                font = pygame.font.Font(path, int(size))
            else:
                font = pygame.font.Font(None, int(size * 1.15))
            self._cache[key] = font
        return font

    def render(self, string: str, size: int, color, bold: bool = False) -> pygame.Surface:
        return self.get(size, bold).render(str(string), True, color)


def draw_text(
    surface: pygame.Surface,
    fonts: Fonts,
    string: str,
    size: int,
    color,
    *,
    center=None,
    topleft=None,
    topright=None,
    midleft=None,
    midright=None,
    bold: bool = False,
    alpha: int = 255,
    shadow: bool = False,
) -> pygame.Rect:
    """把文字贴到 surface 上，返回占用的矩形。"""
    img = fonts.render(string, size, color, bold)
    if alpha < 255:
        img = img.copy()
        img.set_alpha(alpha)
    rect = img.get_rect()
    if center is not None:
        rect.center = center
    elif topleft is not None:
        rect.topleft = topleft
    elif topright is not None:
        rect.topright = topright
    elif midleft is not None:
        rect.midleft = midleft
    elif midright is not None:
        rect.midright = midright
    if shadow:
        sh = fonts.render(string, size, (0, 0, 0), bold)
        if alpha < 255:
            sh = sh.copy()
            sh.set_alpha(int(alpha * 0.55))
        surface.blit(sh, rect.move(0, 3))
    surface.blit(img, rect)
    return rect
