"""全局常量与配色：改这里就能调整手感。"""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

# ---------------------------------------------------------------- 窗口与场地
WIDTH, HEIGHT = 1280, 800
FPS = 60
TITLE = "坦克动荡 · Tank Trouble"
VERSION = "2.0.0"

HUD_H = 62
MARGIN = 14
ARENA = pygame.Rect(MARGIN, HUD_H + MARGIN, WIDTH - 2 * MARGIN, HEIGHT - HUD_H - 2 * MARGIN)

# 迷宫墙：薄墙、宽走廊，对齐经典坦克动荡
WALL_THICK = 7
BORDER_THICK = 10
TARGET_CELL = 64

SPAWN_CLEARANCE = 58

# ---------------------------------------------------------------- 手感参数
# 手感按经典坦克动荡的比例调：坦克慢一点、转向约 180°/s、
# 炮弹约为坦克速度的 1.5 倍，弹夹 5 发，炮弹靠寿命消失而不是反弹次数。
TANK_RADIUS = 14.0
TANK_SPEED = 128.0
TANK_REVERSE_SPEED = 84.0
TURN_SPEED = 3.14         # 弧度 / 秒 ≈ 180°/s
ACCEL = 10.0              # 速度趋近系数，越大越跟手
BARREL_LEN = 21.0

BULLET_RADIUS = 4.0
BULLET_SPEED = 195.0      # ≈ 1.5 × 坦克速度
MAX_BOUNCES = 30          # 经典玩法没有硬性反弹上限，靠寿命消失
BULLET_LIFE = 8.0
FIRE_COOLDOWN = 0.06
MAX_BULLETS = 5           # 经典弹夹：同时最多 5 发
MUZZLE_CLEARANCE = 10.0   # 炮口离墙小于这个距离就不开火，免得炮弹原地弹回来打自己

COUNTDOWN_TIME = 2.4
ROUND_PAUSE = 2.0
SETTLE_TIME = 2.4        # 只剩最后一辆坦克时，等流弹飞完的时间
ROUND_LIMIT = 60.0        # 单回合上限，超时按平局处理，避免观战时卡死

# ---------------------------------------------------------------- 颜色（浅色底）
BG_TOP = (246, 246, 242)
BG_BOTTOM = (231, 232, 226)
HUD_BG = (251, 251, 248)
HUD_LINE = (214, 215, 209)
FLOOR = (234, 234, 229)
FLOOR_LINE = (225, 225, 219)
FLOOR_EDGE = (208, 209, 202)
WALL = (47, 52, 60)
WALL_TOP = (74, 80, 90)
WALL_EDGE = (26, 29, 34)
SHADOW = (201, 201, 193)
WHITE = (252, 252, 250)
TEXT = (38, 43, 51)
TEXT_DIM = (108, 115, 125)
TEXT_FAINT = (150, 155, 163)
ACCENT = (37, 99, 235)
DANGER = (220, 38, 38)

PLAYER_COLORS = [
    (37, 99, 235),    # P1 蓝
    (220, 38, 38),    # P2 红
    (22, 163, 74),    # P3 绿
    (147, 51, 234),   # P4 紫
    (234, 88, 12),    # P5 橙
    (13, 148, 136),   # P6 青
    (202, 138, 4),    # P7 金
    (219, 39, 119),   # P8 粉
]

HUMAN_NAMES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
BOT_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8")

# ---------------------------------------------------------------- 操作
KEYS = [
    {"up": (pygame.K_w,), "down": (pygame.K_s,), "left": (pygame.K_a,),
     "right": (pygame.K_d,), "fire": (pygame.K_SPACE,)},
    {"up": (pygame.K_UP,), "down": (pygame.K_DOWN,), "left": (pygame.K_LEFT,),
     "right": (pygame.K_RIGHT,), "fire": (pygame.K_RETURN, pygame.K_RSHIFT)},
    {"up": (pygame.K_i,), "down": (pygame.K_k,), "left": (pygame.K_j,),
     "right": (pygame.K_l,), "fire": (pygame.K_u, pygame.K_o)},
    {"up": (pygame.K_KP8, pygame.K_t), "down": (pygame.K_KP5, pygame.K_g),
     "left": (pygame.K_KP4, pygame.K_f), "right": (pygame.K_KP6, pygame.K_h),
     "fire": (pygame.K_KP0, pygame.K_b)},
]

KEY_HINTS = (
    ("WASD 转向", "空格 开火"),
    ("方向键 转向", "Enter 开火"),
    ("IJKL 转向", "U 开火"),
    ("小键盘 8456", "0 开火"),
)


@dataclass(frozen=True)
class Difficulty:
    """电脑难度：只调决策质量，不改坦克属性，保证公平。"""

    key: str
    name: str
    aim_tolerance: float   # 允许开火的角度误差
    aim_wobble: float      # 瞄准时的正弦抖动
    aim_bias: float        # 每个电脑固定的瞄准偏差上限
    fire_delay: tuple[float, float]  # 对准后还要犹豫多久
    reaction: float        # 刚看见目标时的反应时间
    lead: float            # 预判提前量系数 0~1
    bank: float            # 看不到人时赌弹墙的概率
    standoff: float        # 对射时保持的距离


DIFFICULTY_ORDER = ("easy", "normal", "hard")
DIFFICULTIES = {
    "easy": Difficulty("easy", "简单", 0.22, 0.110, 0.070, (0.40, 0.80), 0.60, 0.0, 0.0, 180.0),
    "normal": Difficulty("normal", "普通", 0.13, 0.050, 0.030, (0.15, 0.35), 0.25, 0.40, 0.004, 230.0),
    "hard": Difficulty("hard", "困难", 0.09, 0.008, 0.006, (0.01, 0.03), 0.0, 0.80, 0.008, 270.0),
}


def get_difficulty(key: str) -> Difficulty:
    return DIFFICULTIES.get(key, DIFFICULTIES["normal"])


@dataclass
class MatchConfig:
    """一局比赛的配置。"""

    humans: int = 1
    bots: int = 1
    target: int = 5
    profile: str = "base:normal"
    # 每个电脑槽位单独的对手档案；不足时用 profile 补齐
    bot_profiles: list[str] = field(default_factory=list)
    # 画面抖动（默认关；经典原版没有抖动）
    shake: bool = False

    def total(self) -> int:
        return self.humans + self.bots

    def normalize(self) -> None:
        self.humans = max(0, min(4, self.humans))
        self.bots = max(0, min(4 - self.humans, self.bots))
        if self.humans + self.bots < 2:
            self.bots = min(4 - self.humans, 2 - self.humans)
        self.bot_profiles = list(self.bot_profiles[:4])


# ---------------------------------------------------------------- 小工具
def shade(color, amount: float):
    """amount > 0 提亮，< 0 压暗。"""
    if amount >= 0:
        return tuple(int(c + (255 - c) * amount) for c in color[:3])
    k = 1.0 + amount
    return tuple(int(c * k) for c in color[:3])


def mix(a, b, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
