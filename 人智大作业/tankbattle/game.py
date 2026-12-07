"""对局逻辑与主循环。"""

from __future__ import annotations

import math
import random

import pygame

from . import hud
from .ai import Bot
from .audio import Audio
from .config import (
    BOT_NAMES,
    BULLET_RADIUS,
    COUNTDOWN_TIME,
    FIRE_COOLDOWN,
    FPS,
    HEIGHT,
    HUMAN_NAMES,
    KEYS,
    MAX_BULLETS,
    MUZZLE_CLEARANCE,
    PLAYER_COLORS,
    ROUND_LIMIT,
    ROUND_PAUSE,
    SETTLE_TIME,
    TANK_RADIUS,
    TITLE,
    WIDTH,
)
from .entities import Bullet, InputState, Particles, Tank, resolve_circle
from .opponents import (
    available_opponents,
    bot_profiles_for,
    create_controller,
    get_opponent,
)
from .fonts import Fonts
from .maze import generate

# 不同人数时的出生角落（0=左上 1=右上 2=右下 3=左下）
_SPAWN_LAYOUT = {2: (0, 2), 3: (0, 1, 2), 4: (0, 1, 2, 3)}


class Match:
    def __init__(self, game: "Game", cfg, rng: random.Random, agents=None,
                 headless: bool = False) -> None:
        self.game = game
        self.audio = game.audio
        self.rng = rng
        self.cfg = cfg
        self.user_agents = dict(agents or {})
        self.agents = dict(self.user_agents)
        self.opponent = get_opponent(cfg.profile)
        self.headless = headless
        self.target = cfg.target
        self.round_no = 0
        self.time = 0.0
        self.phase = "countdown"
        self.phase_t = 0.0
        self.winner = None
        self.match_winner = None
        self.round_reason = ""
        self.round_time = 0.0
        self.settle_winner = None
        self.shake = 0.0
        self.bullets: list[Bullet] = []
        self.particles = Particles()
        self.bots: dict[int, Bot] = {}
        self.tanks = self._build_tanks()
        self.layout = _SPAWN_LAYOUT[max(2, min(4, len(self.tanks)))]
        self.begin_round()

    # ------------------------------------------------------------ 初始化
    def _build_tanks(self) -> list[Tank]:
        humans = self.cfg.humans
        bots = self.cfg.bots
        agent_slots = (max(self.agents) + 1) if self.agents else 0
        total = min(4, max(humans + bots, agent_slots, 2))
        tanks = []
        for i in range(total):
            is_bot = i >= humans or i in self.agents
            if is_bot:
                name = BOT_NAMES[(i - humans) % len(BOT_NAMES)]
            else:
                name = HUMAN_NAMES[i % len(HUMAN_NAMES)]
            tanks.append(Tank(i, name, PLAYER_COLORS[i % len(PLAYER_COLORS)], is_bot))
        return tanks

    def begin_round(self) -> None:
        self.round_no += 1
        self.maze = generate(self.rng)
        self.world = None if self.headless else hud.build_world(self.maze)
        self.bullets.clear()
        self.particles.clear()
        self.bots.clear()
        self.shake = 0.0
        self.winner = None
        self.round_reason = ""
        self.round_time = 0.0
        self.settle_winner = None
        self.phase = "countdown"
        self.phase_t = COUNTDOWN_TIME
        self._last_count = 4
        self.agents = dict(self.user_agents)

        profile_keys = bot_profiles_for(self.cfg)
        bot_index = 0
        for tank, spawn_index in zip(self.tanks, self.layout):
            spawn = self.maze.spawns[spawn_index]
            angle = self.maze.spawn_angles[spawn_index]
            tank.reset(spawn, angle)
            if tank.is_bot and tank.slot not in self.agents:
                key = profile_keys[bot_index] if bot_index < len(profile_keys) else self.cfg.profile
                opponent = get_opponent(key)
                tank.ai_label = opponent.name
                controller = create_controller(opponent, tank, self.rng)
                bot_index += 1
                if isinstance(controller, Bot):
                    self.bots[tank.slot] = controller
                else:
                    self.agents[tank.slot] = controller

    # ------------------------------------------------------------ 逻辑
    def add_shake(self, amount: float) -> None:
        if not getattr(self.game.cfg, "shake", False):
            return
        self.shake = min(14.0, self.shake + amount)

    def try_fire(self, tank: Tank):
        """开火成功返回 Bullet，失败返回 None。

        炮口被墙挡住时直接哑火，不再退到 18px / 车心生成（那会立刻打到自己）。
        """
        if self.phase != "live" or not tank.alive or tank.cooldown > 0.0:
            return None
        if sum(1 for b in self.bullets if b.owner is tank and not b.dead) >= MAX_BULLETS:
            return None
        forward = tank.forward
        spawn = tank.pos + forward * (TANK_RADIUS + 22.0 - 2.0)
        # 车体+炮管的碰撞箱保证枪口不会插进墙里；炮口贴墙太近时也不开火，
        # 否则炮弹会立刻弹回来打到自己。
        if self.maze.circle_blocked(spawn, MUZZLE_CLEARANCE):
            return None
        bullet = Bullet(spawn, forward, tank)
        self.bullets.append(bullet)
        tank.cooldown = FIRE_COOLDOWN
        tank.flash = 0.06
        self.particles.muzzle(tank.muzzle, forward, tank.color)
        self.audio.play("shoot")
        self.add_shake(1.6)
        return bullet

    def on_ricochet(self, bullet: Bullet, normal: pygame.Vector2) -> None:
        self.particles.ricochet(bullet.pos, normal, bullet.color)
        self.add_shake(0.4)

    def on_bullet_expire(self, bullet: Bullet) -> None:
        self.particles.dust(bullet.pos, bullet.color)

    def kill_tank(self, tank: Tank, bullet: Bullet) -> None:
        if not tank.alive:
            return
        tank.alive = False
        tank.deaths += 1
        if bullet.owner is not tank:
            bullet.owner.kills += 1
        self.particles.explosion(tank.pos, tank.color)
        self.audio.play("explosion")
        self.add_shake(10.0)

    def _read_human(self, tank: Tank, pressed) -> InputState:
        keys = KEYS[tank.slot % len(KEYS)]

        def down(action: str) -> bool:
            if pressed is None:
                return False
            try:
                return any(pressed[k] for k in keys[action])
            except (KeyError, IndexError):
                return False

        return InputState(
            up=down("up"),
            down=down("down"),
            left=down("left"),
            right=down("right"),
            fire=down("fire"),
        )

    def _separate_tanks(self) -> None:
        alive = [t for t in self.tanks if t.alive]
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                a, b = alive[i], alive[j]
                delta = b.pos - a.pos
                dist = delta.length()
                min_dist = TANK_RADIUS * 2.0
                if 1e-6 < dist < min_dist:
                    n = delta / dist
                    push = (min_dist - dist) * 0.5
                    a.pos -= n * push
                    b.pos += n * push
                    resolve_circle(a.pos, TANK_RADIUS, self.maze.walls)
                    resolve_circle(b.pos, TANK_RADIUS, self.maze.walls)

    def _input_for(self, tank, pressed, dt: float) -> InputState:
        if tank.slot in self.agents:
            inp = self.agents[tank.slot].act(self, tank, dt)
            return inp if inp is not None else InputState()
        if tank.is_bot:
            controller = self.bots.get(tank.slot)
            return controller.think(self, dt) if controller else InputState()
        return self._read_human(tank, pressed)

    def update(self, dt: float, pressed=None) -> None:
        self.time += dt
        self.shake *= math.exp(-dt * 5.5)

        if self.phase == "countdown":
            self.phase_t -= dt
            number = self._countdown_number(self.phase_t)
            if number != self._last_count and number > 0:
                self.audio.play("beep")
            self._last_count = number
            if self.phase_t <= 0.0:
                self.phase_t = 0.0
                self.phase = "live"
                self.audio.play("go")
        elif self.phase == "live":
            for tank in self.tanks:
                if not tank.alive:
                    continue
                inp = self._input_for(tank, pressed, dt)
                tank.last_input = inp
                tank.update(dt, inp, self)

            self.round_time += dt
            if self.round_time >= ROUND_LIMIT:
                self.end_round([], reason="timeout")
                self.particles.update(dt)
                return

            self._separate_tanks()

            for bullet in list(self.bullets):
                bullet.update(dt, self)
            self.bullets = [b for b in self.bullets if not b.dead]

            alive = [t for t in self.tanks if t.alive]
            if len(alive) == 1 and self.bullets:
                # 经典规则：最后一个坦克要等流弹飞完，被流弹打死就算平局
                self.phase = "settle"
                self.phase_t = SETTLE_TIME
                self.settle_winner = alive[0]
            elif len(alive) <= 1:
                self.end_round(alive)
        elif self.phase == "settle":
            # 最后这辆还能动（但不能开火），靠走位躲流弹
            winner = self.settle_winner
            if winner is not None and winner.alive:
                inp = self._input_for(winner, pressed, dt)
                winner.last_input = inp
                winner.update(dt, inp, self)
            for bullet in list(self.bullets):
                bullet.update(dt, self)
            self.bullets = [b for b in self.bullets if not b.dead]
            self.phase_t -= dt
            if self.settle_winner is not None and not self.settle_winner.alive:
                self.end_round([], reason="stray")
            elif self.phase_t <= 0.0 or not self.bullets:
                self.end_round([self.settle_winner] if self.settle_winner else [])
        elif self.phase == "round_over":
            self.phase_t -= dt
            if self.phase_t <= 0.0:
                if self.match_winner is not None:
                    self.winner = self.match_winner
                    self.phase = "finished"
                else:
                    self.begin_round()

        self.particles.update(dt)

    def end_round(self, alive, reason: str = "wipe") -> None:
        if self.phase == "round_over":
            return
        self.phase = "round_over"
        self.phase_t = ROUND_PAUSE
        self.round_reason = reason
        self.winner = alive[0] if alive else None
        if self.winner is not None:
            self.winner.score += 1
            if self.winner.score >= self.target:
                self.match_winner = self.winner
                self.audio.play("win")

    @staticmethod
    def _countdown_number(t: float) -> int:
        if t <= 0.3:
            return 0
        return max(1, min(3, int(math.ceil((t - 0.3) / 0.7))))

    # ------------------------------------------------------------ 绘制
    def shake_offset(self) -> pygame.Vector2:
        if not getattr(self.game.cfg, "shake", False):
            return pygame.Vector2(0, 0)
        s = min(self.shake, 12.0)
        if s < 0.08:
            return pygame.Vector2(0, 0)
        return pygame.Vector2(self.rng.uniform(-s, s), self.rng.uniform(-s, s))

    def draw(self, screen: pygame.Surface, overlays: bool = True,
             end_hover=None) -> None:
        cam = self.shake_offset()
        if self.world is not None:
            screen.blit(self.world, (int(cam.x), int(cam.y)))

        if self.phase != "finished":
            for tank in self.tanks:
                tank.draw(screen, cam)
            for tank in self.tanks:
                if tank.alive:
                    hud.draw_name_tag(screen, self.game.fonts, tank, cam)
            for bullet in self.bullets:
                bullet.draw(screen, cam)
            self.particles.draw(screen, cam)

        if overlays:
            if self.phase == "countdown":
                hud.draw_start_legend(screen, self.game.fonts, self)
                hud.draw_countdown(screen, self.game.fonts, self)
            elif self.phase == "settle":
                hud.draw_settle(screen, self.game.fonts, self)
            elif self.phase == "round_over":
                hud.draw_round_banner(screen, self.game.fonts, self)
            elif self.phase == "finished":
                hud.draw_match_end(screen, self.game.fonts, self, hover_action=end_hover)

        hud.draw_hud(screen, self.game.fonts, self, self.audio.muted)


class Game:
    def __init__(self, seed: int | None = None, mute: bool = False) -> None:
        pygame.init()
        self.window = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption(TITLE)
        self.screen = pygame.Surface((WIDTH, HEIGHT)).convert()
        self.viewport = pygame.Rect(0, 0, WIDTH, HEIGHT)
        self.fullscreen = False
        self.windowed_size = (WIDTH, HEIGHT)
        self.clock = pygame.time.Clock()
        self.fonts = Fonts()
        self.audio = Audio(muted=mute)
        self.rng = random.Random(seed)
        self.background = hud.build_background()
        self.cfg = self._default_config()
        self.menu_sel = 0
        self.menu_page = "main"
        self.advanced_sel = 0
        self.menu_hover = None
        self.adv_hover = None
        self.hover_advanced = False
        self.hover_back = False
        self.action_hover = None
        self._cursor_hand = False
        self.state = "menu"
        self.match: Match | None = None
        self.paused = False
        self.running = True
        self.time = 0.0
        self.spectate = False
        self._spectate_timer = 0.0
        self.menu_world = hud.blur_surface(hud.build_world(generate(self.rng)))

    @staticmethod
    def _default_config():
        from .config import MatchConfig

        return MatchConfig()

    # ------------------------------------------------------------ 主循环
    def run(self) -> None:
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 1.0 / 30.0)
            for event in pygame.event.get():
                self.handle_event(event)
            self.update(dt)
            self.draw()
            self.present()
        pygame.quit()

    def step(self, dt: float, events=None) -> None:
        """单帧推进，供自动化测试使用；events 为 None 时正常读取。"""
        if events is None:
            events = pygame.event.get()
        for event in events:
            self.handle_event(event)
        self.update(dt)
        self.draw()
        self.present()

    def _update_viewport(self):
        win_w, win_h = self.window.get_size()
        win_w, win_h = max(1, win_w), max(1, win_h)
        scale = min(win_w / WIDTH, win_h / HEIGHT)
        view_w, view_h = max(1, int(WIDTH * scale)), max(1, int(HEIGHT * scale))
        view_x, view_y = (win_w - view_w) // 2, (win_h - view_h) // 2
        self.viewport = pygame.Rect(view_x, view_y, view_w, view_h)
        return view_w, view_h, view_x, view_y

    def present(self) -> None:
        """把 1280x800 的画布按比例缩放到窗口，四周留黑边。"""
        view_w, view_h, view_x, view_y = self._update_viewport()
        if (view_w, view_h) == (WIDTH, HEIGHT):
            self.window.blit(self.screen, (view_x, view_y))
        else:
            self.window.fill((13, 16, 21))
            dest = self.window.subsurface(self.viewport)
            try:
                pygame.transform.smoothscale(self.screen, (view_w, view_h), dest)
            except Exception:
                scaled = pygame.transform.smoothscale(self.screen, (view_w, view_h))
                self.window.blit(scaled, (view_x, view_y))
        pygame.display.flip()

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.windowed_size = self.window.get_size()
            self.window = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.window = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        self._update_viewport()

    # ------------------------------------------------------------ 鼠标映射
    def _to_virtual(self, window_pos):
        vp = self.viewport
        if vp.w <= 0 or vp.h <= 0:
            return None
        return (
            (window_pos[0] - vp.x) * WIDTH / vp.w,
            (window_pos[1] - vp.y) * HEIGHT / vp.h,
        )

    def _pointer(self):
        return self._to_virtual(pygame.mouse.get_pos())

    # ------------------------------------------------------------ 输入
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.VIDEORESIZE:
            width = max(720, event.w)
            height = max(480, event.h)
            self.window = pygame.display.set_mode((width, height), pygame.RESIZABLE)
            self.fullscreen = False
            self._update_viewport()
            return
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_F11:
                self.toggle_fullscreen()
                return
            if self.state == "menu":
                self._menu_key(event.key)
            elif self.state == "match":
                self._match_key(event.key)
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._click(event.pos)

    def _click(self, window_pos) -> None:
        pos = self._to_virtual(window_pos)
        if pos is None:
            return
        if self.state == "menu":
            if self.menu_page == "advanced":
                hit = hud.advanced_hit(pos, self.cfg.bots)
                if hit is None:
                    return
                if hit["kind"] == "back":
                    self.menu_page = "main"
                    self.audio.play("click")
                else:
                    self.advanced_sel = hit["index"]
                    if hit["delta"]:
                        self._advanced_cycle(hit["index"], hit["delta"])
                    else:
                        self.audio.play("click")
                return
            hit = hud.menu_hit(pos)
            if hit is None:
                return
            if hit["kind"] == "start":
                self.start_match()
            elif hit["kind"] == "advanced":
                self._open_advanced()
            else:
                self.menu_sel = hit["index"]
                if hit["delta"]:
                    self._adjust(hit["delta"])
                else:
                    self.audio.play("click")
            return

        if self.match is None:
            return
        if self.paused:
            action = hud.pause_hit(pos)
            if action == "resume":
                self.paused = False
            elif action == "restart":
                self._restart()
            elif action == "menu":
                self.to_menu()
            if action:
                self.audio.play("click")
        elif self.match.phase == "finished":
            action = hud.end_hit(pos)
            if action == "again":
                self._restart()
            elif action == "menu":
                self.to_menu()
            if action:
                self.audio.play("click")

    def _menu_key(self, key: int) -> None:
        if self.menu_page == "advanced":
            count = min(4, self.cfg.bots)
            if key in (pygame.K_UP, pygame.K_w) and count > 0:
                self.advanced_sel = (self.advanced_sel - 1) % count
                self.audio.play("click")
            elif key in (pygame.K_DOWN, pygame.K_s) and count > 0:
                self.advanced_sel = (self.advanced_sel + 1) % count
                self.audio.play("click")
            elif key in (pygame.K_LEFT, pygame.K_a) and count > 0:
                self._advanced_cycle(self.advanced_sel, -1)
            elif key in (pygame.K_RIGHT, pygame.K_d) and count > 0:
                self._advanced_cycle(self.advanced_sel, 1)
            elif key in (pygame.K_ESCAPE, pygame.K_BACKSPACE, pygame.K_h):
                self.menu_page = "main"
                self.audio.play("click")
            return

        if key in (pygame.K_UP, pygame.K_w):
            self.menu_sel = (self.menu_sel - 1) % 5
            self.audio.play("click")
        elif key in (pygame.K_DOWN, pygame.K_s):
            self.menu_sel = (self.menu_sel + 1) % 5
            self.audio.play("click")
        elif key in (pygame.K_LEFT, pygame.K_a):
            self._adjust(-1)
        elif key in (pygame.K_RIGHT, pygame.K_d):
            self._adjust(1)
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            self.start_match()
        elif key == pygame.K_h:
            self._open_advanced()
        elif key == pygame.K_ESCAPE:
            self.running = False

    def _adjust(self, delta: int) -> None:
        cfg = self.cfg
        if self.menu_sel == 0:
            cfg.humans = max(0, min(4, cfg.humans + delta))
            if cfg.humans == 0 and cfg.bots < 2:
                cfg.bots = 4
            cfg.normalize()
        elif self.menu_sel == 1:
            cfg.bots = max(0, min(4 - cfg.humans, cfg.bots + delta))
            cfg.normalize()
        elif self.menu_sel == 2:
            keys = [op.key for op in available_opponents()]
            index = keys.index(cfg.profile) if cfg.profile in keys else 1
            cfg.profile = keys[(index + delta) % len(keys)]
        elif self.menu_sel == 3:
            options = [3, 5, 7]
            index = options.index(cfg.target)
            cfg.target = options[(index + delta) % len(options)]
        self.audio.play("click")

    def _open_advanced(self) -> None:
        self.cfg.bot_profiles = bot_profiles_for(self.cfg)
        self.menu_page = "advanced"
        self.advanced_sel = min(self.advanced_sel, max(0, self.cfg.bots - 1))
        self.audio.play("click")

    def _advanced_cycle(self, index: int, delta: int) -> None:
        cfg = self.cfg
        if cfg.bots <= 0 or index >= min(4, cfg.bots):
            return
        if len(cfg.bot_profiles) < cfg.bots:
            cfg.bot_profiles = bot_profiles_for(cfg)
        keys = [op.key for op in available_opponents()]
        cur = cfg.bot_profiles[index] if index < len(cfg.bot_profiles) else cfg.profile
        cur_key = get_opponent(cur).key
        pos = keys.index(cur_key) if cur_key in keys else 1
        cfg.bot_profiles[index] = keys[(pos + delta) % len(keys)]
        self.audio.play("click")

    def _match_key(self, key: int) -> None:
        if self.paused:
            if key == pygame.K_ESCAPE:
                self.paused = False
            elif key == pygame.K_r:
                self._restart()
            elif key == pygame.K_BACKSPACE:
                self.to_menu()
            elif key == pygame.K_m:
                self.audio.toggle_mute()
            return

        if key == pygame.K_ESCAPE:
            if self.match and self.match.phase == "finished":
                self.to_menu()
            else:
                self.paused = True
        elif key == pygame.K_m:
            self.audio.toggle_mute()
        elif key == pygame.K_r:
            self._restart()
        elif key == pygame.K_BACKSPACE:
            self.to_menu()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            if self.match and self.match.phase == "finished":
                self._restart()

    def _restart(self) -> None:
        self.start_match()

    def start_match(self) -> None:
        from .config import MatchConfig

        cfg = MatchConfig(self.cfg.humans, self.cfg.bots, self.cfg.target,
                          self.cfg.profile, list(self.cfg.bot_profiles))
        cfg.shake = self.cfg.shake
        cfg.normalize()
        self.match = Match(self, cfg, random.Random(self.rng.random()))
        self.state = "match"
        self.paused = False
        self.spectate = cfg.humans == 0
        self._spectate_timer = 0.0
        self.menu_page = "main"
        self.audio.play("click")

    def start_spectate(self, bots: int = 4, target: int = 5) -> None:
        """观战模式：没有人类玩家，全部交给 AI，结束后自动开下一局。"""
        self.cfg.humans = 0
        self.cfg.bots = max(2, min(4, bots))
        self.cfg.target = target
        self.start_match()

    def to_menu(self) -> None:
        self.state = "menu"
        self.match = None
        self.paused = False
        self.menu_page = "main"
        self.menu_world = hud.blur_surface(hud.build_world(generate(self.rng)))

    # ------------------------------------------------------------ 更新 / 绘制
    def _update_hover(self) -> None:
        pos = self._pointer()
        self.menu_hover = None
        self.action_hover = None
        self.hover_advanced = False
        self.hover_back = False
        self.adv_hover = None
        if pos is not None:
            if self.state == "menu":
                if self.menu_page == "advanced":
                    hit = hud.advanced_hit(pos, self.cfg.bots)
                    if hit is not None:
                        if hit["kind"] == "slot":
                            self.adv_hover = hit["index"]
                        else:
                            self.hover_back = True
                else:
                    hit = hud.menu_hit(pos)
                    if hit is not None:
                        if hit["kind"] == "row":
                            self.menu_hover = hit["index"]
                        elif hit["kind"] == "start":
                            self.menu_hover = 4
                        elif hit["kind"] == "advanced":
                            self.hover_advanced = True
            elif self.match is not None:
                if self.paused:
                    self.action_hover = hud.pause_hit(pos)
                elif self.match.phase == "finished":
                    self.action_hover = hud.end_hit(pos)
        clickable = (self.menu_hover is not None or self.action_hover is not None
                     or self.hover_advanced or self.hover_back
                     or self.adv_hover is not None)
        if clickable != self._cursor_hand:
            self._cursor_hand = clickable
            try:
                pygame.mouse.set_cursor(
                    pygame.SYSTEM_CURSOR_HAND if clickable else pygame.SYSTEM_CURSOR_ARROW
                )
            except Exception:
                pass

    def update(self, dt: float) -> None:
        self.time += dt
        self._update_hover()
        if self.state == "match" and self.match is not None and not self.paused:
            self.match.update(dt, pygame.key.get_pressed())
            if (self.spectate
                    and self.match.phase == "finished"):
                self._spectate_timer += dt
                if self._spectate_timer > 6.0:
                    self.start_match()

    def draw(self) -> None:
        self.screen.blit(self.background, (0, 0))
        if self.state == "menu":
            if self.menu_page == "advanced":
                hud.draw_advanced(self.screen, self.fonts, self.cfg,
                                  bot_profiles_for(self.cfg), self.advanced_sel,
                                  self.menu_world, hover_index=self.adv_hover,
                                  hover_back=self.hover_back)
            else:
                hud.draw_menu(self.screen, self.fonts, self.cfg, self.menu_sel,
                              self.time, self.menu_world, hover_index=self.menu_hover,
                              hover_advanced=self.hover_advanced)
        elif self.match is not None:
            finished = self.match.phase == "finished"
            self.match.draw(self.screen, overlays=not self.paused,
                            end_hover=self.action_hover if finished else None)
            if self.paused:
                hud.draw_pause(self.screen, self.fonts, hover_action=self.action_hover)
