"""自动化自测：场地、弹道、输入、AI、观战，并输出截图。

用法：python tools/selftest.py
截图写到 D:\\编程\\tankbattle\\screenshots（仅在工作目录内）。
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
import traceback

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "screenshots")
sys.path.insert(0, ROOT)

from tankbattle import hud  # noqa: E402
from tankbattle.agents import BotAgent, RandomAgent  # noqa: E402
from tankbattle.config import (  # noqa: E402
    ARENA,
    BULLET_RADIUS,
    MatchConfig,
    MAX_BOUNCES,
    TANK_RADIUS,
    WALL_THICK,
)
from tankbattle.entities import Bullet, simulate_bullet  # noqa: E402
from tankbattle.game import Game, Match  # noqa: E402
from tankbattle.maze import generate  # noqa: E402
from tankbattle.opponents import available_opponents  # noqa: E402

DT = 1.0 / 60.0
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        print(f"  FAIL  {name}  {detail}")
        failures.append(name)


def snapshot(surface: pygame.Surface, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    pygame.image.save(surface, path)
    print(f"  截图 -> {path}")


class FakeKeys:
    def __init__(self, keys=()):
        self.keys = set(keys)

    def __getitem__(self, key):
        return key in self.keys


def test_maze() -> None:
    print("[1] 场地生成：四角出生安全、全图连通、薄墙")
    bad_spawn = 0
    bad_link = 0
    bad_wall = 0
    wall_counts = []
    for seed in range(120):
        maze = generate(random.Random(seed))
        corners = [(0, 0), (maze.cols - 1, 0), (maze.cols - 1, maze.rows - 1), (0, maze.rows - 1)]
        for spawn in maze.spawns:
            if maze.circle_blocked(spawn, TANK_RADIUS + 2):
                bad_spawn += 1
        for i in range(len(corners)):
            for j in range(i + 1, len(corners)):
                if maze.path(corners[i], corners[j]) is None:
                    bad_link += 1
        for wall in maze.walls[4:]:
            if min(wall.w, wall.h) > WALL_THICK + 1:
                bad_wall += 1
        wall_counts.append(len(maze.walls) - 4)
    check("120 张地图出生点不卡墙", bad_spawn == 0, f"违例 {bad_spawn}")
    check("120 张地图四角两两可达", bad_link == 0, f"不通 {bad_link}")
    check("墙体都是薄墙", bad_wall == 0, f"违例 {bad_wall}")
    print(f"  每张地图墙段数 {min(wall_counts)}~{max(wall_counts)}，平均 "
          f"{sum(wall_counts) / len(wall_counts):.1f}")
    check("墙段数量合理", min(wall_counts) >= 12, f"最少 {min(wall_counts)}")


def test_bullet_bounce() -> None:
    print("[2] 炮弹弹墙：轨迹与寿命")
    game = Game(seed=5, mute=True)
    match = Match(game, MatchConfig(2, 0, 5), random.Random(5))
    maze = generate(random.Random(5))
    match.maze = maze
    match.phase = "live"
    start = maze.cell_center((maze.cols // 2, maze.rows // 2))
    assert not maze.circle_blocked(start, BULLET_RADIUS)
    bullet = Bullet(start, pygame.Vector2(1, 0.37).normalize(), match.tanks[0])
    max_bounces = 0
    bounced = False
    for _ in range(900):
        bullet.update(DT, match)
        max_bounces = max(max_bounces, bullet.bounces)
        if bullet.bounces > 0:
            bounced = True
        if bullet.dead:
            break
        match.particles.update(DT)
    check("炮弹发生过反弹", bounced)
    check("炮弹按寿命消失", bullet.dead, f"存活 {bullet.life:.2f}s")
    check("反弹次数在合理范围", 0 < max_bounces <= MAX_BOUNCES + 1,
          f"最大 {max_bounces}")
    check("炮弹位置仍在场地内", ARENA.inflate(30, 30).collidepoint(bullet.pos))

    # AI 预测弹道必须和引擎逐帧一致（短时域用来判断自伤/威胁）
    for tank in match.tanks:
        tank.alive = False
    start2 = maze.cell_center((maze.cols // 3, maze.rows // 2))
    direction = pygame.Vector2(0.8, 0.6)
    real = Bullet(start2, direction, match.tanks[0])
    predicted = simulate_bullet(maze, start2, direction, 2.0)
    worst = 0.0
    for i in range(120):
        real.update(DT, match)
        if real.dead:
            break
        idx = min(len(predicted) - 1, i + 1)
        px, py = predicted[idx][1], predicted[idx][2]
        worst = max(worst, (real.pos - pygame.Vector2(px, py)).length())
    check("AI 预测弹道与引擎逐帧一致", worst < 0.01, f"最大偏差 {worst:.3f}px")
    pygame.quit()


def test_human_input() -> None:
    print("[3] 键盘输入链路：前进 / 转向 / 开火")
    game = Game(seed=9, mute=True)
    match = Match(game, MatchConfig(2, 0, 5), random.Random(9))
    match.phase = "live"
    tank = match.tanks[0]
    start_pos = tank.pos.copy()
    start_angle = tank.angle

    keys = FakeKeys([pygame.K_w])
    for _ in range(20):
        match.update(DT, keys)
    moved = (tank.pos - start_pos).length()
    check("按 W 前进", moved > 12, f"位移 {moved:.1f}px")

    keys = FakeKeys([pygame.K_a])
    for _ in range(20):
        match.update(DT, keys)
    turned = abs(tank.angle - start_angle)
    check("按 A 原地转向", turned > 0.5, f"转了 {math.degrees(turned):.0f}°")

    # 炮口顶墙会哑火：先挪到场地中间、朝向一个可走的格子再开火
    center_cell = (match.maze.cols // 2, match.maze.rows // 2)
    tank.pos = match.maze.cell_center(center_cell)
    neighbors = match.maze.neighbors(center_cell)
    if neighbors:
        nxt = match.maze.cell_center(neighbors[0])
        tank.angle = math.atan2(nxt.y - tank.pos.y, nxt.x - tank.pos.x)
    tank.speed = 0.0
    keys = FakeKeys([pygame.K_SPACE])
    match.update(DT, keys)
    check("按空格开火", len(match.bullets) == 1, f"场上 {len(match.bullets)} 发")

    for _ in range(120):
        match.update(DT, keys)
    ok = all(not match.maze.circle_blocked(b.pos, BULLET_RADIUS - 0.1) for b in match.bullets)
    check("炮弹不会生成在墙体内", ok)
    pygame.quit()


def test_ui() -> None:
    print("[4] 菜单点击 / 窗口缩放映射 / 暂停界面")
    game = Game(seed=4, mute=True)
    game.draw()
    snapshot(game.screen, "01_menu.png")

    saved = (game.cfg.humans, game.cfg.bots, list(game.cfg.bot_profiles))
    game.cfg.humans, game.cfg.bots = 0, 4
    game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h,
                                         mod=0, unicode="", scancode=0))
    game.cfg.bot_profiles = ["expert", "base:easy", "advanced", "base:hard"]
    game.draw()
    snapshot(game.screen, "11_advanced.png")
    check("高级设置页可打开", game.menu_page == "advanced")
    game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE,
                                         mod=0, unicode="", scancode=0))
    check("高级设置页可返回", game.menu_page == "main")
    game.cfg.humans, game.cfg.bots, game.cfg.bot_profiles = saved

    panel, rows, start, advanced = hud.menu_geometry()
    game.handle_event(pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, button=1,
        pos=(rows[2].right - 40, rows[2].centery)))
    check("点击菜单箭头能改对手", game.cfg.profile == "base:hard", game.cfg.profile)

    game.handle_event(pygame.event.Event(
        pygame.VIDEORESIZE, w=1000, h=800, size=(1000, 800)))
    game.draw()
    game.present()
    vp = game.viewport
    check("缩放后画面保持比例", abs(vp.w / vp.h - 1280 / 800) < 0.01 and vp.w < 1280,
          f"viewport={tuple(vp)}")
    snapshot(game.window, "09_resized_window.png")
    wx = vp.x + start.centerx * vp.w / 1280
    wy = vp.y + start.centery * vp.h / 800
    game.handle_event(pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, button=1, pos=(round(wx), round(wy))))
    check("缩放后点击位置仍然正确", game.state == "match")
    check("对手随配置带进对局",
          game.match is not None and game.match.cfg.profile == "base:hard")

    game.paused = True
    game.draw()
    snapshot(game.screen, "07_pause.png")
    check("暂停界面可渲染", True)
    resume = hud.pause_buttons()[0][0]
    game.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                        pos=resume.center))
    check("暂停按钮可点击", game.paused is False)
    pygame.quit()


def test_difficulty() -> None:
    print("[5] 难度分档：困难应明显强于简单")
    game = Game(seed=1, mute=True)
    points = {"easy": 0, "hard": 0}
    for i in range(6):
        match = Match(game, MatchConfig(0, 0, 3), random.Random(900 + i),
                      agents={0: BotAgent("easy", 1), 1: BotAgent("hard", 2)},
                      headless=True)
        match.phase = "live"
        for _ in range(60 * 200):
            match.update(DT, None)
            if match.phase == "finished":
                break
        points["easy"] += match.tanks[0].score
        points["hard"] += match.tanks[1].score
    print(f"  6 场 1v1：简单 {points['easy']} 分 / 困难 {points['hard']} 分")
    check("困难明显强于简单", points["hard"] >= points["easy"] * 2 + 4,
          f"{points['hard']} vs {points['easy']}")
    pygame.quit()


def test_opponents() -> None:
    print("[6] 对手档案：基础 / 进阶 / 顶级")
    game = Game(seed=6, mute=True)
    keys = [op.key for op in available_opponents()]
    check("外部 AI 已注册", "advanced" in keys and "expert" in keys, ", ".join(keys))
    for op in available_opponents():
        match = Match(game, MatchConfig(1, 1, 3, op.key), random.Random(61),
                      headless=True)
        match.phase = "live"
        for _ in range(180):
            match.update(DT, None)
        check(f"{op.name} 能对局", match.round_no >= 1, op.key)

    # 观战（0 玩家）+ 每个电脑槽位单独等级
    game.cfg.humans = 0
    game.cfg.bots = 3
    game.cfg.target = 3
    game.cfg.bot_profiles = ["expert", "base:easy", "advanced"]
    game.start_match()
    labels = [t.ai_label for t in game.match.tanks]
    check("0 玩家进入观战", game.match.cfg.humans == 0 and game.spectate,
          f"humans={game.match.cfg.humans} spectate={game.spectate}")
    check("每个电脑槽位独立等级",
          labels == ["顶级 AI", "基础·简单", "进阶 AI"], str(labels))
    game.draw()
    snapshot(game.screen, "12_custom_levels.png")
    pygame.quit()


def test_settle_rule() -> None:
    print("[6] 最后存活者等待流弹")
    game = Game(seed=3, mute=True)

    match = Match(game, MatchConfig(0, 2, 3, "base:easy"), random.Random(41))
    match.phase = "live"
    match.tanks[1].alive = False
    match.update(DT, None)
    check("没有流弹时直接判胜", match.phase == "round_over"
          and match.winner is match.tanks[0])

    match = Match(game, MatchConfig(0, 2, 3, "base:easy"), random.Random(42))
    match.phase = "live"
    survivor, dead = match.tanks[0], match.tanks[1]
    dead.alive = False
    from tankbattle.entities import Bullet
    match.bullets.append(Bullet(survivor.pos + pygame.Vector2(90, 0),
                                pygame.Vector2(-1, 0.1), dead))
    match.update(DT, None)
    check("有流弹时进入等待阶段", match.phase == "settle")
    survivor.alive = False
    match.update(DT, None)
    check("被流弹打死判平局", match.phase == "round_over"
          and match.winner is None and match.round_reason == "stray")

    match = Match(game, MatchConfig(0, 2, 3, "base:easy"), random.Random(43))
    match.phase = "live"
    survivor, dead = match.tanks[0], match.tanks[1]
    dead.alive = False
    # 找一条前方没有墙的方向来放这发流弹：贴在墙角放的话它会立刻弹回来
    # 打中幸存者，这条用例就测不到「撑到流弹自然消失」了。
    direction = pygame.Vector2(1, 0)
    for deg in range(0, 360, 45):
        cand = pygame.Vector2(1, 0).rotate(deg)
        seg = simulate_bullet(match.maze, survivor.pos + cand * 90, cand, 0.6)
        if all(entry[-1] == 0 for entry in seg):
            direction = cand
            break
    stray = Bullet(survivor.pos + direction * 90, direction, dead)
    stray.life = 0.6
    match.bullets.append(stray)
    match.update(DT, None)
    for _ in range(60 * 4):
        match.update(DT, None)
        if match.phase != "settle":
            break
    check("撑过流弹后正常得分", match.winner is survivor and survivor.score == 1)
    pygame.quit()


def test_agent_hook() -> None:
    print("[8] 自定义 AI 接入点")
    game = Game(seed=12, mute=True)
    agents = {0: RandomAgent(1), 1: RandomAgent(2)}
    match = Match(game, MatchConfig(0, 0, 3), random.Random(12), agents=agents)
    match.phase = "live"
    start = [t.pos.copy() for t in match.tanks]
    max_moved = [0.0, 0.0]
    fired = 0
    for _ in range(300):
        before = len(match.bullets)
        match.update(DT, None)
        fired += max(0, len(match.bullets) - before)
        for i, (tank, p) in enumerate(zip(match.tanks, start)):
            max_moved[i] = max(max_moved[i], (tank.pos - p).length())
    check("agents 直接接管坦克", len(match.tanks) == 2 and all(t.is_bot for t in match.tanks))
    check("自定义 AI 能驱动坦克", min(max_moved) > 10, f"位移 {[round(m) for m in max_moved]}")
    check("自定义 AI 能开火", fired > 0, f"开了 {fired} 炮")

    # 四路 Agent 全接管（观战 / 神经网络混战的最小用法）
    match4 = Match(game, MatchConfig(0, 0, 3), random.Random(13),
                   agents={slot: RandomAgent(slot) for slot in range(4)})
    spawned = [t.alive for t in match4.tanks]
    check("四路 Agent 都能出生", len(match4.tanks) == 4 and all(spawned),
          f"tanks={len(match4.tanks)} alive={spawned}")
    match4.phase = "live"
    for _ in range(600):
        match4.update(DT, None)
    check("四路 Agent 对局可运行", match4.round_no >= 1)
    pygame.quit()


def test_spectate() -> None:
    print("[9] 观战模式启动")
    game = Game(seed=13, mute=True)
    game.start_spectate(4, 3)
    check("观战进入对局", game.state == "match" and game.match is not None)
    check("观战没有人类玩家", all(t.is_bot for t in game.match.tanks))
    for _ in range(240):
        game.update(DT)
    check("观战可运行", game.match.round_no >= 1)
    game.draw()
    snapshot(game.screen, "08_spectate.png")
    pygame.quit()


def test_bot_match() -> None:
    print("[10] 四电脑混战：完整跑完一场并抓关键帧")
    game = Game(seed=21, mute=True)
    match = Match(game, MatchConfig(0, 4, 3), random.Random(21))
    game.match = match
    game.state = "match"

    game.draw()
    snapshot(game.screen, "02_countdown.png")

    frames = 0
    live_frames = 0
    prev_round = 1
    prev_alive = sum(1 for t in match.tanks if t.alive)
    got_battle = False
    got_explosion = False
    got_banner = False
    got_result = False
    rounds_seen = 1
    wins = 0
    draws = 0
    prev_score_sum = 0
    settled = False
    pending_boom = 0

    deadline = 300.0
    while frames * DT < deadline:
        match.update(DT, None)
        frames += 1

        alive = sum(1 for t in match.tanks if t.alive)
        if alive < prev_alive and not got_explosion:
            pending_boom = 3
        prev_alive = alive
        if pending_boom:
            pending_boom -= 1
            if pending_boom == 0 and not got_explosion:
                game.draw()
                snapshot(game.screen, "04_explosion.png")
                got_explosion = True

        if match.phase == "live":
            live_frames += 1
            if live_frames == 150 and not got_battle:
                game.draw()
                snapshot(game.screen, "03_battle.png")
                got_battle = True

        if match.phase in ("round_over", "finished") and not settled:
            score_sum = sum(t.score for t in match.tanks)
            if score_sum > prev_score_sum:
                wins += 1
            else:
                draws += 1
            prev_score_sum = score_sum
            settled = True
        if match.round_no != prev_round:
            rounds_seen += 1
            prev_round = match.round_no
            settled = False
        if match.phase == "round_over" and not got_banner:
            game.draw()
            snapshot(game.screen, "05_round.png")
            got_banner = True
        if match.phase == "finished":
            game.draw()
            snapshot(game.screen, "06_result.png")
            got_result = True
            break

    total_score = sum(t.score for t in match.tanks)
    print(f"  模拟 {frames * DT:.1f}s，{wins + draws} 个回合（平局 {draws}），比分 " +
          ", ".join(f"{t.name}:{t.score}" for t in match.tanks))
    check("抓到战斗中画面", got_battle)
    check("抓到爆炸瞬间", got_explosion)
    check("抓到回合结算", got_banner)
    check("比赛能正常结束", got_result)
    check("有胜者且分数达标", match.winner is not None and match.winner.score >= match.target,
          f"胜利者 {match.winner.name if match.winner else None}")
    check("总得分等于分出胜负的回合数", total_score == wins,
          f"得分 {total_score} / 胜出回合 {wins}")
    check("回合计账无遗漏", wins + draws == rounds_seen,
          f"胜 {wins} + 平 {draws} / 共 {rounds_seen}")

    t0 = time.perf_counter()
    n = 120
    for _ in range(n):
        game.draw()
    cost = (time.perf_counter() - t0) / n * 1000
    print(f"  平均绘制耗时 {cost:.2f} ms/帧")
    check("绘制耗时低于 16ms", cost < 16.0, f"{cost:.2f} ms")
    pygame.quit()


def main() -> int:
    try:
        test_maze()
        test_bullet_bounce()
        test_human_input()
        test_ui()
        test_difficulty()
        test_opponents()
        test_settle_rule()
        test_agent_hook()
        test_spectate()
        test_bot_match()
    except Exception:
        traceback.print_exc()
        failures.append("运行异常")
    print()
    if failures:
        print(f"自测失败：{', '.join(failures)}")
        return 1
    print("全部自测通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
