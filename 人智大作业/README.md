# 坦克动荡 · Tank Trouble（Python / pygame）

经典弹墙坦克对战的复刻：薄墙迷宫、炮弹弹墙到消失、1~4 人同屏。
默认就是 1 人对 1 个电脑；把「电脑对手」调到 2 或 3 就是 1v2 / 1v3，把「玩家人数」加到 2~4 就是本地同屏对战。
把「玩家人数」调到 **0** 就是观战模式：全场都是电脑，结束自动续下一局。
地图和整体样式按经典坦克动荡做的，浅灰场地 + 深色细墙。
窗口可以随意拖大拖小（保持 16:10 比例、自动留边），也可以 `F11` 全屏；菜单用键盘或鼠标都能操作。

![对局](screenshots/03_battle.png)

## 运行

```bash
pip install -r requirements.txt
python main.py
```

可选参数：

```bash
python main.py --seed 7 --mute               # 固定地图种子 / 静音
python main.py --opponent base:hard          # 对手：基础人机某个难度 / advanced / expert
python main.py --spectate --bots 4           # 观战模式：四个电脑混战，结束自动续局
```

## 操作

| 玩家 | 转向 / 前后 | 开火 |
| --- | --- | --- |
| P1 | `W` `A` `S` `D` | `空格` |
| P2 | `方向键` | `Enter` / `右 Shift` |
| P3 | `I` `J` `K` `L` | `U` / `O` |
| P4 | `小键盘 8 4 5 6`（或 `T F G H`） | 小键盘 `0`（或 `B`） |

菜单里 `↑↓` 选行、`←→` 调人数难度和分数、`Enter` 开打，也可以直接用鼠标点选和点箭头。
对局中 `Esc` 暂停、`R` 重开、`Backspace` 回菜单、`M` 静音、`F11` 全屏。
暂停和结算界面都有可点的按钮。

## 玩法

- 每回合随机生成一张薄墙迷宫，四角出生，坦克朝向最近的可走方向。
- 炮弹打墙会一直反弹，靠约 8 秒的寿命消失（没有硬性反弹次数上限）；弹道也能打到自己人。
- 经典弹夹：同时最多 5 发，子弹都消失后才能重新装填；没有长射击冷却。
  （百度百科对《坦克动荡2》的描述就是“子弹只有 5 发，发射出去的子弹消失后才能装填，7～8s 消失”。）
- 最后一名存活者要等流弹飞完（约 2.4 秒）；如果它被流弹打死，本回合算平局。
- 碰撞箱按「车体 + 炮管」的矩形算：炮管顶到墙就别想再往前开，坦克会提前约 21px 停下；
  原地转向时炮管也会被墙挡住，贴墙转不动时会自动往外让一点点再转，炮管任何时刻都不会插进墙里。
  子弹命中判定仍然按原来的圆形算。
- 炮口离墙不到 10px 时不开火，免得炮弹出膛就撞墙弹回来打到自己。
- 参数按经典 Flash 版和常见复刻的比例校准（官方没有公开具体数值）：坦克 128px/s、转向约 180°/s、
  炮弹约 1.5 倍坦克速度、炮弹寿命“几秒”。参考
  [pbsinclair42/TankTrouble](https://github.com/pbsinclair42/TankTrouble)、
  [tanktrouble.org](https://tanktrouble.org/) 与
  [坦克动荡2 百度百科](https://baike.baidu.com/item/%E5%9D%A6%E5%85%8B%E5%8A%A8%E8%8D%A12/16895446)。
- 只剩一方时先进入“等待流弹”阶段，撑过去才得分；被流弹带走则本回合平局。
- 单回合 60 秒上限，超时按平局处理，避免观战的时候卡在一个僵局里。
- 先到设定分数（3 / 5 / 7）赢下整场。

## 对手

菜单里「电脑水平」可以换对手，坦克属性完全一样，差别只在 AI 的决策：

![对手选择](screenshots/10_ai_levels.png)

- **基础人机·简单 / 普通 / 困难**：规则型 AI（`tankbattle/ai.py`）。难度只调反应、预判、瞄准和射击节奏。
- **进阶 AI / 顶级 AI**：独立优化的算法 AI（`tankbattle/ai_advanced.py` / `ai_expert.py`），
  会做弹道解算、借墙冷枪、来袭炮弹规避和走位规划。瞄准的提前量会把
  「子弹飞行时间 + 自己转到位的时间」一起算进去，敌人位置按当前速度外推。
  最新一版还补了：开火前按时间轴复现自身走位、把**自己的在飞炮弹**也当威胁、
  最后一辆坦克在 settle 阶段会主动躲流弹、炮口被墙挡住时宁可哑火也不贴脸生成。

  当前实测（8s 寿命、5 发弹夹版本）：4 个顶级混战每车每场自杀约 0.38 次；
  混合局（顶级/进阶/基础困难/基础简单）6 场，顶级 5 冠 16 分、进阶 1 冠 7 分；
  1v1 对「基础·困难」4 场全胜（12:2）。

  单步开销：顶级 AI 平均约 0.4ms、p99 约 1.7ms；进阶约 0.7ms、p99 约 2.6ms。
  4 个 AI 同屏整帧 p99 约 5ms，60fps 够用。

`MatchConfig.profile` 取值 `base:easy` / `base:normal` / `base:hard` / `advanced` / `expert`，
它是新电脑槽位的默认水平。也可以用 `--opponent expert` 直接指定。想换强度可以跑基准：

```bash
python tools/bot_bench.py --a base:hard --b expert --matches 10 --target 5
```

它会交换出生角、打印比分与胜率，适合以后比较各种算法。

## 高级设置

主菜单按 `H`（或点「高级设置」）可以给每个电脑槽位单独选 AI 水平：
B1 顶级 AI、B2 基础·简单、B3 进阶 AI 这样混着打都行，HUD 里每个电脑的等级也会标出来。
设置存在 `MatchConfig.bot_profiles` 里（列表，最多 4 个），不足的部分用默认 `profile` 补。

![高级设置](screenshots/11_advanced.png)

## 地图与样式

- 场地按 19×11 的粗网格生成：先 DFS 挖出连通迷宫，再随机打通约 18% 的墙形成环路，
  另外挖几个 2×2 小房间给弹道留空间。
- 走廊约 65px，坦克直径 28px，墙厚 7px，外框 10px；坦克/走廊的比例接近经典版。
- 浅灰底 + 深灰细墙 + 很淡的网格线，坦克带履带和炮管，头顶有小名牌，方便观战认人。
- 每回合重开都会换图，四角出生点保证不在墙里、彼此可达。
- 内置电脑会按格子 BFS 寻路，看到人就停下对射；贴脸卡拐角时会倒车打破僵局；
  更高难度会按目标速度做提前量瞄准，还会检查自己的弹墙弹道避免自杀。

## 接入自己的 AI（为观战 / 神经网络混战准备）

引擎和画面是分开的：`Match` 负责全部逻辑，`Match.draw` 只负责画。
给某个槽位塞一个 `Agent` 就能接管那辆坦克，槽位 0~3 对应 P1~P4。

```python
import random
from tankbattle.agents import Agent
from tankbattle.config import MatchConfig
from tankbattle.entities import InputState
from tankbattle.game import Game, Match


class MyAgent(Agent):
    def act(self, match, tank, dt):
        # 这里换成你的算法 / 神经网络推理
        return InputState(up=True, fire=True)


game = Game(seed=1)
match = Match(
    game,
    MatchConfig(humans=0, bots=0, target=5),
    random.Random(1),
    agents={0: MyAgent(), 1: MyAgent(), 2: MyAgent(), 3: MyAgent()},
)
game.match = match
game.state = "match"
game.run()
```

无窗口跑训练循环：

```python
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

match = Match(game, MatchConfig(0, 0, 5), random.Random(0), agents=agents, headless=True)
match.phase = "live"
for _ in range(10_000):
    match.update(1.0 / 60.0, None)     # 固定步长，输入来自 agents
    if match.phase == "round_over":
        match.update(1.0 / 60.0, None)
```

可读的状态：

- `match.tanks`：`pos` `angle` `speed` `alive` `cooldown` `flash` `score` `kills` `deaths`
- `match.bullets`：`pos` `vel` `owner` `bounces`
- `match.maze`：`cols` `rows` `cell_w` `cell_h` `east` / `south`（格子连通表）、
  `walls`、`cell_at()`、`cell_center()`、`neighbors()`、`path()`、`line_clear()`
- `match.phase` / `phase_t` / `round_no` / `time`

`headless=True` 时不生成场地图层，实测单步约 0.08ms（2 辆坦克，约 220 倍实时）。
内置电脑也可以直接当一个 Agent 用（带难度）：

```python
from tankbattle.agents import BotAgent

agents = {0: BotAgent("hard"), 1: MyAgent(), 2: BotAgent("easy")}
```

`tools/agents_demo.py` 是一个四路自定义 Agent 的开窗观战示例。
之后想接强化学习，直接在 `Agent.act` 里返回 `InputState`、用上面的状态自己拼观测就行。

## 代码结构

```
main.py                 入口与命令行参数
tankbattle/config.py    窗口、手感、配色、键位
tankbattle/maze.py      迷宫生成、格子连通、碰撞查询
tankbattle/entities.py  坦克 / 炮弹 / 粒子 / 碰撞
tankbattle/ai.py        基础人机（寻路 + 对射，三档难度）
tankbattle/ai_advanced.py  进阶 AI（弹道预判 + 借墙 + 闪避）
tankbattle/ai_expert.py    顶级 AI（弹道搜索 + 规避 + 走位规划）
tankbattle/agents.py    外部 AI 接入基类
tankbattle/opponents.py 对手档案（基础/进阶/顶级自动注册）
tankbattle/hud.py       场地、HUD、菜单、结算画面
tankbattle/game.py      对局逻辑（Match）与主循环（Game）
tankbattle/audio.py     程序化合成音效，无素材依赖
tankbattle/fonts.py     中文字体查找
tools/selftest.py       自动化自测 + 截图
tools/agents_demo.py    自定义 Agent 观战示例
tools/bot_bench.py      1v1 AI 基准测试（交换出生、统计胜率）
screenshots/            自测产出的截图
```

## 自测

```bash
python tools/selftest.py
```

覆盖：120 张地图的出生点安全 / 四角连通 / 薄墙校验、炮弹反弹与寿命、键盘输入链路、
鼠标点选与窗口缩放映射、暂停/结算按钮、高级设置页、对手档案切换、基础人机难度分档、
零玩家观战 + 每槽独立等级、自定义 Agent 接入、四电脑完整打完一场，
最后把关键画面存到 `screenshots/`。

## 已知边界

- 只有本地同屏，没有联网对战。
- 基础人机是规则型 AI；进阶/顶级是启发式算法 AI，不是学习型。神经网络混战留给 `agents.py` 的接口。
- 没有镜头跟随和回放，适合一屏看完的 4 人对局。
- 音效是代码合成的，风格比较简陋，但不依赖任何素材文件。
