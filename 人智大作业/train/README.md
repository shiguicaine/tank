# 训练坦克 AI

这里是一套从零训练「学习型 AI」的强化学习工具（PyTorch + PPO）。训练好的模型会被
`tankbattle/learned.py` 加载，并作为菜单里的「学习型 AI」对手出现。

## 目录

| 文件 | 作用 |
| --- | --- |
| `env.py` | 无头 1v1 环境：不渲染、不发声、按帧推进，一个决策重复 4 帧 |
| `model.py` | 策略网络（MLP，观测 51 维 → 5 个按键的概率 + 状态价值） |
| `ppo.py` | PPO 的采样缓冲、GAE 和裁剪目标 |
| `train.py` | 训练入口：并行采样、评估、保存 |
| `eval.py` | 用训练好的模型和指定对手跑若干回合，统计胜率 |

游戏的接入点是 `tankbattle/agents.py` 的 `Agent.act(match, tank, dt) -> InputState`，
环境把学习中的智能体放在槽位 0，对手（规则 AI）放在槽位 1。

## 观测与动作

- **观测（51 维，己方车体坐标系）**：自身速度/开火冷却、对手相对位置与速度、
  距离、是否看得见、威胁值、场上子弹数与最近 4 发子弹的 6 维信息、16 条射线到墙的距离。
- **动作（5 维，各自独立）**：前进 / 后退 / 左转 / 右转 / 开火。
- **奖励**：击杀 +1、被击杀 -1、赢下回合再 +1、每步 -0.001、
  视野内车头朝向对手时每步最多 +0.01。回合超时按平局处理。

## 怎么用

先热身几分钟，确认流程和胜率在涨：

```bash
python train/train.py --minutes 5 --opponents base:easy --out models/ppo_dev.pt
```

正式训练（这里 60 分钟只是示例，时间越长越强）：

```bash
python train/train.py --minutes 60 --envs 8 \
    --opponents base:easy,base:normal \
    --eval-opponents base:easy,base:normal,base:hard \
    --out models/ppo_bot.pt
```

训练日志会实时打印：步数、每秒步数、平均回报、训练对手上的胜率、回合长度，
以及每隔一段时间对评估对手的胜率。模型保存在 `models/` 下。

想接着上一次继续训练：

```bash
python train/train.py --resume models/ppo_bot.pt --minutes 30 --out models/ppo_bot.pt
```

单独评估：

```bash
python tools/bot_bench.py --a learned --b base:normal --matches 10 --target 5
```

`tools/bot_bench.py` 里的 `learned` 默认读取 `models/ppo_bot.pt`，也可以用环境变量
`TANK_MODEL` 指定别的模型文件。

## 训练效果参考

| 模型 | 训练对手 | 评估 vs base:easy | 评估 vs base:normal | 评估 vs base:hard |
| --- | --- | --- | --- | --- |
| `models/ppo_v2.pt` | easy + normal | 见训练日志 | 见训练日志 | — |

（表格在每次训练后按日志补充。）

## 调参提示

- 打不过 `base:normal` 时，先把 `--opponents base:easy` 单独练到 60% 以上再混入 normal。
- 想继续变强可以加长训练时间、增加环境数量（`--envs 16`）、或调低学习率续训（`--lr 1e-4`）。
- 回合数上限、帧重复等常量在 `train/env.py` 顶部（`FRAME_SKIP`、`MAX_STEPS`）。
