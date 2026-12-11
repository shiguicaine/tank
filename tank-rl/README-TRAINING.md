# 训练包（V3 · CNN+MLP+PPO）

这是《坦克动荡》的 V3 强化学习训练代码，**只含训练侧**，不含游戏本体。
游戏本体在隔壁 `tank-game-only/`（纯游戏修复版）。两者配合使用：

```
本体修完bug/
├─ tank-game-only/     游戏本体（main.py + tankbattle/）
└─ tank-rl/            本训练包（rl/ scripts/ configs/ tests/）
```

训练包通过 `rl/__init__.py` 自动把 `../tank-game-only` 加进 `sys.path`，
所以不用手动设 PYTHONPATH，在 `tank-rl/` 目录里直接跑命令即可。

## 环境

- Windows + Python 3.10+（开发环境是 3.14）
- 依赖：`pip install -r requirements-rl.txt`
  （torch、numpy、pygame-ce；训练本身不用窗口）

## 常用命令

```bash
# 冒烟测试（交付前必须全绿，约 1～2 分钟）
python -m unittest tests.test_rl_smoke -v

# 训练：默认读 configs/ppo_v3.json（CPU 预算）
python scripts/train_ppo.py --steps 300000 --envs 8

# 断点续训：从权重里读回累计步数
python scripts/train_ppo.py --resume models/ppo_v3.pt --steps 1000000

# 评估胜率
python scripts/evaluate.py --model models/ppo_v3.pt --episodes 200

# 观战（需要窗口）
python scripts/play.py --model models/ppo_v3.pt
```

产物默认写 `models/ppo_v3.pt`，训练日志写 `logs/train_v3.csv`（可直接用 Excel 打开）。

## 观测与动作（改之前先看）

- 观测：`rl/observation.py`
  - 图像 `5×100×160`：墙 / 己方 / 敌方 / 己方弹 / 敌方弹
  - 向量 `102` 维：状态 12 + 10 个固定炮弹槽 × 6 + 16 条射线 30（`rl/config.py` 的 `VEC_DIM`）
  - 炮弹槽用 `bullet.uid % 10` 固定；旧游戏没有 uid 时由 `rl/training_match.py` 补
- 动作：`rl/action.py` 的 `Discrete(18)`；物理 60Hz、决策 20Hz（`frame_skip=3`）
- 奖励：`rl/reward.py`，权重在 `rl/config.py:RewardConfig`
- 课程：`rl/curriculum.py` 五阶段（基础 AI → 进阶 → 专家 → 历史模型 → 自博弈）
- 自博弈：`rl/selfplay.py` 的 `OpponentPool`，快照存 `checkpoints/pool/`

**改观测/动作/奖励都要重新训练**；权重里存了 `map_shape` 和 `vec_dim`，
加载时会按存档重建网络。

## 与游戏本体的衔接

- 本包附带 `rl/training_match.py`：`本体修完bug/tank-game-only` 的 `Match`
  没有事件流（`events`）和炮弹 `uid`，这个子类会补上（fire/kill），
  原生支持时原样透传，所以两版游戏都能训。
- 旧游戏没有 `bounce` 事件，`RewardConfig.bounce`（0.01）在旧版上不生效，影响很小。
- 想直接给游戏装上模型：把 `models/ppo_v3.pt` 放进游戏根目录的 `models/`，
  菜单里的「学习型 AI」就会加载它（缺文件或缺 torch 时退回基础·普通）。

## 目录

| 路径 | 作用 |
| --- | --- |
| `rl/env.py` | Gymnasium 环境（`terminated` 只在回合结算时置位） |
| `rl/vec_env.py` | 同进程向量化环境（自动重置） |
| `rl/headless.py` | 无窗口对局上下文 |
| `rl/observation.py` | 图像 + 102 维向量观测 |
| `rl/action.py` | 18 个离散动作 |
| `rl/reward.py` | 事件 → 奖励、势函数塑形、GAE |
| `rl/features.py` | 双分支网络（CNN + MLP） |
| `rl/policy.py` | 推理封装、权重存取（原子保存） |
| `rl/ppo.py` | PPO / GAE / 缓冲区（图像按 uint8 存，省内存） |
| `rl/curriculum.py` | 五阶段课程与对手选择 |
| `rl/selfplay.py` | 历史快照池 |
| `rl/gate.py` | 达标门槛（规则 AI ≥ 90%、自博弈 ≥ 80%） |
| `rl/neural_agent.py` | 把权重接回游戏的 Agent |
| `rl/training_match.py` | 兼容层：给旧版游戏补事件流 / 炮弹 uid |
| `scripts/` | train_ppo / evaluate / play / gate |
| `configs/` | `ppo_v3.json`（CPU）、`ppo_v3_full.json`（GPU） |
