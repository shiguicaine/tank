"""V3 强化学习模块的默认配置（CNN + MLP + PPO + 课程学习 + 自博弈）。

数值来源：课程方案「第二节 3.3 / 4.3 / 4.4 / 6.2」中的初始推荐值，
都集中在 dataclass 里，训练脚本和配置 JSON 会覆盖这里的默认值。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# 场地是 1280×800，这里用 8px 一个格子，正好 160×100，比方案里的 88×152 更保真。
MAP_CELL = 8.0
MAP_H = 100
MAP_W = 160
MAP_CHANNELS = 5        # 墙 / 己方坦克 / 敌方坦克 / 己方炮弹 / 敌方炮弹

# MLP 分支的固定长度：9 自身 + 10 敌人 + 10 发炮弹槽×6 + 1 数量 + 16 射线 + 6 回合
# 具体字段见 rl/observation.py 的 build_vector，两边必须同步。
VEC_DIM = 102


@dataclass
class EnvConfig:
    """单局环境参数。"""

    frame_skip: int = 3            # 每个决策重复 3 个物理帧（≈20Hz）
    dt: float = 1.0 / 60.0
    map_channels: int = MAP_CHANNELS
    map_h: int = MAP_H
    map_w: int = MAP_W
    cell: float = MAP_CELL
    skip_countdown: bool = True    # 训练时跳过 2.4 秒倒计时
    target: int = 1                # 每局只打一回合，打满得分即结束
    seed: int | None = None
    reward: "RewardConfig" = field(default_factory=lambda: RewardConfig())


@dataclass
class RewardConfig:
    """奖励权重（方案 4.4 的初始值，未做调参）。"""

    win: float = 10.0
    win_self_kill: float = 4.0     # 对手自己撞死/被自己炮弹打死：胜利但奖励减半
    lose: float = -10.0
    draw: float = -1.0
    kill: float = 2.0              # 击毁对手
    kill_bank: float = 1.0         # 折线击杀（炮弹至少弹过一次墙）的额外奖励
    bounce: float = 0.01           # 自己的炮弹第一次撞墙反弹（鼓励尝试折线）
    death: float = -2.0            # 被击毁
    self_kill: float = -2.0        # 被自己的炮弹击毁，额外惩罚
    fire: float = -0.005           # 每发炮弹的消耗（调低，鼓励开火）
    wall: float = -0.02            # 顶墙空转
    step: float = -0.001           # 每个决策步
    shaping: float = 0.5           # 势函数奖励塑形的 λ
    shape_scale: float = 40.0      # 路径距离（格）归一化尺度


@dataclass
class PPOConfig:
    """PPO 超参数（方案 6.2）。"""

    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    epochs: int = 10
    batch_size: int = 256
    rollout: int = 1024            # 每个环境每次更新的步数
    max_grad: float = 0.5
    envs: int = 8
    total_steps: int = 1_000_000   # 首轮预算；完整训练 5M~20M
    device: str = "auto"           # auto / cpu / cuda
    seed: int = 7


@dataclass
class NetConfig:
    """双分支网络结构（方案 3.1 / 3.2）。"""

    cnn_out: int = 128
    mlp_out: int = 128
    hidden: int = 64
    n_actions: int = 18


@dataclass
class CurriculumConfig:
    """课程学习（方案第六节）：按累计环境步数切换对手池。"""

    enabled: bool = True
    # (起始步数, 名称, 对手权重)；对手权重见 rl/curriculum.py 的 STAGES
    stage_steps: tuple[int, ...] = (0, 150_000, 450_000, 1_000_000, 2_500_000)


@dataclass
class SelfPlayConfig:
    """自博弈对手池（方案 6.1）。"""

    enabled: bool = True
    snapshot_every: int = 25       # 每多少次 PPO 更新存一个快照
    pool_size: int = 8
    # 抽样权重：最近模型 / 较早模型 / 困难与进阶 / 随机与基础
    weights: tuple[float, float, float, float] = (0.40, 0.25, 0.20, 0.15)


@dataclass
class RLConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    net: NetConfig = field(default_factory=NetConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RLConfig":
        def sub(tp, d):
            return tp(**{k: v for k, v in d.items() if k in tp.__dataclass_fields__})

        return cls(
            env=sub(EnvConfig, data.get("env", {})),
            ppo=sub(PPOConfig, data.get("ppo", {})),
            net=sub(NetConfig, data.get("net", {})),
            curriculum=sub(CurriculumConfig, data.get("curriculum", {})),
            selfplay=sub(SelfPlayConfig, data.get("selfplay", {})),
        )


DEFAULT_CONFIG = RLConfig()
