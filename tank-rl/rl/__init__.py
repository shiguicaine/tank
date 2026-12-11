"""V3 强化学习模块：CNN + MLP + PPO + 课程学习 + 自博弈。

入口：
    rl.env.DuelEnv            单环境（Gymnasium 接口）
    rl.vec_env.VecDuelEnv     同进程向量化环境
    rl.policy.Policy          网络封装（训练 / 部署共用）
    rl.ppo.PPOTrainer         PPO 更新
    rl.curriculum.Curriculum  课程学习
    rl.selfplay.OpponentPool  自博弈快照池
    rl.neural_agent.NeuralAgent  把权重接回游戏
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_game_on_path() -> None:
    """让训练代码在「游戏 + 训练包」分离的目录结构下也能 import tankbattle。

    依次尝试：本包所在目录、同级的 tank-game-only/、上一级的 tank-game-only/、
    上一级目录，找到含 tankbattle 包的那个就插到 sys.path 最前面。
    """
    root = Path(__file__).resolve().parent.parent
    for cand in (root, root / "tank-game-only", root.parent / "tank-game-only", root.parent):
        if (cand / "tankbattle" / "__init__.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return


_ensure_game_on_path()

from .config import DEFAULT_CONFIG, RLConfig
from .curriculum import STAGES, Curriculum
from .env import DuelEnv
from .observation import VEC_DIM, ObsBuilder
from .policy import Policy
from .ppo import PPOTrainer, RolloutBuffer
from .selfplay import OpponentPool
from .vec_env import VecDuelEnv

__all__ = [
    "RLConfig", "DEFAULT_CONFIG", "DuelEnv", "VecDuelEnv", "Policy",
    "PPOTrainer", "RolloutBuffer", "Curriculum", "STAGES", "OpponentPool",
    "ObsBuilder", "VEC_DIM",
]
