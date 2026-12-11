"""V3 模块的冒烟测试：不训练，只验证形状、接口、奖励与一次最小 PPO 更新。

运行：
    python -m unittest tests.test_rl_smoke -v
"""

from __future__ import annotations

import math
import os
import random
import unittest

import pygame

import numpy as np

from rl.action import N_ACTIONS, decode, encode, to_input
from rl.config import RLConfig, VEC_DIM
from rl.curriculum import Curriculum
from rl.env import DuelEnv
from rl.headless import make_match
from rl.observation import ObsBuilder
from rl.policy import Policy
from rl.reward import RewardShaper
from rl.ppo import PPOTrainer, RolloutBuffer
from tankbattle.agents import Agent
from tankbattle.config import MatchConfig
from tankbattle.entities import InputState


class _Still(Agent):
    def act(self, match, tank, dt):
        return InputState()


class TestAction(unittest.TestCase):
    def test_roundtrip(self):
        for a in range(N_ACTIONS):
            m, t, f = decode(a)
            self.assertEqual(encode(m, t, f), a)
            inp = to_input(a)
            self.assertIsInstance(inp, InputState)

    def test_mapping(self):
        self.assertTrue(to_input(6).up)          # move=1, turn=0, fire=0
        self.assertTrue(to_input(0).up is False)
        self.assertTrue(to_input(12).down)       # move=2
        self.assertTrue(to_input(2).left)        # turn=1
        self.assertTrue(to_input(5).right and to_input(5).fire)  # move0,turn2,fire1


class TestHeadless(unittest.TestCase):
    def test_match_runs(self):
        match = make_match(MatchConfig(humans=0, bots=0, target=1), agents={0: _Still(), 1: _Still()}, seed=3)
        for _ in range(30):
            match.update(1 / 60)
        self.assertEqual(len(match.tanks), 2)
        self.assertIn(match.phase, ("live", "settle", "round_over", "countdown"))


class TestObservation(unittest.TestCase):
    def test_shapes(self):
        match = make_match(MatchConfig(humans=0, bots=0, target=1),
                           agents={0: _Still(), 1: _Still()}, seed=4)
        for _ in range(5):
            match.update(1 / 60)
        obs = ObsBuilder().build(match, match.tanks[0])
        self.assertEqual(obs["map"].shape, (5, 100, 160))
        self.assertEqual(obs["map"].dtype, np.float32)
        self.assertEqual(obs["vec"].shape, (VEC_DIM,))
        self.assertTrue(np.all((obs["map"] >= 0) & (obs["map"] <= 1)))
        self.assertTrue(np.all(np.isfinite(obs["vec"])))
        self.assertGreater(float(obs["map"][0].sum()), 0.0)   # 有墙

    def test_threat_points_at_me(self):
        match = make_match(MatchConfig(humans=0, bots=0, target=1),
                           agents={0: _Still(), 1: _Still()}, seed=4)
        match.maze.walls = [pygame.Rect(0, 0, 8, 8)]   # 空旷场地，保证有视线
        match.phase = "live"
        t0, t1 = match.tanks
        t0.pos = pygame.Vector2(400, 400)
        t0.angle = 0.0
        t1.pos = pygame.Vector2(700, 400)
        t1.angle = math.pi                # 车头朝左，正对着我
        vec = ObsBuilder().build(match, t0)["vec"]
        self.assertGreater(float(vec[18]), 0.9)   # 9 自身 + 敌人块最后一项

    def test_bullet_slots_follow_uid(self):
        match = make_match(MatchConfig(humans=0, bots=0, target=1),
                           agents={0: _Still(), 1: _Still()}, seed=6)
        match.maze.walls = [pygame.Rect(0, 0, 8, 8)]   # 别让炮口被挡
        match.phase = "live"
        t0 = match.tanks[0]
        t0.cooldown = 0.0
        b0 = match.try_fire(t0)
        self.assertIsNotNone(b0)
        self.assertEqual(b0.uid, 0)
        t0.cooldown = 0.0
        b1 = match.try_fire(t0)
        self.assertEqual(b1.uid, 1)
        vec = ObsBuilder().build(match, t0)["vec"]
        base = 19                          # 9 自身 + 10 敌人
        self.assertTrue(np.any(vec[base:base + 6] != 0))       # uid 0 在 0 号槽
        self.assertTrue(np.any(vec[base + 6:base + 12] != 0))  # uid 1 在 1 号槽
        self.assertFalse(np.any(vec[base + 12:base + 60] != 0))  # 其余槽位为空


class TestReward(unittest.TestCase):
    """奖励规则：开火成本调低、对手自杀胜利减半、折线击杀加成。"""

    def test_fire_is_cheap(self):
        sh = RewardShaper(RLConfig().env.reward, 0)
        sh.reset(0.0)
        reward, stats = sh.events([("fire", 1, object())])
        self.assertAlmostEqual(reward, -0.005)
        self.assertEqual(stats["shots"], 1)

    def test_bounce_rewards_first_bounce_only(self):
        sh = RewardShaper(RLConfig().env.reward, 0)
        sh.reset(0.0)
        r, _ = sh.events([("bounce", 0, 1)])
        self.assertAlmostEqual(r, 0.01)
        r, _ = sh.events([("bounce", 0, 2)])   # 第二次反弹不再给
        self.assertAlmostEqual(r, 0.0)
        r, _ = sh.events([("bounce", 1, 1)])   # 对手的炮弹不给我加分
        self.assertAlmostEqual(r, 0.0)

    def test_bank_kill_bonus(self):
        sh = RewardShaper(RLConfig().env.reward, 0)
        sh.reset(0.0)

        class _B:
            bounces = 2

        r, stats = sh.events([("kill", 1, 0, _B())])
        self.assertAlmostEqual(r, 3.0)          # 击杀 +2、折线 +1
        self.assertEqual(stats["kills"], 1)

    def test_win_by_opponent_suicide_is_halved(self):
        sh = RewardShaper(RLConfig().env.reward, 0)
        sh.reset(0.0)
        sh.events([("kill", 1, None, None)])    # 对手自杀
        self.assertAlmostEqual(sh.terminal(0, "wipe"), 4.0)
        sh.reset(0.0)
        self.assertAlmostEqual(sh.terminal(0, "wipe"), 10.0)


class TestEnv(unittest.TestCase):
    def test_random_rollout(self):
        cfg = RLConfig()
        env = DuelEnv(cfg, opponent="base:easy", seed=11)
        obs, info = env.reset()
        self.assertEqual(obs["map"].shape, (5, 100, 160))
        # 随机槽位：学习者和对手各占一边，tank 必须跟着槽位走
        self.assertIn(env.slot, (0, 1))
        self.assertIs(env.match.tanks[env.slot], env.tank)
        self.assertIs(env.match.agents[env.slot], env.agent)
        rng = random.Random(0)
        total = 0.0
        for _ in range(40):
            action = rng.randrange(N_ACTIONS)
            obs, reward, done, truncated, info = env.step(action)
            total += reward
            self.assertTrue(np.isfinite(reward))
            if done:
                self.assertIn(info["outcome"], ("win", "draw", "lose"))
                obs, info = env.reset()
        self.assertTrue(np.isfinite(total))


class TestNetwork(unittest.TestCase):
    def test_forward_and_act(self):
        cfg = RLConfig()
        policy = Policy(cfg.net, map_shape=(5, 100, 160), vec_dim=VEC_DIM, device="cpu")
        obs = {
            "map": np.zeros((5, 100, 160), dtype=np.float32),
            "vec": np.zeros((VEC_DIM,), dtype=np.float32),
        }
        action, logp, value, entropy = policy.act(obs)
        self.assertTrue(0 <= action < N_ACTIONS)
        self.assertTrue(np.isfinite(logp) and np.isfinite(value) and entropy >= 0)
        acts, logps, values = policy.act_batch([obs, obs])
        self.assertEqual(acts.shape, (2,))
        self.assertEqual(values.shape, (2,))
        self.assertTrue(policy.n_params() > 100_000)


class TestPPO(unittest.TestCase):
    def test_min_update(self):
        cfg = RLConfig()
        cfg.ppo.batch_size = 8
        cfg.ppo.epochs = 2
        policy = Policy(cfg.net, map_shape=(5, 100, 160), vec_dim=VEC_DIM, device="cpu")
        env = DuelEnv(cfg, opponent="base:easy", seed=5)
        buf = RolloutBuffer(8, 1, (5, 100, 160), VEC_DIM)
        obs, _ = env.reset()
        for _ in range(8):
            actions, logps, values = policy.act_batch([obs])
            next_obs, reward, done, _, _ = env.step(int(actions[0]))
            buf.add([obs], actions, logps, values, np.array([reward]), np.array([float(done)]))
            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs
        last = policy.values([obs])
        buf.compute(last, cfg.ppo.gamma, cfg.ppo.gae_lambda)
        trainer = PPOTrainer(policy, cfg.ppo)
        stats = trainer.update(buf)
        self.assertTrue(np.isfinite(stats["policy_loss"]))
        self.assertTrue(np.isfinite(stats["value_loss"]))
        self.assertGreater(stats["entropy"], 0.0)


class TestCurriculum(unittest.TestCase):
    def test_stages(self):
        cur = Curriculum()
        self.assertEqual(cur.stage_index(0), 0)
        self.assertEqual(cur.stage_index(200_000), 1)
        self.assertEqual(cur.stage_index(500_000), 2)
        self.assertEqual(cur.stage_index(1_200_000), 3)
        self.assertEqual(cur.stage_index(9_000_000), 4)
        spec = cur.sample(0)
        self.assertIn(spec, ("random", "base:easy"))
        # 池为空时回退到 advanced
        cur.pool = None
        self.assertEqual(cur.sample(2_000_000), "advanced")


if __name__ == "__main__":
    unittest.main(verbosity=2)
