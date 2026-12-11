"""Gymnasium 兼容层。

有 gymnasium 时直接用官方的空间与 Env 基类；没装时用这里的极简替身，
保证仓库在只装了 pygame/numpy 的机器上也能跑环境自检与推理。
"""

from __future__ import annotations

import numpy as np

try:                                    # pragma: no cover - 取决于环境
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    GYM_AVAILABLE = True
    Env = _gym.Env
    Box = _spaces.Box
    Discrete = _spaces.Discrete
    Dict = _spaces.Dict
except Exception:                       # pragma: no cover
    GYM_AVAILABLE = False

    class Space:
        shape: tuple = ()

        def sample(self):
            raise NotImplementedError

        def contains(self, x) -> bool:
            return True

    class Box(Space):
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = tuple(np.broadcast(self.low, self.high).shape)
            self.dtype = dtype

        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, x) -> bool:
            x = np.asarray(x)
            return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    class Discrete(Space):
        def __init__(self, n: int, seed=None):
            self.n = int(n)
            self.shape = ()
            self._rng = np.random.default_rng(seed)

        def sample(self):
            return int(self._rng.integers(self.n))

        def contains(self, x) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    class Dict(Space):
        def __init__(self, spaces: dict):
            self.spaces = dict(spaces)
            self.shape = ()

        def sample(self):
            return {k: s.sample() for k, s in self.spaces.items()}

        def contains(self, x) -> bool:
            return all(k in x and s.contains(x[k]) for k, s in self.spaces.items())

    class Env:
        observation_space = None
        action_space = None

        def reset(self, *, seed=None, options=None):
            raise NotImplementedError

        def step(self, action):
            raise NotImplementedError

        def close(self) -> None:
            pass


__all__ = ["GYM_AVAILABLE", "Env", "Box", "Discrete", "Dict"]
