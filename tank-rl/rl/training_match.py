"""训练用对局子类：兼容没有「事件流 / 炮弹 uid」的旧游戏版本。

本仓库的 `tankbattle/game.py` 自带：
- `Match.events`：("fire", slot, bullet)、("kill", victim, killer, bullet)、("bounce", slot, 1)
- `Bullet.uid`：每回合从 0 开始的炮弹编号

而 `本体修完bug/tank-game-only`（纯游戏修复版）没有这两样。训练奖励靠事件、
观测的炮弹槽靠 uid，所以这里用子类补齐：

- 游戏原生支持事件时原样透传（不会重复记录）；
- 不支持时自己记 fire / kill（bounce 不补，权重只有 0.01，可以忽略）。

训练侧统一用 `rl.headless.make_match()` 建局，业务代码不用关心游戏版本。
"""

from __future__ import annotations

from tankbattle.game import Match


class TrainingMatch(Match):
    """在旧版游戏上补出 events / bullet.uid 的 Match。"""

    def __init__(self, *args, **kwargs) -> None:
        # 原生版本在 Match.__init__ 里就赋值 self.events；用字节码名字表判断，
        # 这样不必真的跑一遍也能提前知道（__init__ 内部可能回调 begin_round）。
        self._native_events = "events" in Match.__init__.__code__.co_names
        self.events = []
        self._uid = 0
        super().__init__(*args, **kwargs)

    def begin_round(self) -> None:
        super().begin_round()
        if not self._native_events:
            self.events = []
        self._uid = 0

    def try_fire(self, tank):
        bullet = super().try_fire(tank)
        if bullet is None:
            return None
        if getattr(bullet, "uid", None) is None:
            bullet.uid = self._uid
            self._uid += 1
        if not self._native_events:
            self.events.append(("fire", tank.slot, bullet))
        return bullet

    def kill_tank(self, tank, bullet) -> None:
        killer = getattr(bullet, "owner", None) if bullet is not None else None
        super().kill_tank(tank, bullet)
        if not self._native_events:
            self.events.append(("kill", tank.slot, killer, bullet))
