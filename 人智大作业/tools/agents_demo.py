"""自定义 Agent 演示：四个坦克全部交给外部 AI，观战用。

运行：python tools/agents_demo.py
"""

from __future__ import annotations

import os

import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402

from tankbattle.agents import RandomAgent  # noqa: E402
from tankbattle.config import FPS, MatchConfig  # noqa: E402
from tankbattle.game import Game, Match  # noqa: E402

TARGET = 5


def new_match(game: Game) -> Match:
    agents = {slot: RandomAgent() for slot in range(4)}
    return Match(game, MatchConfig(0, 0, TARGET), random.Random(), agents=agents)


def main() -> None:
    game = Game()
    game.match = new_match(game)
    game.state = "match"

    end_timer = 0.0
    while game.running:
        dt = min(game.clock.tick(FPS) / 1000.0, 1.0 / 30.0)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    game.running = False
                elif event.key == pygame.K_r:
                    game.match = new_match(game)
                    end_timer = 0.0

        game.update(dt)
        if game.match is not None and game.match.phase == "finished":
            end_timer += dt
            if end_timer > 5.0:
                game.match = new_match(game)
                end_timer = 0.0
        else:
            end_timer = 0.0

        game.draw()
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
