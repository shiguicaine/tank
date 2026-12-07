"""启动入口：python main.py"""

from __future__ import annotations

import argparse
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="坦克动荡 Tank Trouble")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--mute", action="store_true", help="静音启动")
    parser.add_argument("--headless", action="store_true", help="无窗口模式（自测用）")
    parser.add_argument("--spectate", action="store_true", help="观战模式：全部由电脑混战，自动续局")
    parser.add_argument("--bots", type=int, default=4, help="观战模式下的电脑数量（2~4）")
    parser.add_argument("--opponent", default="base:normal",
                        help="对手：base:easy / base:normal / base:hard / advanced / expert")
    parser.add_argument("--difficulty", choices=("easy", "normal", "hard"), default=None,
                        help="旧参数，等价于 --opponent base:<难度>")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from tankbattle.game import Game
    from tankbattle.opponents import available_opponents

    profile = f"base:{args.difficulty}" if args.difficulty else args.opponent
    known = {op.key for op in available_opponents()}
    if profile not in known:
        print(f"未知对手：{profile}；可选：{', '.join(sorted(known))}")
        return 2

    game = Game(seed=args.seed, mute=args.mute)
    game.cfg.profile = profile
    if args.spectate:
        game.cfg.bots = max(2, min(4, args.bots))
        game.start_spectate(game.cfg.bots)
    try:
        game.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
