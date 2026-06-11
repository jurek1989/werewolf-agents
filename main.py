"""
Entry point — run a single game or multiple for stats.

Usage:
    python main.py                    # single game, random names
    python main.py --games 10         # run 10 games, print win stats
"""

import argparse
from werewolf.game import run_game

DEFAULT_PLAYERS = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Werewolf Multi-Agent LLM Game")
    parser.add_argument("--games", type=int, default=1, help="Number of games to run")
    args = parser.parse_args()

    if args.games == 1:
        run_game(DEFAULT_PLAYERS)
    else:
        results = {"village": 0, "werewolf": 0}
        for i in range(args.games):
            print(f"\n{'='*60}\nGAME {i+1}/{args.games}\n{'='*60}")
            state = run_game(DEFAULT_PLAYERS)
            if state.winner:
                results[state.winner] += 1

        print(f"\nRESULTS after {args.games} games:")
        print(f"  Village wins:   {results['village']}")
        print(f"  Werewolf wins:  {results['werewolf']}")


if __name__ == "__main__":
    main()
