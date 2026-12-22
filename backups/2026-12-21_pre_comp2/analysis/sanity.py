"""Whole-game sanity stats: game length, win rates, deaths, gold curves; mirror test for side bias.

    uv run python analysis/sanity.py [--n 100]
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolgame import Game, Team, load_config  # noqa: E402
from lolgame.agents import HeuristicAgent, RandomAgent  # noqa: E402
from lolgame.replay import play_match  # noqa: E402


def summary(game: Game, blue, red, n: int, label: str) -> None:
    ts = game.cfg.time.tick_seconds
    t10 = int(600 // ts)
    mins, ret, nexus, deaths, gold10, first_tower = [], [], 0, [], [], []
    for seed in range(n):
        s, rep = play_match(game, blue, red, seed=seed)
        mins.append(s.tick * ts / 60)
        ret.append(s.returns[0])
        nexus += s.winner is not None
        deaths.append(sum(u.deaths for u in s.units))
        f10 = next((fr for fr in rep["frames"] if fr["tick"] == t10), None)
        if f10:
            gold10.append(st.mean(u["earned"] for u in f10["state"]["units"]))
        full = game.cfg.structures.outer_hp
        ft = next((fr["tick"] for fr in rep["frames"]
                   if any(hp <= 0 for t in fr["state"]["structures"]["outer_hp"] for hp in t)), None)
        if ft is not None:
            first_tower.append(ft * ts / 60)
    print(f"{label:<24} Länge {st.mean(mins):4.1f} min · Payoff Blau {st.mean(ret):+.2f} ± "
          f"{st.stdev(ret) / n ** 0.5:.2f} · Nexus {nexus}/{n} · Tode {st.mean(deaths):4.1f} · "
          f"Gold/Einheit @10:00 {st.mean(gold10) if gold10 else float('nan'):5.0f} · "
          f"erster Turm {st.mean(first_tower) if first_tower else float('nan'):4.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config()
    game = Game(cfg)
    summary(game, HeuristicAgent(), HeuristicAgent(), args.n, "Heuristik vs Heuristik")
    summary(game, HeuristicAgent(), RandomAgent(), args.n, "Heuristik vs Random")
    summary(game, RandomAgent(), RandomAgent(), args.n, "Random vs Random")
    # mirror: red plays blue's champions -> any payoff != 0 is side bias in rules or heuristic
    mirror = Game(replace(cfg, teams=replace(cfg.teams, red=cfg.teams.blue)))
    summary(mirror, HeuristicAgent(), HeuristicAgent(), args.n, "Mirror Heuristik")
    summary(mirror, RandomAgent(), RandomAgent(), args.n, "Mirror Random")


if __name__ == "__main__":
    main()
