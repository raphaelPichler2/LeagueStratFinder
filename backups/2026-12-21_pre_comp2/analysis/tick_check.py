"""Time-consistency check: the same config played with different tick lengths.

Everything in the config is given in seconds / per minute, so per-minute outcomes should barely depend on
the tick length. Large differences point at rules that still count per tick.

    uv run python analysis/tick_check.py [--n 60] [--ticks 15 30]
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolgame import Game  # noqa: E402
from lolgame.agents import HeuristicAgent  # noqa: E402
from lolgame.config import DEFAULT_CONFIG_PATH, config_from_dict  # noqa: E402
from lolgame.mapgraph import Lane, Team  # noqa: E402
from lolgame.replay import play_match  # noqa: E402


def game_for(tick_s: float) -> Game:
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    d["time"]["tick_seconds"] = tick_s
    return Game(config_from_dict(d))


def lane_only(game: Game, minutes: float) -> tuple[float, float, list[float]]:
    """No champions act: when do the first waves meet (per lane), and how much tower HP do minions
    take on their own in `minutes`."""
    s = game.initial_state()
    ts = game.cfg.time.tick_seconds
    meet: dict[Lane, float] = {}
    t0 = sum(s.structures.outer_hp[t][ln] for t in Team for ln in Lane)
    import random
    rng = random.Random(0)
    from lolgame.engine import FarmCmd, MoveCmd
    while s.tick * ts < minutes * 60 and not s.terminal:
        for ln in Lane:
            ls = s.lanes[ln]
            if ln not in meet and ls.active and ls.blue > 0 and ls.red > 0:
                meet[ln] = s.tick * ts
        cmds = {uid: (MoveCmd(s.units[uid].field) if s.phase == 0 else FarmCmd.NO_FARM)
                for uid in game.deciding_units(s)}
        game.apply(s, cmds, rng)
    t1 = sum(s.structures.outer_hp[t][ln] for t in Team for ln in Lane)
    return meet.get(Lane.MID, float("nan")), max(meet.get(Lane.TOP, 0), meet.get(Lane.BOT, 0)), [t0 - t1]


def stats(game: Game, n: int) -> dict[str, float]:
    ts = game.cfg.time.tick_seconds
    out: dict[str, list[float]] = {k: [] for k in ("len", "deaths", "d5", "fb", "tower1", "gold10", "fights", "trades")}
    for seed in range(n):
        s, rep = play_match(game, HeuristicAgent(), HeuristicAgent(), seed=seed)
        out["len"].append(s.tick * ts / 60)
        out["deaths"].append(sum(u.deaths for u in s.units) / (s.tick * ts / 60))
        fights = trades = 0
        d5 = 0
        fb = None
        tower1 = None
        gold10 = None
        for fr in rep["frames"]:
            sec = fr["tick"] * ts
            for e in fr["events"]:
                fights += ": Fight " in e
                trades += " pokt " in e
            if sec <= 300:
                d5 = sum(u["deaths"] for u in fr["state"]["units"])
            if fb is None and any(u["deaths"] for u in fr["state"]["units"]):
                fb = sec / 60
            if tower1 is None and any(hp <= 0 for t in fr["state"]["structures"]["outer_hp"] for hp in t):
                tower1 = sec / 60
            if gold10 is None and sec >= 600:
                gold10 = st.mean(u["earned"] for u in fr["state"]["units"])
        out["d5"].append(d5)
        if fb is not None:
            out["fb"].append(fb)
        if tower1 is not None:
            out["tower1"].append(tower1)
        if gold10 is not None:
            out["gold10"].append(gold10)
        out["fights"].append(fights / (s.tick * ts / 60))
        out["trades"].append(trades / (s.tick * ts / 60))
    return {k: st.mean(v) if v else float("nan") for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--ticks", type=float, nargs="+", default=[15, 30])
    args = ap.parse_args()
    print(f"{'Tick':>5} {'Mid trifft':>10} {'Side trifft':>11} {'T1-HP Minions 12min':>19} | {'Länge':>6} {'Tode/min':>8} "
          f"{'Tode 5:00':>9} {'FB':>5} {'1. Turm':>7} {'Gold 10:00':>10} {'Fights/min':>10} {'Pokes/min':>10}")
    for t in args.ticks:
        g = game_for(t)
        mid, side, dmg = lane_only(g, 12)
        r = stats(g, args.n)
        print(f"{t:>4.0f}s {mid:>9.0f}s {side:>10.0f}s {dmg[0]:>19.2f} | {r['len']:>5.1f}m {r['deaths']:>8.2f} "
              f"{r['d5']:>9.2f} {r['fb']:>4.1f}m {r['tower1']:>6.1f}m {r['gold10']:>10.0f} {r['fights']:>10.2f} {r['trades']:>10.2f}")


if __name__ == "__main__":
    main()
