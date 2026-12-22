"""Which stances does a trained net pick where? Plays the net against the heuristic and counts.

    uv run --group train python analysis/stance_stats.py runs/v7_league1/model.pt --games 60
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolgame import Game, load_config  # noqa: E402
from lolgame.agents import HeuristicAgent  # noqa: E402
from lolgame.engine import STANCE_LABEL, MoveCmd  # noqa: E402
from lolgame.mapgraph import BASE, CAMP_OWNER, SCUTTLE_FIELDS, TOWER_FIELD_INFO, Team  # noqa: E402
from lolgame.state import Phase  # noqa: E402
from solvers.agent import NetAgent  # noqa: E402


def context(game, s, u, dest) -> str:
    if dest == BASE[u.team]:
        return "eigene Base"
    if dest == BASE[u.team.other]:
        return "gegn. Base"
    enemy_near = any(e.alive and e.field in s.vision_start[u.team] and game.pdist[e.field][dest] <= 9
                     for e in s.units if e.team != u.team)
    if game.lane_at_front(s, dest) is not None or dest in TOWER_FIELD_INFO:
        kind = "Lane"
    elif dest in CAMP_OWNER:
        kind = "Jungle"
    elif dest in SCUTTLE_FIELDS:
        kind = "Pit"
    else:
        kind = "River"
    return f"{kind}, {'Gegner sichtbar nah' if enemy_near else 'kein Gegner sichtbar'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--games", type=int, default=60)
    args = ap.parse_args()
    game = Game(load_config())
    net, heur = NetAgent(args.model), HeuristicAgent()
    by_ctx: dict[str, Counter] = defaultdict(Counter)
    by_minute: dict[str, Counter] = defaultdict(Counter)
    ev = Counter()
    wins = 0
    for g in range(args.games):
        rng = random.Random(g)
        s = game.initial_state(game.draft_random(rng))
        ai = Team(g % 2)
        net.mem = {Team.BLUE: type(net.mem[Team.BLUE])(), Team.RED: type(net.mem[Team.RED])()}
        while not s.terminal:
            uids = game.deciding_units(s)
            mine = [x for x in uids if s.units[x].team == ai]
            cmds = net.act(game, s, mine, rng)
            cmds.update(heur.act(game, s, [x for x in uids if s.units[x].team != ai], rng))
            if s.phase == Phase.MOVE:
                for uid, c in cmds.items():
                    if s.units[uid].team == ai and isinstance(c, MoveCmd):
                        by_ctx[context(game, s, s.units[uid], c.dest)][c.stance] += 1
                        minute = s.tick * game.cfg.time.tick_seconds / 60
                        by_minute["0-10" if minute < 10 else "10-20" if minute < 20 else "20+"][c.stance] += 1
            n0 = len(s.events)
            game.apply(s, cmds, rng)
            for e in s.events[n0:]:
                for key, pat in (("Fight", "Fight bricht aus"), ("Flucht", "entkommt"), ("Flash", "flasht"),
                                 ("Poke", " pokt "), ("Hinterhalt", "Hinterhalt"), ("Tod", "stirbt")):
                    ev[key] += pat in e
        wins += s.winner == ai
    print(f"{args.games} Spiele KI gegen Heuristik, KI-Siege {wins}")
    print("\nHaltung nach Situation (Anteile safe / vorsichtig / offensiv / all-in, n):")
    for k in sorted(by_ctx, key=lambda k: -sum(by_ctx[k].values())):
        c = by_ctx[k]
        n = sum(c.values())
        print(f"  {k:38s} " + " / ".join(f"{c[i] / n:4.0%}" for i in range(4)) + f"   n={n}")
    print("\nHaltung nach Spielminute:")
    for k in ("0-10", "10-20", "20+"):
        c = by_minute[k]
        n = sum(c.values()) or 1
        print(f"  {k:6s} " + " / ".join(f"{c[i] / n:4.0%}" for i in range(4)))
    print("\nEreignisse pro Spiel (beide Teams):", ", ".join(f"{k} {v / args.games:.1f}" for k, v in ev.items()))
    print("Haltungen:", ", ".join(STANCE_LABEL[i] for i in range(4)))


if __name__ == "__main__":
    main()
