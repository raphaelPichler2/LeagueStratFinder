"""Round robin between models: payoff matrix + Elo (Bradley-Terry fit on game results).

    uv run --group train python analysis/tournament.py runs/v7_anchor1/model.pt,runs/v7_anchor2/model.pt,... [games_per_pair]

Every pair plays random drafts, each draft from both sides (seed parity = side). Checks that progress is real
(each new model beats all older ones) and not a rock-paper-scissors cycle between generations.
"""
from __future__ import annotations

import math
import os
import random
import statistics
import sys
from itertools import combinations
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def one(job):
    a, b, sd = job
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    from solvers.agent import NetAgent
    game = Game(load_config())
    me = Team(sd % 2)
    agents = {me: NetAgent(a), me.other: NetAgent(b)}
    s = game.initial_state(game.draft_random(random.Random(sd // 2), float(os.environ.get("CHAMP_RAND", "0"))))
    rng = random.Random(sd)
    while not s.terminal:
        uids = game.deciding_units(s)
        c = {}
        for t, ag in agents.items():
            c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        game.apply(s, c, rng)
    return a, b, s.returns[me], 1.0 if s.winner == me else 0.0 if s.winner == me.other else 0.5


def elo(names, results, iters=2000):
    """Bradley-Terry by gradient ascent on (a, b, score a) results, scaled to Elo (mean 1500)."""
    r = {n: 0.0 for n in names}
    for _ in range(iters):
        g = {n: 0.0 for n in names}
        for a, b, sc in results:
            p = 1.0 / (1.0 + math.exp(r[b] - r[a]))
            g[a] += sc - p
            g[b] -= sc - p
        for n in names:
            r[n] += 0.5 * g[n] / len(results) * len(names)
    m = statistics.mean(r.values())
    return {n: 1500 + 400 / math.log(10) * (v - m) for n, v in r.items()}


if __name__ == "__main__":
    names = sys.argv[1].split(",")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    short = {x: x.split("/")[-2] if "/" in x else x for x in names}
    jobs = [(a, b, sd) for a, b in combinations(names, 2) for sd in range(n)]
    with Pool(14) as p:
        res = p.map(one, jobs, chunksize=4)
    pay = {}
    for a, b in combinations(names, 2):
        r = [x for x in res if x[0] == a and x[1] == b]
        m = statistics.mean(x[2] for x in r)
        se = statistics.stdev(x[2] for x in r) / len(r) ** 0.5
        pay[a, b], pay[b, a] = (m, se), (-m, se)
    w = max(len(short[x]) for x in names)
    print("Payoff Zeile vs Spalte (" + str(n) + " Spiele pro Paar, ± ~" +
          f"{statistics.mean(v[1] for v in pay.values()):.2f})")
    print(" " * w + "".join(f"{short[x][-8:]:>10s}" for x in names))
    for a in names:
        print(f"{short[a]:{w}s}" + "".join("        --" if a == b else f"{pay[a, b][0]:+10.2f}" for b in names))
    e = elo(names, [(x[0], x[1], x[3]) for x in res])
    print("Elo: " + ", ".join(f"{short[x]} {e[x]:.0f}" for x in sorted(names, key=lambda k: -e[k])))
