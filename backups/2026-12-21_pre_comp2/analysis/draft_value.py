"""Can the value head judge drafts? Self-play of one model with (optionally random-stat) drafts: correlation of the
tick-0 value difference with the result, and how often the side the value prefers wins.

    CHAMP_RAND=1 uv run --group train python analysis/draft_value.py runs/v7_anchor7/model.pt [games]

A draft calculator built on the value head only makes sense if this is clearly above chance.
"""
from __future__ import annotations

import os
import random
import statistics
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "runs/v7_anchor6/model.pt"


def value0(game, s, ag, team):
    import torch
    from solvers.env import encode, masks
    obs, units = encode(game, s, team, ag.mem[team])
    mask, _, _ = masks(game, s, team)
    with torch.no_grad():
        *_, v = ag.net.act(torch.from_numpy(obs)[None], torch.from_numpy(units)[None], torch.from_numpy(mask)[None])
    return float(v.reshape(-1)[0])


def one(sd):
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    from solvers.agent import NetAgent
    game = Game(load_config())
    ag = NetAgent(MODEL)
    s = game.initial_state(game.draft_random(random.Random(sd), float(os.environ.get("CHAMP_RAND", "0"))))
    rng = random.Random(sd)
    v = {t: value0(game, s, ag, t) for t in Team}
    ap = {t: game.ap_share(s, t) for t in Team}
    cc = {t: statistics.mean(u.champ.cc for u in s.units if u.team == t) for t in Team}
    tf = {t: statistics.mean(u.champ.tf for u in s.units if u.team == t) for t in Team}
    ag.mem = {t: type(ag.mem[t])() for t in Team}      # fresh memory for the game itself
    while not s.terminal:
        uids = game.deciding_units(s)
        c = {}
        for t in Team:
            c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        game.apply(s, c, rng)
    B, R = Team.BLUE, Team.RED
    return dict(dv=v[B] - v[R], ret=s.returns[B], win=s.winner == B, lose=s.winner == R,
                dtf=tf[B] - tf[R], dcc=cc[B] - cc[R], dmix=abs(ap[R] - 0.5) - abs(ap[B] - 0.5))


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else 0.0


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    with Pool(14) as p:
        rows = p.map(one, range(n))
    ret = [r["ret"] for r in rows]
    print(f"{MODEL}: {n} Self-Play-Spiele, CHAMP_RAND={os.environ.get('CHAMP_RAND', '0')}")
    for k, name in (("dv", "Value-Differenz Tick 0"), ("dtf", "Ø TF-Differenz"), ("dcc", "Ø CC-Differenz"),
                    ("dmix", "AD/AP-Mix-Vorteil")):
        print(f"  corr({name}, Ergebnis Blau) {corr([r[k] for r in rows], ret):+.2f}")
    dec = [r for r in rows if r["win"] or r["lose"]]
    hit = sum(1 for r in dec if (r["dv"] > 0) == r["win"]) / max(1, len(dec))
    q = sorted(rows, key=lambda r: abs(r["dv"]))[-len(rows) // 4:]
    qd = [r for r in q if r["win"] or r["lose"]]
    hq = sum(1 for r in qd if (r["dv"] > 0) == r["win"]) / max(1, len(qd))
    print(f"  Value-Favorit gewinnt {hit:.0%} (alle), {hq:.0%} (Viertel mit größtem Value-Unterschied)")
