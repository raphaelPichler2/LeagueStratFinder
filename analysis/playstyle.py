"""Does the net's playstyle follow the champion values? Self-play with fully random champion values;
per team: mean of each value vs behaviour (stance, grouping, splitting, kills, drakes, game length).
usage: python analysis/playstyle.py <model.pt> <games> [workers]"""
import random, statistics, sys
from multiprocessing import Pool

STATS = ("tf", "du", "ga", "wc", "eng", "dis", "dur", "reach", "poke", "cc", "ench", "burst", "range", "sus")
BEHAV = ("stance_early", "stance_late", "group_late", "split_late", "kills", "deaths", "drakes", "win")


def one(job):
    model, sd = job
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.engine import MoveCmd
    from lolgame.mapgraph import Team, BASE
    from solvers.agent import NetAgent
    game = Game(load_config())
    ag = NetAgent(model)
    s = game.initial_state(game.draft_random(random.Random(sd), 1.0))
    rng = random.Random(sd)
    st = {t: {"e": [], "l": [], "g": [], "sp": []} for t in Team}
    while not s.terminal:
        uids = game.deciding_units(s)
        c = {}
        for t in Team:
            c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        for uid, cmd in c.items():
            if isinstance(cmd, MoveCmd):
                st[s.units[uid].team]["e" if s.tick < 60 else "l"].append(cmd.stance)
        game.apply(s, c, rng)
        if s.tick >= 60:
            for t in Team:
                fl = [u.field for u in s.units if u.team == t and u.alive and u.field != BASE[t]]
                if fl:
                    cnt = {f: fl.count(f) for f in fl}
                    st[t]["g"].append(max(cnt.values()))
                    st[t]["sp"].append(sum(1 for f in fl if cnt[f] == 1) / len(fl))
    out = []
    for t in Team:
        us = [u for u in s.units if u.team == t]
        m = lambda xs: statistics.mean(xs) if xs else float("nan")
        stats = {k: statistics.mean(getattr(u.champ, k) for u in us) for k in STATS}
        beh = dict(stance_early=m(st[t]["e"]), stance_late=m(st[t]["l"]), group_late=m(st[t]["g"]),
                   split_late=m(st[t]["sp"]), kills=sum(u.kills for u in us), deaths=sum(u.deaths for u in us),
                   drakes=s.teams[t].drakes, win=float(s.winner == t))
        out.append((stats, beh))
    return out


def corr(a, b):
    ok = [(x, y) for x, y in zip(a, b) if x == x and y == y]
    a, b = [x for x, _ in ok], [y for _, y in ok]
    ma, mb = statistics.mean(a), statistics.mean(b)
    va = sum((x - ma) ** 2 for x in a) ** .5
    vb = sum((y - mb) ** 2 for y in b) ** .5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) if va and vb else 0.0


if __name__ == "__main__":
    model, n = sys.argv[1], int(sys.argv[2])
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    with Pool(w) as p:
        rows = [r for g in p.map(one, [(model, 50000 + i) for i in range(n)]) for r in g]
    print(f"{model}: {len(rows)} Teams, Korrelation Team-Ø-Wert vs Verhalten (|r| > {2 / len(rows) ** .5:.2f} ~ signifikant)")
    print("wert   " + " ".join(f"{b:>12}" for b in BEHAV))
    for k in STATS:
        print(f"{k:6} " + " ".join(f"{corr([r[0][k] for r in rows], [r[1][b] for r in rows]):+12.2f}" for b in BEHAV))
    print("Mittel " + " ".join(f"{statistics.mean(r[1][b] for r in rows if r[1][b] == r[1][b]):12.2f}" for b in BEHAV))
