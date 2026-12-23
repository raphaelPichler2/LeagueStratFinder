"""Jungle clear timing: when does the jungler finish camp 1..6, and his level at 3:00/4:00 (self-play or heuristic)."""
import random, sys, statistics
from multiprocessing import Pool


def one(job):
    who, sd = job
    import torch; torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    from lolgame.agents import GroupHeuristicAgent
    from solvers.agent import NetAgent
    game = Game(load_config())
    ag = {t: (GroupHeuristicAgent(group_minute=99.0) if who == "heur" else NetAgent(who)) for t in Team}
    s = game.initial_state(game.draft_random(random.Random(sd)))
    rng = random.Random(sd)
    jg = [u for u in s.units if u.champ.smite]
    seen = {u.uid: [] for u in jg}
    last = {u.uid: 0 for u in jg}
    lvl = {}
    from lolgame.rules import level
    while not s.terminal and s.tick < 40:
        uids = game.deciding_units(s)
        c = {}
        for t, a in ag.items():
            c.update(a.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        game.apply(s, c, rng)
        for u in jg:
            uu = s.units[u.uid]
            n = int(uu.cs_camp) if hasattr(uu, "cs_camp") else None
        for u in jg:
            uu = s.units[u.uid]
            # camp clears: count cs increments of >= 1.9 (camp cs 4, possibly split by 2 takers)
            d = uu.cs - last[u.uid]
            last[u.uid] = uu.cs
            if d >= 1.9 and uu.field not in (None,):
                seen[u.uid].append(s.tick)
            if s.tick in (12, 16):
                lvl[(u.uid, s.tick)] = level(uu.xp_earned, game.cfg)
    out = []
    for u in jg:
        out.append((seen[u.uid][:6], lvl.get((u.uid, 12)), lvl.get((u.uid, 16))))
    return out


if __name__ == "__main__":
    who, n = sys.argv[1], int(sys.argv[2])
    with Pool(12) as p:
        res = [r for g in p.map(one, [(who, i) for i in range(n)]) for r in g]
    for k in range(6):
        ts = [r[0][k] * 15 for r in res if len(r[0]) > k]
        if ts:
            print(f"camp {k+1}: {len(ts)}/{len(res)} jungler, median {statistics.median(ts)//60:.0f}:{statistics.median(ts)%60:02.0f}")
    print("level @3:00", statistics.mean(r[1] for r in res if r[1]), " @4:00", statistics.mean(r[2] for r in res if r[2]))
