"""Self-play of one model: does behaviour depend on draft strength (value at tick 0)?"""
import random, statistics, sys
from multiprocessing import Pool

MODEL = sys.argv[1] if len(sys.argv) > 1 else "runs/v7_bc_league5/model.pt"


def one(sd):
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team, LANE_FIELDS, Lane, CAMPS
    from solvers.agent import NetAgent
    from solvers.env import encode, masks
    from lolgame.rules import level
    game = Game(load_config())
    ag = NetAgent(MODEL)
    mid = set(LANE_FIELDS[Lane.MID])
    s = game.initial_state(game.draft_random(random.Random(sd)))
    rng = random.Random(sd)
    v0 = {}
    for t in (Team.BLUE, Team.RED):
        obs, units = encode(game, s, t, ag.mem[t])
        mask, _, _ = masks(game, s, t)
        with torch.no_grad():
            *_, v = ag.net.act(torch.from_numpy(obs)[None], torch.from_numpy(units)[None], torch.from_numpy(mask)[None])
        v0[t] = float(v.reshape(-1)[0])
    st = {t: [0, 0, 0, 0] for t in v0}
    midc = {t: 0 for t in v0}
    campc = {t: 0 for t in v0}
    n5 = 0
    snap10 = None
    while not s.terminal:
        uids = game.deciding_units(s)
        c = {}
        for t in v0:
            c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        if s.tick < 40:
            for uid, cmd in c.items():
                k = getattr(cmd, "stance", None)
                if k is not None:
                    st[s.units[uid].team][int(k)] += 1
        game.apply(s, c, rng)
        if s.tick <= 20:
            n5 += 1
            for u in s.units:
                if u.alive and u.field in mid: midc[u.team] += 1
                if u.alive and u.field in CAMPS: campc[u.team] += 1
        if s.tick == 40:
            snap10 = {t: (sum(level(u.xp_earned, game.cfg) for u in s.units if u.team == t) / 5,
                          sum(u.deaths for u in s.units if u.team == t),
                          game.team_value(s, t)) for t in v0}
    out = []
    for t in v0:
        champs = [u.champ for u in s.units if u.team == t]
        out.append(dict(v0=v0[t], dv=v0[t] - v0[t.other], ret=s.returns[t],
                        ga=statistics.mean(ch.ga for ch in champs), du=statistics.mean(ch.du for ch in champs),
                        mid=midc[t] / max(n5, 1), camp=campc[t] / max(n5, 1),
                        stance=[x / max(sum(st[t]), 1) for x in st[t]], at10=snap10[t] if snap10 else None))
    return out


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5; sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    with Pool(14) as p:
        games = p.map(one, range(n))
    rows = [r for g in games for r in g]
    print(f"{n} self-play games, model {MODEL}")
    print(f"corr(value tick0 diff, result) {corr([r['dv'] for r in rows], [r['ret'] for r in rows]):+.2f}")
    print(f"corr(mean GA, result) {corr([r['ga'] for r in rows], [r['ret'] for r in rows]):+.2f}   corr(mean DU, result) {corr([r['du'] for r in rows], [r['ret'] for r in rows]):+.2f}")
    print(f"corr(mean GA, value diff) {corr([r['ga'] for r in rows], [r['dv'] for r in rows]):+.2f}")
    weak = [min(g, key=lambda r: r['v0']) for g in games]
    strong = [max(g, key=lambda r: r['v0']) for g in games]
    for name, grp in (("Value schwächer", weak), ("Value stärker", strong)):
        a10 = [r['at10'] for r in grp if r['at10']]
        print(f"{name:16s} win {statistics.mean(r['ret'] > 0 for r in grp):.2f} | Mid-Belegung 5 min {statistics.mean(r['mid'] for r in grp):.2f} Champs"
              f" | Camps {statistics.mean(r['camp'] for r in grp):.2f} | Haltung 10 min "
              + "/".join(f"{statistics.mean(r['stance'][k] for r in grp):.2f}" for k in range(4))
              + f" | 10 min Level {statistics.mean(a[0] for a in a10):.1f} Tode {statistics.mean(a[1] for a in a10):.1f} Wert {statistics.mean(a[2] for a in a10)/1000:.1f}k")
    big = sorted(games, key=lambda g: -abs(g[0]['dv']))[: n // 4]
    w = [min(g, key=lambda r: r['v0']) for g in big]; s_ = [max(g, key=lambda r: r['v0']) for g in big]
    print(f"Viertel mit größtem Value-Unterschied: schwach Mid {statistics.mean(r['mid'] for r in w):.2f}, win {statistics.mean(r['ret'] > 0 for r in w):.2f}, safe+vorsichtig {statistics.mean(r['stance'][0]+r['stance'][1] for r in w):.2f}"
          f" | stark Mid {statistics.mean(r['mid'] for r in s_):.2f}, safe+vorsichtig {statistics.mean(r['stance'][0]+r['stance'][1] for r in s_):.2f}")
