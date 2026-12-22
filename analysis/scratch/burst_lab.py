import sys, random, yaml
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from lolgame.config import DEFAULT_CONFIG_PATH, config_from_dict
from lolgame.fight import FightContext, Fighter, resolve_fight
from lolgame.mapgraph import Team
B, R = Team.BLUE, Team.RED
def cfg_with(**kw):
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8")); d["comp"].update(kw); return config_from_dict(d)
def mk(t, specs, uid0):
    return [Fighter(uid=uid0+i, team=t, name="x", power=2.5, hp=3.0, dis=3, eng=3, **sp) for i, sp in enumerate(specs)]
def run(cfg, b, r, n=4000):
    rng = random.Random(1); w = 0; hp = 0
    for _ in range(n):
        bb, rr = mk(B, b, 0), mk(R, r, 10)
        res = resolve_fight(bb, rr, FightContext(tick=100), cfg, rng)
        w += 1 if res.winner == B else 0.5 if res.winner is None else 0
        hp += sum(3.0 - res.hp[f.uid] for f in bb + rr) / len(bb + rr)
    return w / n * 100, hp / n
ASSN = dict(burst=5, dur=1.5)     # Zed
CARRY = dict(burst=2, dur=1)      # ADC
TANK = dict(burst=2, dur=5)       # tank/bruiser frontline
DPS = dict(burst=1, dur=1.5)      # Vayne
BR = dict(burst=3, dur=3)
for kw in (dict(burst_k=0.05, shred_k=0.7), dict(burst_k=0.05, shred_k=1.0)):
    c = cfg_with(**kw)
    out = []
    for name, b, r in (("Assassine vs Carry", [ASSN], [CARRY]), ("Assassine vs Tank", [ASSN], [TANK]),
                       ("Vayne vs Tank", [DPS], [TANK]), ("Vayne vs Assassine", [DPS], [ASSN]),
                       ("3 Burst vs 3 Tank", [ASSN]*3, [TANK]*3), ("3 Vayne vs 3 Tank", [DPS]*3, [TANK]*3)):
        w, _ = run(c, b, r); out.append(f"{name} {w:.0f}%")
    _, hb = run(c, [ASSN]*2, [ASSN]*2); _, ht = run(c, [TANK]*2, [TANK]*2)
    print(kw or "aus", "|", " | ".join(out), f"| HP-Verlust Burst-Mirror {hb:.2f} Tank-Mirror {ht:.2f}")
