import sys, random, yaml
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from lolgame import rules
from lolgame.config import DEFAULT_CONFIG_PATH, Champion, config_from_dict
from lolgame.fight import FightContext, Fighter, resolve_fight
from lolgame.mapgraph import Team
B, R = Team.BLUE, Team.RED
def cfg_with(dmg, de):
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    d["comp"].update(ench_dmg=dmg, ench_def=de)
    return config_from_dict(d)
def mk(team, specs, cfg, uid0):
    out = []
    for i, (tf, gold, ench, dur) in enumerate(specs):
        ch = Champion(name="x", tf=tf, du=tf, ga=3, wc=3, eng=3, dis=3, role="mid")
        p = rules.unit_power(ch, "tf", gold, cfg.power.max_hp, 1.0, cfg, 14)
        out.append(Fighter(uid=uid0+i, team=team, name="x", power=p, hp=3.0, dis=3, eng=3, dur=dur, ench=ench))
    return out
def win(cfg, b, r, n=3000):
    rng = random.Random(1); w = 0
    for _ in range(n):
        res = resolve_fight(mk(B, b, cfg, 0), mk(R, r, cfg, 10), FightContext(tick=100), cfg, rng)
        w += 1 if res.winner == B else 0.5 if res.winner is None else 0
    return w / n
carry = (4, 10000, 1, 2)
lulu = (1, 6000, 5, 2)      # enchanter: low damage, ench 5
leona = (2, 6000, 1, 5)     # tank support: some damage, durable (CC not modelled here)
mid = (3, 9000, 1, 3)
for dmg, de in ((0.8, 0.6), (1.0, 0.8), (1.2, 1.0)):
    c = cfg_with(dmg, de)
    print(f"ench_dmg {dmg} ench_def {de}: "
          f"Carry+Lulu vs Carry+Leona {win(c,[carry,lulu],[carry,leona])*100:.0f} % | "
          f"Lulu 1v1 vs Leona {win(c,[lulu],[leona])*100:.0f} % | "
          f"5v5 mit Lulu vs mit Leona {win(c,[mid,mid,mid,carry,lulu],[mid,mid,mid,carry,leona])*100:.0f} % | "
          f"Lulu+Hypercarry(14k) vs Leona+Hypercarry {win(c,[(4,14000,1,2),lulu],[(4,14000,1,2),leona])*100:.0f} %")
