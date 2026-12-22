"""Fight lab: Monte Carlo outcome tables for standard fight situations vs. target ranges.

    uv run python analysis/fight_lab.py [--n 20000] [--set fight.dmg_per_round=1.0 ...]

The targets are first guesses for League feel (to be confirmed by the team); the table shows
which scenarios are outside their target so parameters can be tuned in configs/default.yaml.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolgame import rules  # noqa: E402
from lolgame.config import DEFAULT_CONFIG_PATH, Champion, Config, config_from_dict  # noqa: E402
from lolgame.fight import FightContext, Fighter, resolve_fight  # noqa: E402
from lolgame.mapgraph import Team  # noqa: E402

B, R = Team.BLUE, Team.RED


@dataclass(frozen=True)
class U:
    stat: int = 3          # TF or DU, whichever applies
    ga: int = 3
    spent: float = 5000
    hp: int = 3
    dis: int = 3
    eng: int = 3
    forward: bool = False
    dur: int = 3
    reach: int = 3
    var: int = 3
    lv: int = 8
    stance: int = 2


@dataclass(frozen=True)
class Scenario:
    name: str
    blue: tuple[U, ...]
    red: tuple[U, ...]
    ctx: FightContext
    metric: str            # which number is checked against the target
    target: tuple[float, float]


def fighters(us: tuple[U, ...], team: Team, cfg: Config, start_uid: int) -> list[Fighter]:
    out = []
    for i, u in enumerate(us):
        champ = Champion(name=f"{'B' if team == B else 'R'}{i}", tf=u.stat, du=u.stat, ga=u.ga, wc=3,
                         eng=u.eng, dis=u.dis, role="mid")
        power = rules.unit_power(champ, "tf", u.spent, cfg.power.max_hp, 1.0, cfg, u.lv)
        out.append(Fighter(uid=start_uid + i, team=team, name=champ.name, power=power, hp=float(u.hp),
                           dis=u.dis, eng=u.eng, forward=u.forward, dur=u.dur, reach=u.reach, var=u.var, stance=u.stance))
    return out


def simulate(sc: Scenario, cfg: Config, n: int, seed: int = 0) -> dict[str, float]:
    rng = random.Random(seed)
    stats = dict(blue_win=0, red_win=0, blue_dead=0, red_dead=0, any_death=0, blue_any_dead=0,
                 red_any_dead=0, both_hurt_no_death=0, red_wiped=0, blue_wiped=0, hp_lost_blue=0, hp_lost_red=0, rounds=0, blue_carry_dead=0)
    for _ in range(n):
        b = fighters(sc.blue, B, cfg, 0)
        r = fighters(sc.red, R, cfg, 100)
        res = resolve_fight(b, r, sc.ctx, cfg, rng)
        bd = sum(1 for f in b if res.hp[f.uid] == 0)
        rd = sum(1 for f in r if res.hp[f.uid] == 0)
        stats["blue_win"] += res.winner == B
        stats["red_win"] += res.winner == R
        stats["blue_dead"] += bd
        stats["red_dead"] += rd
        stats["any_death"] += (bd + rd) > 0
        stats["blue_carry_dead"] += len(b) > 1 and res.hp[b[1].uid] == 0
        stats["blue_any_dead"] += bd > 0
        stats["red_any_dead"] += rd > 0
        hurt = lambda u, f: res.hp[f.uid] < u.hp - 0.25      # noqa: E731  (lost more than a twelfth)
        stats["both_hurt_no_death"] += (bd + rd == 0 and any(hurt(u, f) for u, f in zip(sc.blue, b))
                                        and any(hurt(u, f) for u, f in zip(sc.red, r)))
        stats["red_wiped"] += rd == len(r)
        stats["blue_wiped"] += bd == len(b)
        stats["hp_lost_blue"] += sum(u.hp - res.hp[f.uid] for u, f in zip(sc.blue, b))
        stats["hp_lost_red"] += sum(u.hp - res.hp[f.uid] for u, f in zip(sc.red, r))
        stats["rounds"] += res.rounds
    return {k: v / n for k, v in stats.items()}


def scenarios() -> list[Scenario]:
    eq = U()
    mid = FightContext(tick=40)
    return [
        # targets v2 (Raphi 2026-12-15: fights should end much more often with HP loss instead of a death)
        Scenario("1v1 gleich, beide engagen: Tod", (eq,), (eq,), mid, "any_death", (0.12, 0.22)),
        Scenario("1v1 gleich: Ø HP-Verlust pro Einheit", (eq,), (eq,), mid, "hp_lost_avg", (1.0, 1.5)),
        Scenario("1v1 gleich: kein Tod, beide verlieren HP", (eq,), (eq,), mid, "both_hurt_no_death", (0.60, 0.85)),
        Scenario("1v1 gleich, Blau engaged", (eq,), (eq,), FightContext(tick=40, engager=B), "blue_win", (0.53, 0.62)),
        Scenario("1v1, Blau +1 Stat (4 vs 3)", (U(stat=4),), (eq,), mid, "blue_win", (0.68, 0.80)),
        Scenario("1v1, Blau +1 Stat: Rot stirbt", (U(stat=4),), (eq,), mid, "red_any_dead", (0.15, 0.30)),
        # v5 variance (Raphi): bruiser duels are decided by stats, skillshot/assassin duels stay open
        Scenario("Bruiser-Duell (Var 1), Blau +1 Stat", (U(stat=4, var=1),), (U(var=1),), mid, "blue_win", (0.85, 0.95)),
        Scenario("Assassinen-Duell (Var 5), Blau +1 Stat", (U(stat=4, var=5),), (U(var=5),), mid, "blue_win", (0.58, 0.70)),
        Scenario("2v2: Tank+Carry gegen 2 neutrale, Carry stirbt", (U(dur=5, stat=2), U(dur=1, stat=4)), (eq, eq), mid,
                 "blue_carry_dead", (0.10, 0.30)),
        Scenario("2v2: dasselbe gegen 2 Assassinen (Reach 5)", (U(dur=5, stat=2), U(dur=1, stat=4)), (U(reach=5), U(reach=5)), mid,
                 "blue_carry_dead", (0.30, 0.55)),
        Scenario("1v1, Blau +1000 Gold (6000 vs 5000)", (U(spent=6000),), (eq,), mid, "blue_win", (0.57, 0.66)),
        Scenario("1v1, Blau +3000 Gold (8000 vs 5000)", (U(spent=8000),), (eq,), mid, "blue_win", (0.70, 0.85)),
        Scenario("1v1, Rot auf 1 HP: Rot stirbt", (eq,), (U(hp=1),), mid, "red_any_dead", (0.45, 0.70)),
        Scenario("Gank 2v1 gleich: Opfer stirbt", (eq, eq), (U(forward=True),), FightContext(tick=40, engager=B), "red_any_dead", (0.55, 0.70)),
        Scenario("Gank 2v1 aus Fog: Opfer stirbt", (eq, eq), (U(forward=True),), FightContext(tick=40, engager=B, surprise=True), "red_any_dead", (0.65, 0.80)),
        Scenario("Tower Dive 1v1: Diver stirbt", (eq,), (eq,), FightContext(tick=40, engager=B, tower=R), "blue_any_dead", (0.12, 0.30)),   # tower: ~50 % HP per dive at level 8
        Scenario("Tower Dive 1v1: Verteidiger stirbt", (eq,), (eq,), FightContext(tick=40, engager=B, tower=R), "red_any_dead", (0.03, 0.12)),
        Scenario("Tower Dive 2v1: Verteidiger stirbt", (eq, eq), (eq,), FightContext(tick=40, engager=B, tower=R), "red_any_dead", (0.35, 0.55)),
        Scenario("Tower Dive 2v1: ein Diver stirbt", (eq, eq), (eq,), FightContext(tick=40, engager=B, tower=R), "blue_any_dead", (0.04, 0.15)),
        Scenario("Lane Tick 5, Blau +6 Minions", (eq,), (eq,), FightContext(tick=10, minion_adv=6), "blue_win", (0.58, 0.68)),
        Scenario("Lane Tick 35, Blau +6 Minions", (eq,), (eq,), FightContext(tick=70, minion_adv=6), "blue_win", (0.49, 0.55)),
        Scenario("5v5 gleich: Tode gesamt", (eq,) * 5, (eq,) * 5, mid, "deaths_total", (2.0, 3.5)),
        Scenario("5v5 gleich: Ace", (eq,) * 5, (eq,) * 5, mid, "ace", (0.01, 0.06)),
        Scenario("5v4: 5er-Seite gewinnt", (eq,) * 5, (eq,) * 4, mid, "blue_win", (0.93, 1.0)),   # Raphi 12-18: rather unwinnable
        Scenario("5v5, Blau +3000 Teamgold", (U(spent=5600),) * 5, (eq,) * 5, mid, "blue_win", (0.55, 0.68)),
        Scenario("5v5 nach Baron (Blau 0.6 HP weg)", (U(hp=2.4),) * 5, (eq,) * 5, FightContext(tick=90), "red_win", (0.58, 0.72)),
        # Raphi 2026-12-17: a whole team several levels down (equal gold) practically never wins a teamfight,
        # not even in its own base with both nexus towers (attackers' level scales tower damage)
        Scenario("5v5, Blau +1 Level (9 vs 8)", (U(lv=9),) * 5, (eq,) * 5, mid, "blue_win", (0.72, 0.84)),
        Scenario("5v5, Blau +2 Level (10 vs 8)", (U(lv=10),) * 5, (eq,) * 5, mid, "blue_win", (0.88, 0.96)),
        Scenario("Tick 76: 5v5 L13 vs L7, gleiche Items, Verlierer engaged", (U(lv=13),) * 5, (U(lv=7),) * 5,
                 FightContext(tick=76, engager=R), "blue_win", (0.995, 1.0)),
        Scenario("5 all-in gegen 4 vorsichtig: 5er gewinnt", (U(stance=3),) * 5, (U(stance=1),) * 4,
                 FightContext(tick=40, engager=B), "blue_win", (0.75, 0.90)),   # Raphi: 85 % is enough
        Scenario("5v5, Blau +5 Level (13 vs 8)", (U(lv=13),) * 5, (eq,) * 5, mid, "blue_win", (0.995, 1.0)),
        Scenario("5v5 in Rots Base, Blau 14 vs 8", (U(lv=14),) * 5, (eq,) * 5,
                 FightContext(tick=100, base=R, base_towers=2, engager=B, tower_hp=0.37 * 3), "blue_win", (0.99, 1.0)),
        Scenario("5v5, Blau +3000 Gold pro Kopf", (U(spent=8000),) * 5, (eq,) * 5, mid, "blue_win", (0.95, 1.0)),
        # v6 terrain: an engage in a jungle corridor hits harder and is harder to escape
        Scenario("Gank 2v1 im Korridor: Opfer stirbt", (eq, eq), (U(forward=True),),
                 FightContext(tick=40, engager=B, engage_mult=1.15, escape_shift=(0.0, -0.5)), "red_any_dead", (0.65, 0.82)),
    ]


def metric(sc: Scenario, st: dict[str, float]) -> float:
    if sc.metric == "deaths_total":
        return st["blue_dead"] + st["red_dead"]
    if sc.metric == "hp_lost_avg":
        return (st["hp_lost_blue"] + st["hp_lost_red"]) / (len(sc.blue) + len(sc.red))
    if sc.metric == "ace":
        return st["red_wiped"] + st["blue_wiped"]
    if sc.metric in ("blue_win", "red_win"):   # share among decided fights
        decided = st["blue_win"] + st["red_win"]
        return st[sc.metric] / decided if decided else 0.5
    return st[sc.metric]


def load_with_overrides(sets: list[str]) -> Config:
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    for item in sets:
        key, val = item.split("=", 1)
        node = d
        *path, last = key.split(".")
        for p in path:
            node = node[int(p)] if isinstance(node, list) else node[p]
        if isinstance(node, list):
            node[int(last)] = yaml.safe_load(val)
        else:
            node[last] = yaml.safe_load(val)
    return config_from_dict(d)


def run(cfg: Config, n: int, quiet: bool = False) -> tuple[int, float]:
    misses, loss = 0, 0.0
    rows = []
    for sc in scenarios():
        st = simulate(sc, cfg, n)
        v = metric(sc, st)
        lo, hi = sc.target
        ok = lo <= v <= hi
        if not ok:
            misses += 1
            loss += (lo - v if v < lo else v - hi) ** 2
        fmt = (lambda x: f"{x:5.2f}") if sc.metric in ("deaths_total", "hp_lost_avg") else (lambda x: f"{x * 100:4.0f}%")
        rows.append(f"{'ok ' if ok else 'XX '} {sc.name:<38} {fmt(v)}   Ziel {fmt(lo)}-{fmt(hi)}   "
                    f"Tode B/R {st['blue_dead']:.2f}/{st['red_dead']:.2f}  Runden {st['rounds']:.1f}")
    if not quiet:
        print("\n".join(rows))
        print(f"\n{misses} Szenarien außerhalb des Ziels, Loss {loss:.4f}")
    return misses, loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    run(load_with_overrides(args.set), args.n)


if __name__ == "__main__":
    main()
