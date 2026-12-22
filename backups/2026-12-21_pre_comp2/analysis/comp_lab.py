"""Comp lab: 5v5 late-game fights for the AD/AP mix and crowd control (comp.* in the config).

    uv run python analysis/comp_lab.py [--n 4000] [--set comp.cc_k=0.25 ...]

Targets (Raphi 2026-12-21): full AD vs mixed ~40 %, no CC vs CC 4 ~35 %, funnel vs even gold ~50 %
(with CC; without CC the funnel wins clearly), and CC must not change the overall fight variance much.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolgame import rules  # noqa: E402
from lolgame.config import DEFAULT_CONFIG_PATH, Champion, config_from_dict  # noqa: E402
from lolgame.fight import FightContext, Fighter, resolve_fight  # noqa: E402
from lolgame.mapgraph import Team  # noqa: E402

LV = 16
TICK = 120


def team(team: Team, gold, cc=3, ccv=3, mult=1.0, cfg=None, uid0=0):
    out = []
    for i, g in enumerate(gold):
        c = cc[i] if isinstance(cc, (list, tuple)) else cc
        v = ccv[i] if isinstance(ccv, (list, tuple)) else ccv
        ch = Champion(name=f"{team.name[0]}{i}", tf=3, du=3, ga=3, wc=3, eng=3, dis=3, role="mid")
        p = rules.unit_power(ch, "tf", g, cfg.power.max_hp, 1.0, cfg, LV)
        out.append(Fighter(uid=uid0 + i, team=team, name=ch.name, power=p, hp=float(cfg.power.max_hp),
                           dis=3, eng=3, cc=c, ccv=v, dmg_mult=mult))
    return out


def win(cfg, n, blue, red, seed=0):
    rng = random.Random(seed)
    w = 0.0
    for _ in range(n):
        res = resolve_fight(blue(), red(), FightContext(tick=TICK), cfg, rng)
        w += 1.0 if res.winner == Team.BLUE else 0.5 if res.winner is None else 0.0
    return w / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    for kv in a.set:
        k, v = kv.split("=")
        sec, key = k.split(".")
        d[sec][key] = yaml.safe_load(v)
    cfg = config_from_dict(d)
    even = [11200] * 5
    funnel = [8000, 8000, 8000, 24000, 8000]
    B, R = Team.BLUE, Team.RED
    mix = 1.0 - cfg.comp.mix_max
    rows = [
        ("Full AD (voller Malus) vs gemischt", (35, 45),
         lambda: team(B, even, mult=mix, cfg=cfg), lambda: team(R, even, cfg=cfg, uid0=10)),
        ("Kein CC (cc 1) vs CC 4", (30, 40),
         lambda: team(B, even, cc=1, cfg=cfg), lambda: team(R, even, cc=4, cfg=cfg, uid0=10)),
        ("Funnel (24k ADC) vs gleich verteilt, CC 3", (45, 55),
         lambda: team(B, funnel, cfg=cfg), lambda: team(R, even, cfg=cfg, uid0=10)),
        ("Funnel-Samira (ccv 5) vs CC 4", None,
         lambda: team(B, funnel, ccv=[3, 3, 3, 5, 3], cfg=cfg), lambda: team(R, even, cc=4, cfg=cfg, uid0=10)),
        ("Funnel vs gleich, Gegner ohne CC", None,
         lambda: team(B, funnel, cfg=cfg), lambda: team(R, even, cc=1, cfg=cfg, uid0=10)),
        ("+2k Gold pro Kopf (Rausch-Check)", None,
         lambda: team(B, [12200] * 5, cfg=cfg), lambda: team(R, [10200] * 5, cfg=cfg, uid0=10)),
    ]
    for name, tgt, b, r in rows:
        x = win(cfg, a.n, b, r) * 100
        flag = "" if tgt is None else ("  ok" if tgt[0] <= x <= tgt[1] else f"  ZIEL {tgt[0]}-{tgt[1]}")
        print(f"{name:45s} Blau {x:5.1f} %{flag}")


if __name__ == "__main__":
    main()
