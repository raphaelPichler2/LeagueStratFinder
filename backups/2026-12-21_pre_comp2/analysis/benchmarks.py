"""Compare whole-game numbers with rough real-League reference values.

    uv run python analysis/benchmarks.py [--n 100] [--blue heuristic --red heuristic]
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolgame import Game, Team, load_config  # noqa: E402
from lolgame.replay import play_match  # noqa: E402
from lolgame.session import AGENTS  # noqa: E402

ROLES = ("top", "jungle", "mid", "adc", "support")
# rough solo-queue reference: item gold incl. 500 start (not XP) per role at 10/15/20 min
REF_GOLD = {"top": (3300, 5300, 7300), "jungle": (3100, 5000, 7000), "mid": (3400, 5500, 7600),
            "adc": (3300, 5500, 7800), "support": (2200, 3400, 4700)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--blue", default="heuristic")
    ap.add_argument("--red", default="heuristic")
    args = ap.parse_args()
    cfg = load_config()
    game = Game(cfg)
    ticks_at = (20, 30, 40)
    gold = {r: {t: [] for t in ticks_at} for r in ROLES}
    xp = {r: {t: [] for t in ticks_at} for r in ROLES}
    first_tower, length, kills, drakes, barons, nexus, structures = [], [], [], [], [], 0, []
    for seed in range(args.n):
        s, rep = play_match(game, AGENTS[args.blue](), AGENTS[args.red](), seed=seed)
        length.append(s.tick)
        nexus += s.winner is not None
        kills.append(sum(u.deaths for u in s.units))
        drakes.append(sum(ts.drakes for ts in s.teams))
        ft = None
        for fr in rep["frames"]:
            stt = fr["state"]
            if ft is None and any(hp <= 0 for t in stt["structures"]["outer_hp"] for hp in t):
                ft = fr["tick"]
            if fr["phase"] == 0 and fr["tick"] in ticks_at:
                for u in stt["units"]:
                    role = u["champ"]["role"]
                    gold[role][fr["tick"]].append(u["earned"] - u["xp_earned"])
                    xp[role][fr["tick"]].append(u["xp_earned"])
        first_tower.append(ft if ft is not None else s.tick)
        barons.append(sum(1 for e in [] if e))
        structures.append(sum(cfg.structures.outer_hp - hp for t in Team for hp in s.structures.outer_hp[t]) / cfg.structures.outer_hp)

    def m(xs):
        return st.mean(xs) if xs else float("nan")

    print(f"{args.blue} vs {args.red}, {args.n} Spiele (1 Tick = 30 s)\n")
    print("Gold ohne XP pro Rolle (Modell | grobe Solo-Queue-Referenz)")
    print(f"{'Rolle':<8} " + "  ".join(f"{t // 2:>2} min        " for t in ticks_at))
    for r in ROLES:
        cells = [f"{m(gold[r][t]):5.0f} | {REF_GOLD[r][i]:5d}" for i, t in enumerate(ticks_at)]
        print(f"{r:<8} " + "   ".join(cells))
    print("\nXP-Gold pro Rolle (zählt sofort als Power)")
    for r in ROLES:
        print(f"{r:<8} " + "   ".join(f"{t // 2:>2} min {m(xp[r][t]):5.0f}" for t in ticks_at))
    print(f"\nErster Turm fällt     {m(first_tower) / 2:5.1f} min   (Referenz ~13–15 min)")
    print(f"Spiellänge            {m(length) / 2:5.1f} min   (Referenz ~28–32 min), Nexus-Siege {nexus}/{args.n}")
    print(f"Tote pro Spiel        {m(kills):5.1f}       (Referenz ~25–35)")
    print(f"Drakes pro Spiel      {m(drakes):5.1f}       (Referenz ~3–4)")
    print(f"Außenturm-Zerstörung  {m(structures):5.1f} von 6 Türmen")


if __name__ == "__main__":
    main()
