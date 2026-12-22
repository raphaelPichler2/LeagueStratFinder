"""Coordinate search for fight parameters against the fight-lab targets.

    uv run python analysis/tune_fight.py [--n 2000]

Prints the best overrides; copy them into configs/default.yaml after a sanity check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fight_lab import load_with_overrides, run  # noqa: E402

PARAMS = {   # key: (lo, hi, step); the search starts from the current config value
    "fight.dmg_per_round": (0.3, 1.6, 0.1),
    "fight.power_exponent": (0.5, 2.0, 0.15),
    "fight.team_noise_sigma": (0.0, 1.0, 0.08),
    "fight.noise_size_exp": (0.3, 3.0, 0.2),
    "fight.burst_size_exp": (0.0, 2.0, 0.2),
    "fight.unit_noise_sigma": (0.0, 0.8, 0.08),
    "fight.dur_exp": (0.2, 1.5, 0.15),
    "fight.reach_dive": (0.0, 0.3, 0.04),
    "fight.chase_per_extra": (0.0, 3.0, 0.3),
    "fight.engage_burst": (1.0, 1.8, 0.1),
    "fight.surprise_burst": (1.0, 1.8, 0.1),
    "fight.minion_k0": (0.0, 1.0, 0.1),
    "fight.retreat_margin": (1.0, 1.8, 0.1),
    "fight.midfight_escape": (-3.5, 0.5, 0.4),
    "fight.teamfight_escape": (-1.0, 3.0, 0.4),
    "power.gold_exponent": (0.3, 2.2, 0.1),
}


def current(key: str) -> float:
    import yaml
    from fight_lab import DEFAULT_CONFIG_PATH
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    node = d
    for p in key.split("."):
        node = node[int(p)] if isinstance(node, list) else node[p]
    return float(node)


def evaluate(vals: dict[str, float], n: int) -> float:
    cfg = load_with_overrides([f"{k}={v}" for k, v in vals.items()])
    misses, loss = run(cfg, n, quiet=True)
    return loss + 0.002 * misses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--passes", type=int, default=4)
    args = ap.parse_args()
    vals = {k: current(k) for k in PARAMS}
    steps = {k: v[2] for k, v in PARAMS.items()}
    best = evaluate(vals, args.n)
    print(f"start loss {best:.4f}", flush=True)
    for p in range(args.passes):
        for k, (lo, hi, _) in PARAMS.items():
            for direction in (+1, -1):
                improved = True
                while improved:
                    improved = False
                    cand = dict(vals)
                    cand[k] = round(min(hi, max(lo, vals[k] + direction * steps[k])), 3)
                    if cand[k] == vals[k]:
                        break
                    loss = evaluate(cand, args.n)
                    if loss < best:
                        best, vals, improved = loss, cand, True
                        print(f"pass {p} {k} = {cand[k]}  loss {best:.4f}", flush=True)
        steps = {k: v / 2 for k, v in steps.items()}
    print("\nbest:", " ".join(f"{k}={v}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
