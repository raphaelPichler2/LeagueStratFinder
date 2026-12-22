"""Evaluate a trained policy against a scripted opponent on fixed seeds, both sides.

    uv run --group train python -m solvers.evaluate runs/ppo_vs_heur/model.pt --games 200
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from multiprocessing import Pool

from lolgame import Game, load_config
from lolgame.agents import HeuristicAgent, NoisyAgent, RandomAgent
from lolgame.mapgraph import Team
from lolgame.replay import play_match


def _one(job: tuple[str, str, int, bool, float, bool]) -> tuple[float, bool, bool, int]:
    path, opponent, seed, greedy, eps, draft = job
    from .agent import NetAgent
    game = Game(load_config())
    net = NetAgent(path, greedy=greedy)
    from lolgame.session import AGENTS
    opp = AGENTS[opponent]()                         # heuristic, heuristic_group, random, ...
    if eps > 0:
        opp = NoisyAgent(opp, eps)
    side = Team(seed % 2)
    blue, red = (net, opp) if side == Team.BLUE else (opp, net)
    # random draft as in training; the same draft for seed pairs (2k, 2k+1) -> each draft from both sides
    teams = game.draft_random(random.Random(seed // 2)) if draft else None
    s, _ = play_match(game, blue, red, seed=seed, record=False, teams=teams)
    return s.returns[side], s.winner == side, s.winner is not None, s.tick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--opponent", default="heuristic")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--eps", type=float, default=0.0, help="share of random opponent commands")
    ap.add_argument("--draft", action="store_true", help="random drafts as in training (default: config teams)")
    args = ap.parse_args()
    jobs = [(args.model, args.opponent, 10_000 + i, args.greedy, args.eps, args.draft) for i in range(args.games)]
    with Pool(12) as p:
        res = p.map(_one, jobs)
    rets = [r[0] for r in res]
    print(f"{args.model} vs {args.opponent} ({'greedy' if args.greedy else 'sampled'}"
          f"{', random drafts' if args.draft else ', config teams'}), {args.games} games:")
    print(f"  mean payoff {statistics.mean(rets):+.3f} +- {statistics.stdev(rets) / len(rets) ** 0.5:.3f}")
    print(f"  nexus wins {sum(r[1] for r in res)}, nexus losses {sum(r[2] and not r[1] for r in res)}, "
          f"time limit {sum(not r[2] for r in res)} (ahead there: {sum((not r[2]) and r[0] > 0 for r in res)})")
    print(f"  mean length {statistics.mean(r[3] for r in res) * load_config().time.tick_seconds / 60:.1f} min")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
