"""Does GA still act as free power? Blue's whole team GA+1 (or -1) vs the same draft, both sides, heuristic."""
import sys, random, dataclasses, statistics as st, yaml
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from lolgame import Game, Team
from lolgame.config import DEFAULT_CONFIG_PATH, TeamsCfg, config_from_dict
from lolgame.agents import HeuristicAgent
def cfg(pivot, slope):
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8")); d["power"].update(ga_pivot=pivot, ga_slope=slope)
    return config_from_dict(d)
def play(g, teams, seed):
    rng = random.Random(seed); s = g.initial_state(teams); a = HeuristicAgent(); minutes = None
    while not s.terminal:
        uids = g.deciding_units(s); cmds = {}
        cmds.update(a.act(g, s, [u for u in uids if s.units[u].team == Team.BLUE], rng))
        cmds.update(a.act(g, s, [u for u in uids if s.units[u].team == Team.RED], rng))
        g.apply(s, cmds, rng)
    return s.returns[0], s.tick / 4
def shift(team, d):
    return tuple(dataclasses.replace(c, ga=max(1, min(5, c.ga + d))) for c in team)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for pivot, slope in ((24000, 0.25), (27000, 0.25), (24000, 0.2)):
    g = Game(cfg(pivot, slope)); res = []; early = []
    for i in range(N):
        b = g.draft_random(random.Random(1000 + i)).blue
        for flip in (False, True):
            hi, lo = shift(b, +1), b
            teams = (lo, r) if False else None
            # the GA+1 copy plays blue in one game and red in the other, against the same red draft
            if not flip:
                p, m = play(g, TeamsCfg(shift(b, +1), b), i); res.append(p)
            else:
                p, m = play(g, TeamsCfg(b, shift(b, +1)), i); res.append(-p)
    print(f"ga_pivot {pivot or 'gold_pivot'} ga_slope {slope}: Team mit GA+1 Payoff {st.mean(res):+.2f} ± {st.stdev(res)/len(res)**.5:.2f} (n={len(res)})", flush=True)
