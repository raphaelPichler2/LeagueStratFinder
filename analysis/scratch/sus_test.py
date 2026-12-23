"""sus calibration: (a) whole team sus+2 vs the same draft, (b) only the top laner sus 5 vs 1; heuristic, both sides."""
import sys, random, dataclasses, statistics as st, yaml
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from lolgame import Game, Team
from lolgame.config import DEFAULT_CONFIG_PATH, TeamsCfg, config_from_dict
from lolgame.agents import HeuristicAgent
def cfg(regen, poke):
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8")); d["comp"].update(sus_regen_pm=regen, sus_poke=poke)
    return config_from_dict(d)
def play(g, teams, seed):
    rng = random.Random(seed); s = g.initial_state(teams); a = HeuristicAgent()
    while not s.terminal:
        uids = g.deciding_units(s); cmds = {}
        cmds.update(a.act(g, s, [u for u in uids if s.units[u].team == Team.BLUE], rng))
        cmds.update(a.act(g, s, [u for u in uids if s.units[u].team == Team.RED], rng))
        g.apply(s, cmds, rng)
    return s.returns[0]
def team_up(team, d): return tuple(dataclasses.replace(c, sus=min(5, c.sus + d)) for c in team)
def top5(team): return tuple(dataclasses.replace(c, sus=5 if c.role == "top" else c.sus) for c in team)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
for regen, poke in [(0.0, 0.0), (1.5, 1.0)]:
    g = Game(cfg(regen, poke))
    for label, f in (("Team sus+4 (alle 5)", lambda b: team_up(b, 4)), ("nur Top sus 5", top5)):
        res = []
        for i in range(N):
            b = g.draft_random(random.Random(2000 + i)).blue
            b = tuple(dataclasses.replace(c, sus=1) for c in b)
            res.append(play(g, TeamsCfg(f(b), b), i)); res.append(-play(g, TeamsCfg(b, f(b)), i))
        print(f"sus_regen_pm {regen} sus_poke {poke}: {label} Payoff {st.mean(res):+.2f} ± {st.stdev(res)/len(res)**.5:.2f} (n={len(res)})", flush=True)
