import random, sys
from lolgame import Game, load_config
from lolgame.mapgraph import Team
from lolgame.agents import HeuristicAgent
from solvers.agent import NetAgent
g = Game(load_config())
N = int(sys.argv[1])
res = {"ki": [0,0,0,0], "heur": [0,0,0,0]}  # drakes, grubs, barons, heralds
for sd in range(N):
    s = g.initial_state(g.draft_random(random.Random(sd))); rng = random.Random(sd)
    ki = Team.BLUE if sd % 2 == 0 else Team.RED
    a = {ki: NetAgent("runs/v7_anchor3/model.pt"), ki.other: HeuristicAgent()}
    barons = {t: 0 for t in Team}
    while not s.terminal and s.tick < 240:
        dec = set(g.deciding_units(s)); cmds = {}
        for t in Team: cmds.update(a[t].act(g, s, [u.uid for u in s.units if u.team == t and u.uid in dec], rng))
        before = {t: s.baron_active(t) for t in Team}
        g.apply(s, cmds, rng)
        for t in Team:
            if s.baron_active(t) and not before[t]: barons[t] += 1
    for t, k in ((ki, "ki"), (ki.other, "heur")):
        ts = s.teams[t]
        res[k][0] += ts.drakes; res[k][1] += ts.grubs; res[k][2] += barons[t]
for k, v in res.items(): print(k, "per game: drakes %.2f grubs %.2f barons %.2f" % (v[0]/N, v[1]/N, v[2]/N))
