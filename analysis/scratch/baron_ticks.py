import random, collections, math, sys
from dataclasses import replace
from lolgame import Game, load_config
from lolgame.agents import HeuristicAgent
from lolgame.mapgraph import Team
game = Game(load_config())
snaps = collections.defaultdict(list)
for sd in range(30):
    b, r = HeuristicAgent(), HeuristicAgent(); rng = random.Random(sd); s = game.initial_state(game.draft_random(random.Random(sd)))
    while not s.terminal:
        uids = game.deciding_units(s); c = {}
        c.update(b.act(game, s, [u for u in uids if s.units[u].team == Team.BLUE], rng))
        c.update(r.act(game, s, [u for u in uids if s.units[u].team == Team.RED], rng))
        game.apply(s, c, rng)
        m = s.tick * 15 / 60
        if m in (20, 30):
            s.baron.kind = "baron"
            mean_hit = sum(game._obj_hit(u) for u in s.units) / 10
            for t in Team:
                snaps[m].append((mean_hit, sorted((game._obj_hit(u) for u in s.team_units(t)), reverse=True)))
for k in (1.6, 1.8, 2.0):
    for m in (20, 30):
        for n in (5, 4, 3):
            v = [math.ceil(k * 5 * mh / sum(h[:n])) for mh, h in snaps[m]]; c = collections.Counter(v)
            print(f"hp_five_hits {k}, min {m:.0f}, {n} Champs: " + ", ".join(f"{t} Ticks {c[t]/len(v):.0%}" for t in sorted(c)))
