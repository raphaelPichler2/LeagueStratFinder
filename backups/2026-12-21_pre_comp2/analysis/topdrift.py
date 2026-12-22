import random, sys, collections
from multiprocessing import Pool
def one(job):
    path, sd = job
    import torch; torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.agents import HeuristicAgent
    from lolgame.mapgraph import Team, LANE_FIELDS, Lane, BASE
    from solvers.agent import NetAgent
    game = Game(load_config())
    top = set(LANE_FIELDS[Lane.TOP]) - {BASE[Team.BLUE], BASE[Team.RED]}
    ai = Team(sd % 2)
    agents = {ai: NetAgent(path), ai.other: HeuristicAgent()}
    s = game.initial_state(game.draft_random(random.Random(sd))); rng = random.Random(sd)
    n = k = 0
    while not s.terminal and s.tick < 20:
        uids = game.deciding_units(s); c = {}
        for t, ag in agents.items(): c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        game.apply(s, c, rng)
        for u in s.units:
            if u.team == ai and u.champ.role == "top":
                n += 1; k += u.field in top
    return path, k / n
if __name__ == "__main__":
    paths = sys.argv[1:]
    with Pool(14) as p: res = p.map(one, [(pa, sd) for pa in paths for sd in range(28)])
    for pa in paths:
        v = [r[1] for r in res if r[0] == pa]
        print(f"{pa}: Top in Top-Lane erste 5 min {100*sum(v)/len(v):.0f}%")
