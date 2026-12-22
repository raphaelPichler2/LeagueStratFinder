"""Find viewer seeds (KI blue vs heuristic red, random draft) with KI mid stacks in the first 5 minutes."""
import sys
from multiprocessing import Pool

RUN = sys.argv[1] if len(sys.argv) > 1 else "v7_bc_league6"


def one(seed):
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.session import Session, AGENTS
    from lolgame.mapgraph import Team, LANE_FIELDS, Lane, BASE
    from solvers.agent import NetAgent
    AGENTS["ki"] = lambda: NetAgent(f"runs/{RUN}/model.pt")
    game = Game(load_config())
    ses = Session(game, "ki", "heuristic", seed, random_teams=True)
    mid = set(LANE_FIELDS[Lane.MID]) - {BASE[Team.BLUE], BASE[Team.RED]}
    best, best_tick, roles = 0, None, None
    while not ses.state.terminal and ses.state.tick < 20:
        ses.step()
        s = ses.state
        inmid = [u for u in s.units if u.team == Team.BLUE and u.alive and u.field in mid]
        if len(inmid) > best:
            best, best_tick, roles = len(inmid), s.tick, [u.champ.role for u in inmid]
    return seed, best, best_tick, roles


if __name__ == "__main__":
    with Pool(14) as p:
        res = p.map(one, range(1, 57))
    import collections
    print("max KI champions in mid lane, first 5 min:", collections.Counter(r[1] for r in res))
    for seed, b, t, roles in sorted(res, key=lambda r: -r[1])[:8]:
        print(f"seed {seed}: {b} in Mid bei Tick {t} ({', '.join(roles)})")
