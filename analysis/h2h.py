"""Head-to-head vs league5 (random drafts, both sides): exploiter, and 'lane first, then league5' hybrids."""
import random, statistics, sys
from multiprocessing import Pool

import os
BASE_M = os.environ.get("BASE_M", "runs/v7_bc_league5/model.pt")


class RoleLane:
    """The net plays, but units of `roles` follow the lane teacher until tick `switch`."""
    def __init__(self, early, net, switch, roles):
        self.early, self.net, self.switch, self.roles = early, net, switch, roles

    def act(self, game, s, uids, rng):
        out = self.net.act(game, s, uids, rng)
        if s.tick < self.switch:
            ear = self.early.act(game, s, uids, rng)
            for u in uids:
                if s.units[u].champ.role in self.roles and u in ear:
                    out[u] = ear[u]
        return out


class Hybrid:
    """Teacher agent until tick `switch`, then the net. The net sees every tick (keeps its memory)."""
    def __init__(self, early, net, switch):
        self.early, self.net, self.switch = early, net, switch

    def act(self, game, s, uids, rng):
        late = self.net.act(game, s, uids, rng)
        return late if s.tick >= self.switch else self.early.act(game, s, uids, rng)


def make(name):
    from solvers.agent import NetAgent
    from lolgame.agents import GroupHeuristicAgent
    if name.startswith("runs/"):
        return NetAgent(name)
    if name == "exploit":
        return NetAgent("runs/v7_exploit1/model.pt")
    if name == "league5":
        return NetAgent(BASE_M)
    if name.startswith("role:"):
        roles, sw = name[5:].split("@")
        return RoleLane(GroupHeuristicAgent(group_minute=99.0), NetAgent(BASE_M), int(sw), set(roles.split("+")))
    kind, sw = name.split("@")
    early = NetAgent("runs/v7_bc/model.pt") if kind == "bc" else GroupHeuristicAgent(group_minute=99.0)
    return Hybrid(early, NetAgent(BASE_M), int(sw))


def one(job):
    import os
    name, sd = job
    import torch
    torch.set_num_threads(1)
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team, LANE_FIELDS, Lane, BASE
    game = Game(load_config())
    me = Team(sd % 2)
    from lolgame.agents import HeuristicAgent, GroupHeuristicAgent
    opp = os.environ.get("OPP", "league5")
    agents = {me: make(name), me.other: HeuristicAgent() if opp == "heur" else GroupHeuristicAgent() if opp == "heur2" else make("league5")}
    s = game.initial_state(game.draft_random(random.Random(sd // 2), float(os.environ.get("CHAMP_RAND", "0"))))
    rng = random.Random(sd)
    mid = set(LANE_FIELDS[Lane.MID]) - {BASE[Team.BLUE], BASE[Team.RED]}
    m5 = n5 = 0
    while not s.terminal:
        uids = game.deciding_units(s)
        c = {}
        for t, ag in agents.items():
            c.update(ag.act(game, s, [u for u in uids if s.units[u].team == t], rng))
        game.apply(s, c, rng)
        if s.tick <= 20:
            n5 += 1
            m5 += sum(1 for u in s.units if u.team == me and u.alive and u.field in mid)
    return name, s.returns[me], s.winner == me, m5 / max(n5, 1)


if __name__ == "__main__":
    names = sys.argv[1].split(",")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    with Pool(14) as p:
        res = p.map(one, [(nm, sd) for nm in names for sd in range(n)])
    for nm in names:
        r = [x for x in res if x[0] == nm]
        rets = [x[1] for x in r]
        opp = os.environ.get("OPP") or os.environ.get("BASE_M", "league5")
        cr = os.environ.get("CHAMP_RAND", "0")
        tag = f" (champ_rand {cr})" if cr not in ("0", "0.0") else ""
        print(f"{nm:12s} vs {opp}{tag}: payoff {statistics.mean(rets):+.3f} +- {statistics.stdev(rets)/len(rets)**.5:.3f} | "
              f"wins {sum(x[2] for x in r)}/{len(r)} | Mid-Champs erste 5 min {statistics.mean(x[3] for x in r):.2f}")
