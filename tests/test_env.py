"""RL interface: every legal command has a vocabulary index, observations do not leak hidden enemies."""
import random

import pytest

np = pytest.importorskip("numpy")

from lolgame import Game, load_config  # noqa: E402
from lolgame.agents import RandomAgent  # noqa: E402
from lolgame.engine import MoveCmd  # noqa: E402
from lolgame.mapgraph import Team  # noqa: E402
from solvers.env import N_FIELDS, OBS_DIM, cmd_index, decode, encode, masks  # noqa: E402


def test_vocabulary_covers_all_legal_commands_and_roundtrips():
    game = Game(load_config())
    s = game.initial_state()
    rng = random.Random(0)
    agent = RandomAgent()
    for _ in range(400):
        if s.terminal:
            break
        for uid in game.deciding_units(s):
            u = s.units[uid]
            for c in game.legal_actions(s, uid):
                st = c.stance if isinstance(c, MoveCmd) else 1
                assert decode(cmd_index(c), u.field, st) == c
        game.apply(s, agent.act(game, s, game.deciding_units(s), rng), rng)


def test_observation_hides_enemies_in_fog():
    game = Game(load_config())
    s = game.initial_state()
    obs, units = encode(game, s, Team.BLUE)
    assert obs.shape == (OBS_DIM,) and units.shape[0] == 5
    enemy = s.units[5]
    enemy.field = next(f for f in range(N_FIELDS) if f not in game.vision(s, Team.BLUE))
    obs2, _ = encode(game, s, Team.BLUE)
    enemy.field = next(f for f in range(N_FIELDS) if f not in game.vision(s, Team.BLUE) and f != enemy.field)
    obs3, _ = encode(game, s, Team.BLUE)
    assert np.array_equal(obs2, obs3)            # where an unseen enemy stands does not change the observation
    m, dec, sdec = masks(game, s, Team.BLUE)
    assert dec.all() and m.any(axis=1).all() and sdec.all()


def test_shaping_is_exactly_potential_based():
    """Discounted shaping over a whole game must telescope to -phi(start) = 0 (no reward for delaying the end)."""
    import numpy as np
    from solvers.env import MacroEnv
    gamma = 0.99
    env = MacroEnv("random", seed=3, shaping=1.0, gamma=gamma)
    out = env.reset()
    rng = np.random.default_rng(0)
    total_shaped, total_plain, disc = 0.0, 0.0, 1.0
    while True:
        acts = np.array([rng.choice(np.flatnonzero(m)) if m.any() else 0 for m in out.mask])
        out = env.step(acts, rng.integers(0, 4, size=5))
        if out.done:
            total_shaped += disc * out.reward
            total_plain += disc * out.info["return"]
            break
        total_shaped += disc * out.reward
        disc *= gamma
    assert abs(total_shaped - total_plain) < 1e-6


def _first_seen_enemy(game, s, rng, team):
    """Play random moves until `team` sees an alive enemy outside the enemy base; return (memory, enemy)."""
    from solvers.env import Memory
    from lolgame.mapgraph import BASE
    mem = Memory()
    agent = RandomAgent()
    for _ in range(2000):
        vis = game.vision(s, team)
        encode(game, s, team, mem)
        for u in s.units:
            if u.team != team and u.alive and u.field in vis and u.field != BASE[team.other]:
                return mem, u
        game.apply(s, agent.act(game, s, game.deciding_units(s), rng), rng)
    raise AssertionError("never saw an enemy")


def test_memory_remembers_last_seen_and_does_not_leak():
    from solvers.env import BASE_OBS_DIM, MEM_ENEMY_FEATS, Memory
    game = Game(load_config())
    s = game.initial_state()
    rng = random.Random(5)
    mem, enemy = _first_seen_enemy(game, s, rng, Team.BLUE)
    seen_field, seen_tick = enemy.field, s.tick
    i = [u.uid for u in s.units if u.team == Team.RED].index(enemy.uid)
    # move the enemy into fog and let time pass: memory keeps the old field, age grows, the true field is hidden
    fog = [f for f in range(N_FIELDS) if f not in game.vision(s, Team.BLUE) and f != seen_field]
    s.tick += 8
    enemy.field = fog[0]
    obs_a, _ = encode(game, s, Team.BLUE, _copy(mem))
    enemy.field = fog[1]
    obs_b, _ = encode(game, s, Team.BLUE, _copy(mem))
    assert np.array_equal(obs_a, obs_b)
    block = obs_a[BASE_OBS_DIM + i * MEM_ENEMY_FEATS: BASE_OBS_DIM + (i + 1) * MEM_ENEMY_FEATS]
    assert block[0] == 1.0 and block[1 + int(seen_field)] == 1.0 and block[1:1 + N_FIELDS].sum() == 1.0
    assert abs(block[1 + N_FIELDS] - (s.tick - seen_tick) / 40) < 1e-6
    # a fresh memory knows nothing beyond the tick-0 base assumption
    fresh, _ = encode(game, s, Team.BLUE, Memory())
    assert not np.array_equal(fresh, obs_a)


def _copy(mem):
    import copy
    return copy.deepcopy(mem)


def test_old_checkpoint_loads_with_zero_memory_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from solvers.env import BASE_OBS_DIM, N_ACTIONS, OBS_DIM, UNIT_SELF_DIM
    from solvers.model import TeamPolicy
    torch.manual_seed(0)
    old = TeamPolicy()
    sd = old.state_dict()
    sd["trunk.0.weight"] = sd["trunk.0.weight"][:, :BASE_OBS_DIM].clone()   # a pre-memory checkpoint
    torch.save(sd, tmp_path / "old.pt")
    new = TeamPolicy()
    new.load_checkpoint(tmp_path / "old.pt")
    with torch.no_grad():
        old.trunk[0].weight[:, BASE_OBS_DIM:] = 0.0                             # what the old net computed
        obs = torch.randn(4, OBS_DIM)
        units = torch.randn(4, 5, UNIT_SELF_DIM)
        mask = torch.ones(4, 5, N_ACTIONS, dtype=torch.bool)
        act = torch.randint(0, N_ACTIONS, (4, 5))
        la, sa, va = old(obs, units, mask, act)
        lb, sb, vb = new(obs, units, mask, act)
        obs[:, BASE_OBS_DIM:] = torch.randn(4, OBS_DIM - BASE_OBS_DIM)
        lc, _, _ = new(obs, units, mask, act)
    assert torch.allclose(la, lb) and torch.allclose(va, vb) and torch.allclose(lb, lc) and torch.allclose(sa, sb)


def test_random_draft_one_champion_per_role_from_pool():
    import random as _r
    from lolgame import Game, load_config
    g = Game(load_config())
    pool = {c.name for c in g.cfg.teams.blue + g.cfg.teams.red}
    roles = [c.role for c in g.cfg.teams.blue]
    rng = _r.Random(1)
    seen = set()
    for _ in range(200):
        t = g.draft_random(rng)
        for side in (t.blue, t.red):
            assert [c.role for c in side] == roles
            assert {c.name for c in side} <= pool
        seen.add((tuple(c.name for c in t.blue), tuple(c.name for c in t.red)))
        s = g.initial_state(t)
        assert [u.champ for u in s.units] == list(t.blue + t.red)
    assert len(seen) > 150          # 1024 possible matchups


def test_league_env_hands_out_the_net_opponent_and_plays_to_the_end():
    """League self-play game: the env exposes the opponent's view and takes its actions; full game runs."""
    import numpy as np
    from solvers.env import MacroEnv
    env = MacroEnv("league", seed=5, mix=(1.0, 0.0, 0.0))
    out = env.reset()
    assert out.opp_id == 0 and out.opp is not None
    rng = np.random.default_rng(0)
    pick = lambda m: np.array([rng.choice(np.flatnonzero(r)) if r.any() else 0 for r in m])  # noqa: E731
    for _ in range(2000):
        o_obs, o_units, o_mask, o_dec, o_sdec = out.opp
        assert o_obs.shape == out.obs.shape and o_mask.shape == out.mask.shape
        out = env.step(pick(out.mask), rng.integers(0, 4, 5), pick(o_mask), rng.integers(0, 4, 5))
        if out.done:
            assert out.info["opp"] == "self" and out.opp is not None    # next game already started
            break
    else:
        raise AssertionError("game did not end")


def test_league_env_falls_back_to_self_without_snapshots_and_uses_them_when_set():
    from solvers.env import MacroEnv
    env = MacroEnv("league", seed=1, mix=(0.0, 1.0, 0.0))
    assert env.reset().opp_id == 0
    env.snap_ids = (3, 4)
    assert env.reset().opp_id in (3, 4)
    env = MacroEnv("league", seed=1, mix=(0.0, 0.0, 1.0))
    out = env.reset()
    assert out.opp_id == -1 and out.opp is None


def test_pre_autoregressive_checkpoint_keeps_its_stances(tmp_path):
    """A checkpoint whose stance head did not see the command loads with zero weights for the command embedding:
    same stance logits for every command, i.e. exactly the old factored policy."""
    torch = pytest.importorskip("torch")
    from solvers.env import N_ACTIONS, OBS_DIM, UNIT_SELF_DIM
    from solvers.model import ACT_EMB, TeamPolicy
    torch.manual_seed(1)
    ref = TeamPolicy()
    sd = ref.state_dict()
    sd["stance.0.weight"] = sd["stance.0.weight"][:, :-ACT_EMB].clone()
    del sd["act_emb.weight"]
    torch.save(sd, tmp_path / "v7a.pt")
    net = TeamPolicy()
    net.load_checkpoint(tmp_path / "v7a.pt")
    with torch.no_grad():
        obs, units = torch.randn(3, OBS_DIM), torch.randn(3, 5, UNIT_SELF_DIM)
        mask = torch.ones(3, 5, N_ACTIONS, dtype=torch.bool)
        _, s1, _ = net(obs, units, mask, torch.zeros(3, 5, dtype=torch.long))
        _, s2, _ = net(obs, units, mask, torch.randint(0, N_ACTIONS, (3, 5)))
        x, _, _ = ref.heads(obs, units, mask)
        w, b = sd["stance.0.weight"], sd["stance.0.bias"]
        s_old = ref.stance[2](torch.relu(x @ w.T + b))
    assert torch.allclose(s1, s2) and torch.allclose(s1, s_old, atol=1e-5)


def test_stacked_policy_matches_each_net():
    torch = pytest.importorskip("torch")
    from solvers.env import N_ACTIONS, OBS_DIM, UNIT_SELF_DIM
    from solvers.model import StackedPolicy, TeamPolicy
    torch.manual_seed(2)
    nets = [TeamPolicy().eval() for _ in range(3)]
    sp = StackedPolicy(nets)
    obs, units = torch.randn(3, 4, OBS_DIM), torch.randn(3, 4, 5, UNIT_SELF_DIM)
    mask = torch.rand(3, 4, 5, N_ACTIONS) > 0.5
    mask[..., 0] = True
    act = torch.randint(0, N_ACTIONS, (3, 4, 5))
    lg, sl = sp.logits(obs, units, mask, act)
    with torch.no_grad():
        for k, n in enumerate(nets):
            l1, s1, _ = n(obs[k], units[k], mask[k], act[k])
            assert torch.allclose(lg[k], l1, atol=1e-4) and torch.allclose(sl[k], s1, atol=1e-4)
    a, st = sp.act(obs, units, mask)
    assert a.shape == (3, 4, 5) and st.shape == (3, 4, 5)
    assert bool(torch.gather(mask, -1, a.unsqueeze(-1)).all())


def test_anchor_labels_only_for_roles_and_early_ticks():
    from solvers.env import MacroEnv, VOCAB
    env = MacroEnv("heuristic", seed=3, anchor=(8, frozenset({"top"})))
    out = env.reset()
    seen = 0
    for _ in range(40):
        own = [u for u in env.s.units if u.team == env.team]
        lab = out.teach
        assert lab is not None and lab.shape == (2, 5)
        for i, u in enumerate(own):
            if lab[0, i] >= 0:
                seen += 1
                assert u.champ.role == "top" and env.s.tick < 8 and out.mask[i, lab[0, i]]
            else:
                assert lab[1, i] == -1
        acts = np.array([int(np.flatnonzero(m)[0]) for m in out.mask])
        out = env.step(acts, np.ones(5, dtype=np.int64))
    assert seen > 0
