import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lolgame import Game, load_config  # noqa: E402
from lolgame.engine import MoveCmd  # noqa: E402
from lolgame.mapgraph import Field, Team  # noqa: E402
from solvers.env import N_ACTIONS, OBS_DIM, VOCAB, Memory, encode, masks  # noqa: E402


def _batch(n=3, seed=0):
    game = Game(load_config())
    s = game.initial_state(game.draft_random(random.Random(seed)))
    from lolgame.agents import HeuristicAgent
    ag = {t: HeuristicAgent() for t in Team}
    rng = random.Random(seed)
    obs, units, mask = [], [], []
    mem = Memory()
    while len(obs) < n:
        for _ in range(7):
            dec = set(game.deciding_units(s))
            cmds = {}
            for t in Team:
                cmds.update(ag[t].act(game, s, [u.uid for u in s.units if u.team == t and u.uid in dec], rng))
            game.apply(s, cmds, rng)
        o, u = encode(game, s, Team.BLUE, mem)
        m, _, _ = masks(game, s, Team.BLUE)
        obs.append(o), units.append(u), mask.append(m)
    f = lambda x: torch.from_numpy(np.stack(x))  # noqa: E731
    return f(obs), f(units), f(mask)


def test_pointer_order_matches_vocab():
    from solvers.entity import N_MOVE
    for f in Field:
        for m, c in enumerate(VOCAB[4 * int(f):4 * int(f) + 4]):
            assert isinstance(c, MoveCmd) and c.dest == f
            assert (m == 1) == c.ward and (m == 2) == c.sweep and (m == 3) == c.tp
    assert not isinstance(VOCAB[N_MOVE], MoveCmd)


def test_entity_shapes_mask_and_stance_depends_on_command():
    from solvers.entity import EntityPolicy
    torch.manual_seed(0)
    net = EntityPolicy().eval()
    obs, units, mask = _batch()
    assert obs.shape[1] == OBS_DIM
    with torch.no_grad():
        a, st, lg, sl, v = net.act(obs, units, mask)
        assert lg.shape == (3, 5, N_ACTIONS) and sl.shape[:2] == (3, 5) and v.shape == (3,)
        assert bool(mask.gather(-1, a.unsqueeze(-1)).all())          # only legal commands are drawn
        lg2, s1, v2 = net(obs, units, mask, a)
        assert torch.allclose(lg, lg2) and torch.allclose(v, v2) and torch.allclose(sl, s1)
        _, s2, _ = net(obs, units, mask, torch.randint(0, N_ACTIONS, (3, 5)))
        assert not torch.allclose(s1, s2)


def test_stacked_entity_and_mixed_stack_match_each_net():
    from solvers.entity import EntityPolicy
    from solvers.model import MixedStack, TeamPolicy
    torch.manual_seed(1)
    nets = [EntityPolicy().eval(), TeamPolicy().eval(), EntityPolicy().eval()]
    obs, units, mask = _batch(4, seed=3)
    k = len(nets)
    O, U, M = (x.unsqueeze(0).expand(k, *x.shape).contiguous() for x in (obs, units, mask))
    acts = torch.randint(0, N_ACTIONS, (k, 4, 5))
    lg, sl = MixedStack(nets).logits(O, U, M, acts)
    for j, n in enumerate(nets):
        with torch.no_grad():
            l1, s1, _ = n(obs, units, mask, acts[j])
        assert torch.allclose(lg[j], l1, atol=1e-4) and torch.allclose(sl[j], s1, atol=1e-4)
    a, st = MixedStack(nets).act(O, U, M)
    assert a.shape == (k, 4, 5) and bool(M.gather(-1, a.unsqueeze(-1)).all())


def test_load_policy_detects_arch(tmp_path):
    from solvers.entity import EntityPolicy
    from solvers.model import TeamPolicy, checkpoint_arch, load_policy
    torch.save(EntityPolicy().state_dict(), tmp_path / "e.pt")
    torch.save(TeamPolicy().state_dict(), tmp_path / "m.pt")
    assert checkpoint_arch(tmp_path / "e.pt") == "entity" and checkpoint_arch(tmp_path / "m.pt") == "mlp"
    assert isinstance(load_policy(tmp_path / "e.pt"), EntityPolicy)
    assert isinstance(load_policy(tmp_path / "m.pt"), TeamPolicy)


def test_ar_act_matches_teacher_forced_forward_and_is_causal():
    from solvers.entity import ARPolicy
    torch.manual_seed(2)
    net = ARPolicy().eval()
    obs, units, mask = _batch(4, seed=5)
    with torch.no_grad():
        a, st, lg, sl, q = net.act(obs, units, mask)
        assert q.shape == (4, 6) and bool(mask.gather(-1, a.unsqueeze(-1)).all())
        lg2, sl2, q2 = net(obs, units, mask, a, st)
        assert torch.allclose(lg, lg2, atol=1e-4) and torch.allclose(sl, sl2, atol=1e-4)
        assert torch.allclose(q, q2, atol=1e-4)
        _, _, v = net.heads(obs, units, mask)
        assert torch.allclose(v, q[:, 0], atol=1e-5)
        # changing unit 2's decision leaves units 0..2 untouched (causal), but may change units 3, 4 and q_3..q_5
        a3 = a.clone()
        a3[:, 2] = torch.where(mask[:, 2].sum(-1) > 1, (mask[:, 2].float() * torch.rand(4, N_ACTIONS)).argmax(-1), a[:, 2])
        lg3, _, q3 = net(obs, units, mask, a3, st)
        assert torch.allclose(lg3[:, :3], lg[:, :3], atol=1e-5) and torch.allclose(q3[:, :3], q[:, :3], atol=1e-5)


def test_stacked_ar_matches_each_net():
    from solvers.entity import ARPolicy
    from solvers.model import MixedStack, TeamPolicy
    torch.manual_seed(3)
    nets = [ARPolicy().eval(), TeamPolicy().eval(), ARPolicy().eval()]
    obs, units, mask = _batch(3, seed=7)
    k = len(nets)
    O, U, M = (x.unsqueeze(0).expand(k, *x.shape).contiguous() for x in (obs, units, mask))
    acts = torch.stack([torch.where(M[j].sum(-1) > 1, (M[j].float() * torch.rand(3, 5, N_ACTIONS)).argmax(-1),
                                    torch.zeros(3, 5, dtype=torch.long)) for j in range(k)])
    sts = torch.randint(0, 4, (k, 3, 5))
    lg, sl = MixedStack(nets).logits_with_stances(O, U, M, acts, sts)
    for j, n in enumerate(nets):
        with torch.no_grad():
            l1, s1, _ = n(obs, units, mask, acts[j], sts[j])
        assert torch.allclose(lg[j], l1, atol=1e-4) and torch.allclose(sl[j], s1, atol=1e-4)
    a, st = MixedStack(nets).act(O, U, M)
    assert a.shape == (k, 3, 5) and bool(M.gather(-1, a.unsqueeze(-1)).all())


def test_load_policy_detects_ar(tmp_path):
    from solvers.entity import ARPolicy
    from solvers.model import checkpoint_arch, load_policy
    torch.save(ARPolicy().state_dict(), tmp_path / "ar.pt")
    assert checkpoint_arch(tmp_path / "ar.pt") == "entity_ar"
    assert isinstance(load_policy(tmp_path / "ar.pt"), ARPolicy)


def test_credit_policy_consistent_and_stackable(tmp_path):
    from solvers.entity import CreditPolicy
    from solvers.model import MixedStack, checkpoint_arch, load_policy
    torch.manual_seed(4)
    net = CreditPolicy().eval()
    obs, units, mask = _batch(3, seed=9)
    with torch.no_grad():
        a, st, lg, sl, q = net.act(obs, units, mask)
        lg2, sl2, q2 = net(obs, units, mask, a, st)
        assert q.shape == (3, 6)
        assert torch.allclose(lg, lg2, atol=1e-5) and torch.allclose(sl, sl2, atol=1e-5) and torch.allclose(q, q2, atol=1e-5)
        lgs, sls = MixedStack([net]).logits(obs[None], units[None], mask[None], a[None])
        assert torch.allclose(lgs[0], lg, atol=1e-4) and torch.allclose(sls[0], sl, atol=1e-4)
    torch.save(net.state_dict(), tmp_path / "cr.pt")
    assert checkpoint_arch(tmp_path / "cr.pt") == "entity_cr"
    assert isinstance(load_policy(tmp_path / "cr.pt"), CreditPolicy)


def test_credit_critic_does_not_touch_policy_params():
    from solvers.entity import CreditPolicy
    torch.manual_seed(5)
    net = CreditPolicy()
    obs, units, mask = _batch(2, seed=11)
    a, st, _, _, _ = net.act(obs, units, mask)
    _, _, q = net(obs, units, mask, a, st)
    q[:, 1:].sum().backward()                       # q_1..q_5 only (q_0 is the encoder value head)
    for name, prm in net.named_parameters():
        top = name.split(".")[0]
        if top in CreditPolicy.ENCODER or top in ("move_q", "move_k", "other", "act_field", "act_mod", "act_other",
                                                  "stance", "ptr_scale"):
            assert prm.grad is None or float(prm.grad.abs().max()) == 0.0, name
