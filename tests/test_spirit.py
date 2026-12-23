"""Team spirit (research rec. 3): solo shaping per unit and the per-unit solo value head."""
import numpy as np
import torch

from solvers.env import MacroEnv, solo_potential
from solvers.model import TeamPolicy


def test_solo_shaping_sums_to_zero_over_the_team():
    env = MacroEnv("heuristic", seed=3)
    out = env.reset()
    assert out.ureward.shape == (5,) and not out.ureward.any()
    rng = np.random.default_rng(0)
    seen = 0.0
    for _ in range(120):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in out.mask])
        out = env.step(acts, np.ones(5, dtype=np.int64))
        assert abs(float(out.ureward.sum())) < 1e-5     # only moves credit between teammates
        seen += float(np.abs(out.ureward).sum())
    assert seen > 0
    phi = solo_potential(env.game, env.s, env.team)
    assert abs(float(phi.sum())) < 1e-5


def test_checkpoint_without_solo_head_loads_and_head_starts_at_zero(tmp_path):
    net = TeamPolicy()
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("uvalue.")}
    torch.save(sd, tmp_path / "old.pt")
    new = TeamPolicy()
    new.load_checkpoint(tmp_path / "old.pt")
    x = torch.randn(3, 5, new.uvalue[0].in_features)
    assert torch.all(new.unit_values(x) == 0)
