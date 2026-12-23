"""Policy/value network: shared trunk over the team observation, one shared command head and one shared stance
head per own unit. The stance head also sees an embedding of the command the unit just drew (autoregressive per
unit), so the stance can depend on where the unit goes."""

from __future__ import annotations

import torch
from torch import nn

from .env import N_ACTIONS, N_STANCES, OBS_DIM, UNIT_SELF_DIM

ACT_EMB = 32


class TeamPolicy(nn.Module):
    arch = "mlp"

    def __init__(self, hidden: int = 512, head: int = 256):
        super().__init__()
        unit_in = hidden + UNIT_SELF_DIM + 5
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(unit_in, head), nn.ReLU(), nn.Linear(head, N_ACTIONS))
        self.act_emb = nn.Embedding(N_ACTIONS, ACT_EMB)
        self.stance = nn.Sequential(nn.Linear(unit_in + ACT_EMB, head), nn.ReLU(), nn.Linear(head, N_STANCES))
        self.value = nn.Sequential(nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, 1))
        self.register_buffer("slots", torch.eye(5))
        # per-unit value of the solo shaping (team spirit, research rec. 3); registered last so optimizer states
        # saved before it still line up, output layer zero so it starts neutral
        self.uvalue = nn.Sequential(nn.Linear(unit_in, head), nn.ReLU(), nn.Linear(head, 1))
        nn.init.zeros_(self.uvalue[2].weight)
        nn.init.zeros_(self.uvalue[2].bias)

    def load_checkpoint(self, path, map_location=None) -> None:
        """Load a state dict. Input weights that are narrower than ours (observation features or the stance head's
        command embedding appended since) are padded with zeros, so the loaded net computes exactly what it did
        before and learns to use the new inputs. A missing command embedding keeps its fresh init."""
        sd = torch.load(path, map_location=map_location)
        own_sd = self.state_dict()
        for k in ("trunk.0.weight", "stance.0.weight"):
            w, own = sd[k], own_sd[k]
            if w.shape[1] < own.shape[1]:
                pad = torch.zeros(w.shape[0], own.shape[1] - w.shape[1], dtype=w.dtype, device=w.device)
                sd[k] = torch.cat([w, pad], dim=1)
        if "act_emb.weight" not in sd:
            sd["act_emb.weight"] = own_sd["act_emb.weight"]
        for k in own_sd:                   # checkpoints from before the solo value head
            if k.startswith("uvalue.") and k not in sd:
                sd[k] = own_sd[k]
        self.load_state_dict(sd)   # raises on any other shape change (e.g. map/vocab change): train fresh

    def heads(self, obs: torch.Tensor, units: torch.Tensor, mask: torch.Tensor):
        """-> per-unit input x [B, 5, X], masked command logits [B, 5, A], value [B]."""
        h = self.trunk(obs)
        b = obs.shape[0]
        x = torch.cat([h.unsqueeze(1).expand(b, 5, h.shape[-1]), units, self.slots.expand(b, 5, 5)], dim=-1)
        return x, self.head(x).masked_fill(~mask, -1e9), self.value(h).squeeze(-1)

    def unit_values(self, x: torch.Tensor) -> torch.Tensor:
        """Per-unit input x [B, 5, X] -> solo-shaping value per unit [B, 5]."""
        return self.uvalue(x).squeeze(-1)

    def stance_logits(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.stance(torch.cat([x, self.act_emb(actions)], dim=-1))

    def forward(self, obs: torch.Tensor, units: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor, stances=None):
        """obs [B, OBS_DIM], units [B, 5, U], mask [B, 5, A], actions [B, 5] -> masked logits [B, 5, A],
        stance logits given those actions [B, 5, S], value [B]."""
        x, logits, v = self.heads(obs, units, mask)
        return logits, self.stance_logits(x, actions), v

    def act(self, obs: torch.Tensor, units: torch.Tensor, mask: torch.Tensor, greedy: bool = False):
        """Draw command, then stance given the command. -> actions [B, 5], stances [B, 5], logits, stance logits,
        value."""
        x, logits, v = self.heads(obs, units, mask)
        self.last_x = x                    # per-unit input of this call (team spirit reads the solo value off it)
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        sl = self.stance_logits(x, a)
        st = sl.argmax(-1) if greedy else torch.distributions.Categorical(logits=sl).sample()
        return a, st, logits, sl, v


class StackedPolicy:
    """K frozen TeamPolicy nets evaluated in one batched pass (league snapshots): weights stacked along a model
    axis, inputs [K, B, ...]. Same maths as TeamPolicy.act, without the value head."""

    def __init__(self, nets: list[TeamPolicy]):
        def st(get):
            return torch.stack([get(n).detach() for n in nets])
        self.k = len(nets)
        self.lin = {}
        for name in ("trunk.0", "trunk.2", "head.0", "head.2", "stance.0", "stance.2"):
            mod, idx = name.split(".")
            self.lin[name] = (st(lambda n: getattr(n, mod)[int(idx)].weight), st(lambda n: getattr(n, mod)[int(idx)].bias))
        self.emb = st(lambda n: n.act_emb.weight)                 # [K, A, E]
        self.slots = nets[0].slots

    def _l(self, name: str, x: torch.Tensor) -> torch.Tensor:
        w, b = self.lin[name]                                   # [K, out, in], [K, out]
        shp = x.shape
        y = torch.bmm(x.reshape(shp[0], -1, shp[-1]), w.transpose(1, 2)) + b.unsqueeze(1)
        return y.reshape(*shp[:-1], w.shape[1])

    def _x_logits(self, obs, units, mask):
        k, b = obs.shape[:2]
        h = torch.relu(self._l("trunk.2", torch.relu(self._l("trunk.0", obs))))
        x = torch.cat([h.unsqueeze(2).expand(k, b, 5, h.shape[-1]), units, self.slots.expand(k, b, 5, 5)], dim=-1)
        return x, self._l("head.2", torch.relu(self._l("head.0", x))).masked_fill(~mask, -1e9)

    def _stance(self, x, a):
        e = self.emb[torch.arange(a.shape[0], device=a.device).view(-1, 1, 1), a]
        return self._l("stance.2", torch.relu(self._l("stance.0", torch.cat([x, e], dim=-1))))

    @torch.no_grad()
    def logits(self, obs, units, mask, actions):
        """Command logits and stance logits given `actions` [K, B, 5] (for tests)."""
        x, lg = self._x_logits(obs, units, mask)
        return lg, self._stance(x, actions)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, units: torch.Tensor, mask: torch.Tensor):
        """obs [K, B, D], units [K, B, 5, U], mask [K, B, 5, A] -> actions, stances [K, B, 5] (sampled)."""
        x, lg = self._x_logits(obs, units, mask)
        a = torch.distributions.Categorical(logits=lg).sample()
        return a, torch.distributions.Categorical(logits=self._stance(x, a)).sample()


# ------------------------------------------------------------------ architecture dispatch
def make_policy(arch: str = "mlp"):
    """Fresh net: "mlp" = TeamPolicy, "entity" = transformer EntityPolicy, "entity_ar" = EntityPolicy encoder +
    autoregressive team decoder with per-unit credit, "entity_cr" = factored EntityPolicy + the same prefix
    critic for per-unit credit (solvers/entity.py)."""
    if arch == "mlp":
        return TeamPolicy()
    if arch == "entity":
        from .entity import EntityPolicy
        return EntityPolicy()
    if arch == "entity_ar":
        from .entity import ARPolicy
        return ARPolicy()
    if arch == "entity_cr":
        from .entity import CreditPolicy
        return CreditPolicy()
    raise ValueError(f"unknown arch {arch!r}")


def checkpoint_arch(path) -> str:
    sd = torch.load(path, map_location="cpu")
    if any(k.startswith("dec_blocks.") for k in sd):
        return "entity_ar" if float(sd["ar_mode"]) > 0.5 else "entity_cr"
    return "entity" if any(k.startswith("blocks.") for k in sd) else "mlp"


def load_policy(path, map_location=None):
    """Net of the checkpoint's architecture with its weights."""
    net = make_policy(checkpoint_arch(path))
    net.load_checkpoint(path, map_location=map_location)
    return net.to(map_location) if map_location is not None else net


class MixedStack:
    """Frozen nets of possibly different architectures in batched passes: one stack per architecture. Inputs
    [K, B, ...] in the order of `nets`; same act/logits interface as StackedPolicy."""

    def __init__(self, nets: list):
        from .entity import StackedAR, StackedEntity
        self.k = len(nets)
        self.parts = []
        for archs, stack_cls in ((("mlp",), StackedPolicy), (("entity", "entity_cr"), StackedEntity),
                                 (("entity_ar",), StackedAR)):
            ii = [i for i, n in enumerate(nets) if n.arch in archs]
            if ii:
                self.parts.append((ii, stack_cls([nets[i] for i in ii])))
        assert sum(len(ii) for ii, _ in self.parts) == self.k, "unknown net type in pool"

    def _run(self, fn, *xs):
        if len(self.parts) == 1:
            return fn(self.parts[0][1], *xs)
        outs = None
        for ii, st in self.parts:
            idx = torch.tensor(ii, device=xs[0].device)
            res = fn(st, *(x[idx] for x in xs))
            if outs is None:
                outs = [r.new_zeros((self.k,) + r.shape[1:]) for r in res]
            for o, r in zip(outs, res):
                o[idx] = r
        return tuple(outs)

    @torch.no_grad()
    def act(self, obs, units, mask):
        return self._run(lambda st, o, u, m: st.act(o, u, m), obs, units, mask)

    @torch.no_grad()
    def logits(self, obs, units, mask, actions):
        return self._run(lambda st, o, u, m, a: st.logits(o, u, m, a), obs, units, mask, actions)

    @torch.no_grad()
    def logits_with_stances(self, obs, units, mask, actions, stances):
        """Like logits, but autoregressive nets condition later units on these stances (tests)."""
        def fn(st, o, u, m, a, s_):
            return st.logits(o, u, m, a, s_) if isinstance(st, _stacked_ar()) else st.logits(o, u, m, a)
        return self._run(fn, obs, units, mask, actions, stances)


def _stacked_ar():
    from .entity import StackedAR
    return StackedAR
