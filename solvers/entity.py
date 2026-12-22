"""Entity policy: a transformer over unit, field and global tokens instead of an MLP over the flat observation.

It reads the same observation vector as TeamPolicy (solvers/env.py `encode`) and splits it into tokens:
10 units (own first; enemy units carry the team's memory of them), 39 fields (with field memory and a learned
position embedding) and 1 global token. Move commands are pointers: logit(unit i -> field f, modifier m) =
q_m(unit i) . k(field f), so a command is scored by the target field's own representation. The stance head sees
the drawn command through the target field's token. Same interface as TeamPolicy (heads / forward / act /
load_checkpoint), so ppo, imitate and NetAgent work unchanged.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .env import (COMP2_DIM, COMP3_DIM, COMP_DIM, FIELD_FEATS, GLOBAL_FEATS, MEM_ENEMY_FEATS, MEM_FIELD_FEATS, N_ACTIONS, N_FIELDS, N_STANCES,
                  UNIT_FEATS)

N_MOVE = 4 * N_FIELDS                 # VOCAB starts with (move, +ward, +sweep, +tp) per field: index f*4+m
N_OTHER = N_ACTIONS - N_MOVE          # hover + farm commands


class Block(nn.Module):
    """Pre-LN transformer block written with einsum (vmap-friendly for batched league snapshots)."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(b, t, 3, self.h, d // self.h).unbind(2)
        att = torch.einsum("bthe,bshe->bhts", q, k) * (1.0 / math.sqrt(d // self.h))
        y = torch.einsum("bhts,bshe->bthe", att.softmax(-1), v).reshape(b, t, d)
        x = x + self.o(y)
        return x + self.ff(self.ln2(x))


def split_obs(obs: torch.Tensor):
    """obs [B, OBS_DIM] -> fields [B, F, FF], units [B, 10, UF], glob [B, G], mem_enemy [B, 5, ME], mem_field
    [B, F, MF] (layout of env.encode)."""
    b = obs.shape[0]
    o = 0
    fields = obs[:, o:o + N_FIELDS * FIELD_FEATS].reshape(b, N_FIELDS, FIELD_FEATS)
    o += N_FIELDS * FIELD_FEATS
    units = obs[:, o:o + 10 * UNIT_FEATS].reshape(b, 10, UNIT_FEATS)
    o += 10 * UNIT_FEATS
    glob = obs[:, o:o + GLOBAL_FEATS]
    o += GLOBAL_FEATS
    mem_e = obs[:, o:o + 5 * MEM_ENEMY_FEATS].reshape(b, 5, MEM_ENEMY_FEATS)
    o += 5 * MEM_ENEMY_FEATS
    mem_f = obs[:, o:o + N_FIELDS * MEM_FIELD_FEATS].reshape(b, N_FIELDS, MEM_FIELD_FEATS)
    assert o + N_FIELDS * MEM_FIELD_FEATS + COMP_DIM + COMP2_DIM + COMP3_DIM == obs.shape[1], "observation layout changed"
    # the comp block (ap/cc/ccv, 2026-12-21) is not read by the shelved entity nets
    return fields, units, glob, mem_e, mem_f


class EntityPolicy(nn.Module):
    arch = "entity"

    def __init__(self, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 256, head: int = 256):
        super().__init__()
        self.d = d
        self.unit_in = nn.Linear(UNIT_FEATS + MEM_ENEMY_FEATS + 1, d)
        self.field_in = nn.Linear(FIELD_FEATS + MEM_FIELD_FEATS, d)
        self.field_pos = nn.Parameter(torch.randn(N_FIELDS, d) * 0.02)
        self.glob_in = nn.Linear(GLOBAL_FEATS, d)
        self.tok_ln = nn.LayerNorm(d)       # input tokens normalised: small token norms made the net ~10x more
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))   # update-sensitive than the MLP
        self.ln = nn.LayerNorm(d)
        self.ptr_scale = nn.Parameter(torch.tensor(10.0))   # pointer logits = scale * cos(q, k)
        self.move_q = nn.Linear(d, 4 * d)
        self.move_k = nn.Linear(d, d)
        self.other = nn.Sequential(nn.Linear(d, head), nn.ReLU(), nn.Linear(head, N_OTHER))
        self.act_field = nn.Linear(d, d)
        self.act_mod = nn.Embedding(4, d)
        self.act_other = nn.Embedding(N_OTHER, d)
        self.stance = nn.Sequential(nn.Linear(2 * d, head), nn.ReLU(), nn.Linear(head, N_STANCES))
        self.value = nn.Sequential(nn.Linear(3 * d, head), nn.ReLU(), nn.Linear(head, 1))
        self.register_buffer("own_flag", torch.cat([torch.ones(5), torch.zeros(5)]).view(10, 1))

    def load_checkpoint(self, path, map_location=None) -> None:
        self.load_state_dict(torch.load(path, map_location=map_location))

    ENCODER = ("unit_in", "field_in", "field_pos", "glob_in", "tok_ln", "blocks", "ln")

    def param_groups(self, lr: float, enc_mult: float) -> list[dict]:
        """Adam groups: the shared encoder gets lr * enc_mult (it moves the whole policy, see ppo --enc-lr-mult)."""
        enc, rest = [], []
        for name, prm in self.named_parameters():
            (enc if name.split(".")[0] in self.ENCODER else rest).append(prm)
        return [{"params": enc, "lr": lr * enc_mult, "base_lr": lr * enc_mult},
                {"params": rest, "lr": lr, "base_lr": lr}]

    # ------------------------------------------------------------------ encoder
    def encode(self, obs: torch.Tensor):
        """-> own unit tokens [B, 5, d], field tokens [B, F, d], value [B]."""
        fields, units, glob, mem_e, mem_f = split_obs(obs)
        b = obs.shape[0]
        mem = torch.cat([mem_e.new_zeros(b, 5, MEM_ENEMY_FEATS), mem_e], dim=1)
        u = self.unit_in(torch.cat([units, mem, self.own_flag.expand(b, 10, 1)], dim=-1))
        f = self.field_in(torch.cat([fields, mem_f], dim=-1)) + self.field_pos
        g = self.glob_in(glob).unsqueeze(1)
        x = self.tok_ln(torch.cat([u, f, g], dim=1))
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        u, f, g = x[:, :10], x[:, 10:10 + N_FIELDS], x[:, -1]
        v = self.value(torch.cat([g, u.mean(1), f.mean(1)], dim=-1)).squeeze(-1)
        return u[:, :5], f, v

    def command_logits(self, own: torch.Tensor, f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b = own.shape[0]
        q = nn.functional.normalize(self.move_q(own).reshape(b, 5, 4, self.d), dim=-1)
        k = nn.functional.normalize(self.move_k(f), dim=-1)
        move = torch.einsum("bume,bfe->bufm", q, k) * self.ptr_scale
        logits = torch.cat([move.reshape(b, 5, N_MOVE), self.other(own)], dim=-1)
        return logits.masked_fill(~mask, -1e9)

    def stance_logits(self, ctx, actions: torch.Tensor) -> torch.Tensor:
        own, f = ctx
        is_move = (actions < N_MOVE).unsqueeze(-1)
        fi = (actions.clamp(max=N_MOVE - 1) // 4)
        fsel = torch.gather(f, 1, fi.unsqueeze(-1).expand(-1, -1, self.d))         # target field token [B, 5, d]
        emb = torch.where(is_move, self.act_field(fsel) + self.act_mod(actions.clamp(max=N_MOVE - 1) % 4),
                          self.act_other((actions - N_MOVE).clamp(min=0)))
        return self.stance(torch.cat([own, emb], dim=-1))

    # ------------------------------------------------------------------ TeamPolicy interface
    def heads(self, obs: torch.Tensor, units: torch.Tensor | None, mask: torch.Tensor):
        """-> context for the stance head, masked command logits [B, 5, A], value [B]. `units` is unused (the
        own unit rows are part of obs)."""
        own, f, v = self.encode(obs)
        return (own, f), self.command_logits(own, f, mask), v

    def forward(self, obs, units, mask, actions, stances=None):
        ctx, logits, v = self.heads(obs, units, mask)
        return logits, self.stance_logits(ctx, actions), v

    def act(self, obs, units, mask, greedy: bool = False):
        ctx, logits, v = self.heads(obs, units, mask)
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        sl = self.stance_logits(ctx, a)
        st = sl.argmax(-1) if greedy else torch.distributions.Categorical(logits=sl).sample()
        return a, st, logits, sl, v


class _Call(nn.Module):
    """Wrapper so torch.func.functional_call can reach a method other than forward."""

    def __init__(self, net: EntityPolicy, method: str):
        super().__init__()
        self.net, self.method = net, method

    def forward(self, *args):
        if self.method == "heads":
            own, f, _ = self.net.encode(args[0])
            return own, f, self.net.command_logits(own, f, args[1])
        return self.net.stance_logits((args[0], args[1]), args[2])


class StackedEntity:
    """K frozen EntityPolicy nets in one vmapped pass (league snapshots), inputs [K, B, ...]."""

    def __init__(self, nets: list[EntityPolicy]):
        from torch.func import functional_call, stack_module_state, vmap
        self.k = len(nets)
        params, bufs = stack_module_state([_Call(n, "heads") for n in nets])
        self.params = {k: v.detach() for k, v in params.items()}
        self.bufs = bufs
        heads, stance = _Call(nets[0], "heads"), _Call(nets[0], "stance")
        self._heads = vmap(lambda p, b, o, m: functional_call(heads, (p, b), (o, m)))
        self._stance = vmap(lambda p, b, own, f, a: functional_call(stance, (p, b), (own, f, a)))

    @torch.no_grad()
    def logits(self, obs, units, mask, actions):
        own, f, lg = self._heads(self.params, self.bufs, obs, mask)
        return lg, self._stance(self.params, self.bufs, own, f, actions)

    @torch.no_grad()
    def act(self, obs, units, mask):
        own, f, lg = self._heads(self.params, self.bufs, obs, mask)
        a = torch.distributions.Categorical(logits=lg).sample()
        return a, torch.distributions.Categorical(logits=self._stance(self.params, self.bufs, own, f, a)).sample()


# ------------------------------------------------------------------ autoregressive team output + per-unit credit
class CausalBlock(Block):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(b, t, 3, self.h, d // self.h).unbind(2)
        att = torch.einsum("bthe,bshe->bhts", q, k) * (1.0 / math.sqrt(d // self.h))
        att = att.masked_fill(torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        y = torch.einsum("bhts,bshe->bthe", att.softmax(-1), v).reshape(b, t, d)
        x = x + self.o(y)
        return x + self.ff(self.ln2(x))


class ARPolicy(EntityPolicy):
    """EntityPolicy encoder + a causal decoder over the 5 own units (uid order): unit i's command and stance are
    drawn given the commands and stances of units 0..i-1 (coordinated team action).

    Critic per prefix: q_0 = V(s) (encoder value head), q_i = Q(s, a_0..a_{i-1}) for i = 1..5 from decoder
    position i, all regressed on the same return. Credit of unit i = (q_{i+1} - q_i) + beta * (R - q_5): its own
    critic increment plus the shared rest, so teammates' sampling noise drops out of its advantage. `v` in the
    TeamPolicy interface is [B, 6] here (the q's); `credit = True` tells ppo to use them.
    """

    arch = "entity_ar"
    credit = True

    def __init__(self, d: int = 128, heads: int = 4, layers: int = 3, dec_layers: int = 2, ff: int = 256,
                 head: int = 256):
        super().__init__(d, heads, layers, ff, head)
        self.dec_blocks = nn.ModuleList(CausalBlock(d, heads, ff) for _ in range(dec_layers))
        self.dec_ln = nn.LayerNorm(d)
        self.slot = nn.Parameter(torch.randn(6, d) * 0.02)
        self.start = nn.Parameter(torch.zeros(d))
        self.end = nn.Parameter(torch.zeros(d))
        self.none_emb = nn.Parameter(torch.zeros(d))
        self.stance_emb = nn.Embedding(N_STANCES, d)
        self.q = nn.Sequential(nn.Linear(d, head), nn.ReLU(), nn.Linear(head, 1))
        self.register_buffer("ar_mode", torch.tensor(1.0 if self.arch == "entity_ar" else 0.0))   # in checkpoints

    def cmd_emb(self, f: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        is_move = (actions < N_MOVE).unsqueeze(-1)
        fi = actions.clamp(max=N_MOVE - 1) // 4
        fsel = torch.gather(f, 1, fi.unsqueeze(-1).expand(-1, -1, self.d))
        return torch.where(is_move, self.act_field(fsel) + self.act_mod(actions.clamp(max=N_MOVE - 1) % 4),
                           self.act_other((actions - N_MOVE).clamp(min=0)))

    def full_emb(self, f, actions, stances, mask) -> torch.Tensor:
        """Embedding of a unit's whole decision: command + stance (moves and hover only); units that do not decide
        this tick (mask row with only the dummy entry) get a 'none' embedding."""
        e = self.cmd_emb(f, actions)
        with_stance = (actions <= N_MOVE).unsqueeze(-1)            # moves and hover carry a stance
        e = e + torch.where(with_stance, self.stance_emb(stances.clamp(max=N_STANCES - 1)), torch.zeros_like(e))
        nodec = (mask.sum(-1) <= 1).unsqueeze(-1)
        return torch.where(nodec, self.none_emb.expand_as(e), e)

    def decode(self, own, f, prev_emb):
        """own [B, 5, d], prev_emb [B, P, d] = full_emb of units 0..P-1 (P <= 5) -> decoder outputs [B, P+1, d]
        for positions 0..P (position i sees units < i)."""
        b, p = own.shape[0], prev_emb.shape[1]
        base = torch.cat([own, self.end.expand(b, 1, self.d)], dim=1)[:, :p + 1]
        prev = torch.cat([self.start.expand(b, 1, self.d), prev_emb], dim=1)
        x = base + prev + self.slot[:p + 1]
        for blk in self.dec_blocks:
            x = blk(x)
        return self.dec_ln(x)

    def _logits_i(self, h_i, f, mask_i):
        """command logits of one position: h_i [B, d] -> [B, A]."""
        return self.command_logits(h_i.unsqueeze(1).expand(-1, 5, -1), f, mask_i.unsqueeze(1).expand(-1, 5, -1))[:, 0]

    def heads(self, obs, units, mask):
        own, f, v = self.encode(obs)
        return (own, f), None, v                                     # ppo only uses the value (q_0) from here

    def forward(self, obs, units, mask, actions, stances=None):
        """Teacher-forced: -> command logits [B, 5, A], stance logits [B, 5, S], q [B, 6]."""
        own, f, v = self.encode(obs)
        if stances is None:
            stances = torch.zeros_like(actions)
        h = self.decode(own, f, self.full_emb(f, actions, stances, mask))       # [B, 6, d]
        logits = self.command_logits(h[:, :5], f, mask)
        slog = self.stance(torch.cat([h[:, :5], self.cmd_emb(f, actions)], dim=-1))
        q = torch.cat([v.unsqueeze(-1), self.q(h[:, 1:]).squeeze(-1)], dim=-1)
        return logits, slog, q

    def act(self, obs, units, mask, greedy: bool = False):
        own, f, v = self.encode(obs)
        b = obs.shape[0]
        acts, sts, lgs, sls, embs = [], [], [], [], []
        for i in range(5):
            h = self.decode(own, f, torch.stack(embs, 1) if embs else own.new_zeros(b, 0, self.d))[:, i]
            lg = self._logits_i(h, f, mask[:, i])
            a = lg.argmax(-1) if greedy else torch.distributions.Categorical(logits=lg).sample()
            sl = self.stance(torch.cat([h, self.cmd_emb(f, a.unsqueeze(1))[:, 0]], dim=-1))
            st = sl.argmax(-1) if greedy else torch.distributions.Categorical(logits=sl).sample()
            embs.append(self.full_emb(f, a.unsqueeze(1), st.unsqueeze(1), mask[:, i:i + 1])[:, 0])
            acts.append(a), sts.append(st), lgs.append(lg), sls.append(sl)
        h = self.decode(own, f, torch.stack(embs, 1))
        q = torch.cat([v.unsqueeze(-1), self.q(h[:, 1:]).squeeze(-1)], dim=-1)
        return torch.stack(acts, 1), torch.stack(sts, 1), torch.stack(lgs, 1), torch.stack(sls, 1), q


class _ARCall(nn.Module):
    def __init__(self, net: ARPolicy):
        super().__init__()
        self.net = net

    def forward(self, method: str, *args):
        n = self.net
        if method == "enc":
            own, f, _ = n.encode(args[0])
            return own, f
        if method == "step":                     # (own, f, prev_emb, mask_i) -> logits_i, h_i
            own, f, prev, mask_i = args
            h = n.decode(own, f, prev)[:, prev.shape[1]]
            return n._logits_i(h, f, mask_i), h
        if method == "stance":                   # (h_i, f, a_i) -> stance logits
            h, f, a = args
            return n.stance(torch.cat([h, n.cmd_emb(f, a.unsqueeze(1))[:, 0]], dim=-1))
        if method == "emb":                      # (f, a_i, st_i, mask_i) -> full embedding
            f, a, st, mask_i = args
            return n.full_emb(f, a.unsqueeze(1), st.unsqueeze(1), mask_i.unsqueeze(1))[:, 0]
        logits, slog, _ = n(*args)               # "forward": (obs, units, mask, actions, stances)
        return logits, slog


class StackedAR:
    """K frozen ARPolicy nets, vmapped per decoding step (sampling happens between the steps)."""

    def __init__(self, nets: list[ARPolicy]):
        from torch.func import functional_call, stack_module_state, vmap
        self.k, self.d = len(nets), nets[0].d
        params, self.bufs = stack_module_state([_ARCall(n) for n in nets])
        self.params = {k: v.detach() for k, v in params.items()}
        base = _ARCall(nets[0])
        self.v = {m: vmap(lambda p, b, *xs, m=m: functional_call(base, (p, b), (m,) + xs))
                  for m in ("enc", "step", "stance", "emb", "forward")}

    def _c(self, m, *xs):
        return self.v[m](self.params, self.bufs, *xs)

    @torch.no_grad()
    def logits(self, obs, units, mask, actions, stances=None):
        if stances is None:
            stances = torch.zeros_like(actions)
        return self._c("forward", obs, units, mask, actions, stances)

    @torch.no_grad()
    def act(self, obs, units, mask):
        own, f = self._c("enc", obs)
        k, b = obs.shape[:2]
        acts, sts, embs = [], [], []
        for i in range(5):
            prev = torch.stack(embs, 2) if embs else own.new_zeros(k, b, 0, self.d)
            lg, h = self._c("step", own, f, prev, mask[:, :, i])
            a = torch.distributions.Categorical(logits=lg).sample()
            st = torch.distributions.Categorical(logits=self._c("stance", h, f, a)).sample()
            embs.append(self._c("emb", f, a, st, mask[:, :, i]))
            acts.append(a), sts.append(st)
        return torch.stack(acts, 2), torch.stack(sts, 2)


class CreditPolicy(ARPolicy):
    """Factored policy (EntityPolicy heads: all units drawn independently given the state, cheap to act) with the
    decoder used only as the prefix critic q_0..q_5 for per-unit credit. Valid baseline: with a factored policy
    a_i is independent of a_<i given s, so q_i(s, a_<i) does not depend on a_i. Snapshots of it run through
    StackedEntity (the decoder is not needed to act)."""

    arch = "entity_cr"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # the critic has its own action embeddings and reads detached encoder tokens: fitting q_1..q_5 must not
        # rewrite the policy's features (it did: value-only steps moved the policy ~10x more than in the MLP)
        self.q_act_field = nn.Linear(self.d, self.d)
        self.q_act_mod = nn.Embedding(4, self.d)
        self.q_act_other = nn.Embedding(N_OTHER, self.d)

    def _q(self, own, f, v, actions, stances, mask):
        own, f = own.detach(), f.detach()
        is_move = (actions < N_MOVE).unsqueeze(-1)
        fi = actions.clamp(max=N_MOVE - 1) // 4
        fsel = torch.gather(f, 1, fi.unsqueeze(-1).expand(-1, -1, self.d))
        e = torch.where(is_move, self.q_act_field(fsel) + self.q_act_mod(actions.clamp(max=N_MOVE - 1) % 4),
                        self.q_act_other((actions - N_MOVE).clamp(min=0)))
        with_stance = (actions <= N_MOVE).unsqueeze(-1)
        e = e + torch.where(with_stance, self.stance_emb(stances.clamp(max=N_STANCES - 1)), torch.zeros_like(e))
        e = torch.where((mask.sum(-1) <= 1).unsqueeze(-1), self.none_emb.expand_as(e), e)
        h = self.decode(own, f, e)
        return torch.cat([v.unsqueeze(-1), self.q(h[:, 1:]).squeeze(-1)], dim=-1)

    def heads(self, obs, units, mask):
        return EntityPolicy.heads(self, obs, units, mask)

    def forward(self, obs, units, mask, actions, stances=None):
        own, f, v = self.encode(obs)
        if stances is None:
            stances = torch.zeros_like(actions)
        logits = self.command_logits(own, f, mask)
        slog = self.stance_logits((own, f), actions)
        return logits, slog, self._q(own, f, v, actions, stances, mask)

    def act(self, obs, units, mask, greedy: bool = False, with_q: bool = True):
        """with_q=False skips the critic decoder (opponents only need actions); v is then q_0 only, [B]."""
        own, f, v = self.encode(obs)
        logits = self.command_logits(own, f, mask)
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        sl = self.stance_logits((own, f), a)
        st = sl.argmax(-1) if greedy else torch.distributions.Categorical(logits=sl).sample()
        return a, st, logits, sl, (self._q(own, f, v, a, st, mask) if with_q else v)
