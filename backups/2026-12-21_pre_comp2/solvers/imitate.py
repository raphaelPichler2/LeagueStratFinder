"""Imitation warm start (behaviour cloning): the net learns to copy a scripted teacher before league training.

Why (2026-12-18): league self-play settled in an equilibrium where all five units stack mid from minute 0 and
never learned to occupy the side lanes and the jungle. The teacher (heuristic v1 + base defence) plays both sides
with random drafts; every decision of both teams is a training sample (own observation with memory, legal mask,
teacher command + stance). The value head learns the shaped discounted return of the teacher games, so PPO starts
with a sensible critic.

    uv run --group train python -m solvers.imitate --games 600 --epochs 6 --name v7_bc
"""

from __future__ import annotations

import argparse
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from lolgame import Game, load_config
from lolgame.agents import GroupHeuristicAgent
from lolgame.mapgraph import Team
from lolgame.state import Phase

from .env import Memory, cmd_index, encode, masks, potential
from .model import load_policy, make_policy


def teacher():
    """Heuristic v1 behaviour (lanes, jungle farm, no early grouping) + base defence + no walking into groups."""
    return GroupHeuristicAgent(group_minute=99.0)


class Hybrid:
    """Lane like the teacher until tick `switch`, then play like a trained net (2026-12-19: heuristic laning for
    15 min + league5 afterwards beat league5 by +0.58). The net sees every tick, so its memory stays complete."""

    def __init__(self, late_path: str, switch: int, roles: frozenset[str] | None = None):
        from .agent import NetAgent
        self.early, self.late, self.switch, self.roles = teacher(), NetAgent(late_path), switch, roles

    def act(self, game, s, uids, rng):
        out = self.late.act(game, s, uids, rng)
        if s.tick < self.switch:
            early = self.early.act(game, s, uids, rng)
            for u, c in early.items():
                if self.roles is None or s.units[u].champ.role in self.roles:   # only these roles lane early
                    out[u] = c
        return out


def _play(job: tuple) -> dict[str, np.ndarray]:
    seed, gamma, late_path, switch, roles = job
    torch.set_num_threads(1)
    game = Game(load_config())
    rng = random.Random(seed)
    s = game.initial_state(game.draft_random(rng))
    agents = {t: (Hybrid(late_path, switch, roles) if late_path else teacher()) for t in Team}
    mems = {t: Memory() for t in Team}
    rec: dict[Team, list] = {t: [] for t in Team}
    phis: dict[Team, list[float]] = {t: [] for t in Team}
    while not s.terminal:
        uids = game.deciding_units(s)
        cmds = {}
        for t in Team:
            mine = [u for u in uids if s.units[u].team == t]
            if mine:
                cmds.update(agents[t].act(game, s, mine, rng))
        for t in Team:
            if not any(s.units[u].team == t for u in uids):
                continue
            obs, units = encode(game, s, t, mems[t])
            mask, dec, sdec = masks(game, s, t)
            act = np.zeros(5, np.int64)
            st = np.zeros(5, np.int64)
            for i, u in enumerate(x for x in s.units if x.team == t):
                if u.uid in cmds:
                    c = cmds[u.uid]
                    act[i] = cmd_index(c)
                    st[i] = getattr(c, "stance", 1) if s.phase == Phase.MOVE else 1
                    if not mask[i, act[i]]:
                        dec[i] = False          # teacher command outside the vocabulary/mask: skip that unit
            rec[t].append((obs.astype(np.float16), units.astype(np.float16), mask, dec, sdec, act, st))
            phis[t].append(potential(game, s, t))
        game.apply(s, cmds, rng)
    out: dict[str, list] = {k: [] for k in ("obs", "units", "mask", "dec", "sdec", "act", "st", "ret")}
    for t in Team:
        # shaped return as the env pays it: r_k = gamma * phi_{k+1} - phi_k, last step: payoff - phi_k
        n = len(rec[t])
        g = 0.0
        rets = np.zeros(n, np.float32)
        for k in range(n - 1, -1, -1):
            r = (s.returns[t] - phis[t][k]) if k == n - 1 else (gamma * phis[t][k + 1] - phis[t][k])
            g = r + gamma * g
            rets[k] = g
        for k, row in enumerate(rec[t]):
            for key, v in zip(("obs", "units", "mask", "dec", "sdec", "act", "st"), row):
                out[key].append(v)
            out["ret"].append(rets[k])
    return {k: np.stack(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.9975)
    ap.add_argument("--ent", type=float, default=0.005, help="entropy bonus: keeps the copy from being fully greedy")
    ap.add_argument("--name", default="v7_bc")
    ap.add_argument("--late", default=None, help="hybrid teacher: net checkpoint that plays from --switch on")
    ap.add_argument("--switch", type=int, default=60, help="hybrid teacher: tick at which --late takes over")
    ap.add_argument("--lane-roles", default=None, help="hybrid teacher: comma list of roles that follow the lane "
                    "teacher early (default: all)")
    ap.add_argument("--init", default=None, help="checkpoint the student starts from (default: fresh net)")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "entity", "entity_ar", "entity_cr"], help="fresh student net (ignored with --init)")
    args = ap.parse_args()
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    roles = frozenset(args.lane_roles.split(",")) if args.lane_roles else None
    t0 = time.time()
    with Pool(args.workers) as p:
        parts = p.map(_play, [(90_000 + i, args.gamma, args.late, args.switch, roles) for i in range(args.games)],
                      chunksize=4)
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    n = len(data["act"])
    print(f"data: {args.games} games, {n} samples, {time.time() - t0:.0f} s", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = (load_policy(args.init, map_location=dev) if args.init else make_policy(args.arch)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    idx = np.arange(n)
    rng = np.random.default_rng(0)
    hold = idx[: n // 20]                               # 5 % held out (whole first games) for accuracy
    train = idx[n // 20:]
    T = lambda a, dt=None: torch.as_tensor(a, device=dev, dtype=dt)  # noqa: E731

    def batch(ix):
        return (T(data["obs"][ix], torch.float32), T(data["units"][ix], torch.float32), T(data["mask"][ix]),
                T(data["dec"][ix]), T(data["sdec"][ix]), T(data["act"][ix]), T(data["st"][ix]), T(data["ret"][ix]))

    def losses(b):
        obs, units, mask, dec, sdec, act, st, ret = b
        logits, slog, v = net(obs, units, mask, act, st)
        lp = torch.log_softmax(logits, -1)
        ce = -(lp.gather(-1, act.unsqueeze(-1)).squeeze(-1) * dec).sum() / dec.sum().clamp(min=1)
        slp = torch.log_softmax(slog, -1)
        sce = -(slp.gather(-1, st.unsqueeze(-1)).squeeze(-1) * sdec).sum() / sdec.sum().clamp(min=1)
        p = lp.exp()
        ent = -((p * lp.clamp(min=-30)).sum(-1) * dec).sum() / dec.sum().clamp(min=1)
        vl = ((v - (ret.unsqueeze(-1) if v.dim() == 2 else ret)) ** 2).mean()   # [B, 6] q's for entity_ar
        acc = ((logits.argmax(-1) == act) & dec).sum() / dec.sum().clamp(min=1)
        sacc = ((slog.argmax(-1) == st) & sdec).sum() / sdec.sum().clamp(min=1)
        return ce, sce, ent, vl, acc, sacc

    for ep in range(args.epochs):
        rng.shuffle(train)
        net.train()
        for i in range(0, len(train), args.batch):
            ce, sce, ent, vl, _, _ = losses(batch(np.sort(train[i:i + args.batch])))
            loss = ce + sce + 0.5 * vl - args.ent * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            m = np.array([[x.item() for x in losses(batch(hold[i:i + 4096]))] for i in range(0, len(hold), 4096)])
        ce, sce, ent, vl, acc, sacc = m.mean(0)
        print(f"epoch {ep + 1}: held-out command acc {acc:.3f} (ce {ce:.3f}, entropy {ent:.2f}), "
              f"stance acc {sacc:.3f}, value mse {vl:.3f}, {time.time() - t0:.0f} s", flush=True)
        torch.save(net.state_dict(), out_dir / "model.pt")
    print(f"saved {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
