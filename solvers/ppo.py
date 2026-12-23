"""PPO against a scripted opponent or in a league (self-play + snapshots + heuristic).

    uv run --group train python -m solvers.ppo --minutes 20 --opponent heuristic --name ppo_vs_heur
    uv run --group train python -m solvers.ppo --minutes 120 --opponent league --name v7_league

League: every game draws its opponent (--mix: current net / a past snapshot / heuristic). Net opponents are
run here, batched per opponent on the GPU, and sample their actions. A snapshot of the learner joins the pool
every --snap-every minutes (runs/<name>/snap_<k>.pt); with more than --pool-max, the oldest leaves.

Writes runs/<name>/metrics.csv (win rates per opponent kind, return, steps/s) and runs/<name>/model.pt.
"""

from __future__ import annotations

import argparse
import math
import copy
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .env import VecEnv
from .model import MixedStack, load_policy, make_policy



def _fit_adam_state(opt) -> None:
    """Observation blocks appended since the checkpoint grew some input layers: pad the saved Adam moments
    (new slots: first moment 0, second moment = mean of the old slots in that row, so steps stay normal-sized)."""
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state.get(p)
            if not st:
                continue
            for k in ("exp_avg", "exp_avg_sq"):
                old = st.get(k)
                if old is None or old.shape == p.shape:
                    continue
                if old.dim() != p.dim() or any(o > n for o, n in zip(old.shape, p.shape)):
                    raise ValueError(f"optimizer state {tuple(old.shape)} does not fit parameter {tuple(p.shape)}")
                fill = old.mean(dim=-1, keepdim=True).expand(*p.shape[:-1], 1) if (k == "exp_avg_sq" and old.dim() > 1
                                                                                   and old.shape[:-1] == p.shape[:-1]) else None
                new = torch.zeros_like(p) if fill is None else fill.expand_as(p).clone()
                new[tuple(slice(0, o) for o in old.shape)] = old
                st[k] = new

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--opponent", default="heuristic", choices=["heuristic", "random", "league"])
    ap.add_argument("--mix", default="0.5,0.35,0.15", help="league: P(self-play), P(snapshot), P(heuristic)[, P(heuristic v2)]")
    ap.add_argument("--snap-every", type=float, default=8.0, help="league: minutes between snapshots")
    ap.add_argument("--pool-max", type=int, default=20, help="league: snapshots kept")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--envs", type=int, default=8, help="envs per worker")
    ap.add_argument("--steps", type=int, default=64, help="rollout length per env")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.9975)   # per 15 s tick (0.995 per 30 s)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--shaping", type=float, default=1.0)
    ap.add_argument("--vf-coef", type=float, default=0.5, help="weight of the value loss")
    ap.add_argument("--enc-lr-mult", type=float, default=1.0, help="entity nets: encoder lr = lr * this")
    ap.add_argument("--target-kl", type=float, default=0.0, help="stop an update's epochs once a minibatch's "
                                                                    "approx KL exceeds this (0 = off)")
    ap.add_argument("--lr-end", type=float, default=None, help="cosine-anneal lr to this by the end of the run")
    ap.add_argument("--ent-end", type=float, default=None, help="anneal the entropy coefficient linearly to this")
    ap.add_argument("--warmup", type=int, default=0, help="updates of linear lr warmup")
    ap.add_argument("--credit-beta", type=float, default=1.0,
                    help="credit mode inc: unit advantage = (q_i+1 - q_i) + beta * (R - q_5)")
    ap.add_argument("--anchor-coef", type=float, default=0.0,
                    help="DAgger anchor: weight of the cross-entropy toward the lane teacher's labels on the "
                         "learner's own states (0 = off)")
    ap.add_argument("--anchor-ticks", type=int, default=60, help="anchor: labels only before this tick")
    ap.add_argument("--anchor-roles", default="top", help="anchor: comma list of roles that get labels")
    ap.add_argument("--pfsp", action="store_true",
                    help="league: draw snapshots with weight (1 - x)^2, x = learner win rate vs that snapshot")
    ap.add_argument("--credit-mode", default="base", choices=["inc", "base", "team", "joint"],
                    help="credit nets: inc = critic increment (biased, collapsed in v8_cr_league1), base = R - q_i "
                         "(unbiased prefix baseline), team = same GAE advantage for every unit")
    ap.add_argument("--spirit", default=None,
                    help="team spirit 'tau0,tau1' (research rec. 3, mlp only): unit advantage = team advantage + "
                         "(1 - tau) * scale * solo advantage, tau linear tau0 -> tau1 over the run (off by default)")
    ap.add_argument("--spirit-scale", type=float, default=0.75,
                    help="weight of the solo shaping (gold/20k units) at tau = 0")
    ap.add_argument("--name", default="ppo")
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "entity", "entity_ar", "entity_cr"], help="fresh net (ignored with --init)")
    ap.add_argument("--init-pool", default=None, help="league: run dir whose snap_*.pt start the pool (continue a run)")
    ap.add_argument("--champ-rand", type=float, default=0.0,
                    help="chance per pick of fully random champion stats 1-5 (generalize to unseen champions)")
    ap.add_argument("--fixed-teams", action="store_true", help="always the config teams (default: random draft)")
    ap.add_argument("--opp-eps", type=float, default=0.0,
                    help="curriculum: start share of random heuristic commands, lowered as the learner wins")
    ap.add_argument("--eps-step", type=float, default=0.05)
    ap.add_argument("--eps-win", type=float, default=0.5, help="win rate (last 200) that lowers eps by one step")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    net = (load_policy(args.init, map_location=dev) if args.init else make_policy(args.arch)).to(dev)
    uparams = list(net.uvalue.parameters()) if hasattr(net, "uvalue") else []
    uids_ = {id(p_) for p_ in uparams}
    groups = (net.param_groups(args.lr, args.enc_lr_mult) if hasattr(net, "param_groups")
              else [{"params": [p_ for p_ in net.parameters() if id(p_) not in uids_], "lr": args.lr, "base_lr": args.lr}])
    opt = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)

    def add_uvalue_group() -> None:            # solo value head: own group, so older optimizer states still load
        if uparams and len(opt.param_groups) == len(groups):
            opt.add_param_group({"params": uparams, "lr": args.lr, "base_lr": args.lr})
    opt_path = Path(args.init).with_name("opt.pt") if args.init else None
    if opt_path is not None and opt_path.exists():   # carry Adam moments across runs (research rec. 2)
        try:
            saved = torch.load(opt_path, map_location=dev)
            if len(saved["param_groups"]) > len(opt.param_groups):
                add_uvalue_group()
            lrs = [(g["lr"], g.get("base_lr")) for g in opt.param_groups]
            opt.load_state_dict(saved)
            _fit_adam_state(opt)
            for g, (lr, blr) in zip(opt.param_groups, lrs):
                g["lr"] = lr
                if blr is not None:
                    g["base_lr"] = blr
            print(f"loaded optimizer state from {opt_path}")
        except (ValueError, KeyError, RuntimeError) as e:
            print(f"optimizer state not loaded ({e}), fresh Adam")
    add_uvalue_group()
    spirit = tuple(float(x) for x in args.spirit.split(",")) if args.spirit else None
    if spirit is not None and not uparams:
        raise SystemExit("--spirit needs the mlp TeamPolicy (per-unit solo value head)")

    mix = tuple(float(x) for x in args.mix.split(","))
    anchor = (args.anchor_ticks, frozenset(args.anchor_roles.split(","))) if args.anchor_coef > 0 else None
    env = VecEnv(args.workers, args.envs, args.opponent, seed=int(time.time()) % 10000, shaping=args.shaping, gamma=args.gamma,
                 random_teams=not args.fixed_teams, mix=mix, anchor=anchor,
                 champ_rand=args.champ_rand)
    snap_res: dict[int, deque] = {}           # PFSP: recent learner wins per snapshot id

    def pfsp_weights(ids):
        if not args.pfsp:
            return None
        ws = []
        for k in ids:
            r = snap_res.get(k)
            x = (sum(r) + 1) / (len(r) + 2) if r else 0.5      # Laplace prior 0.5
            ws.append(max(0.02, (1 - x) ** 2))
        return ws
    pool: dict = {}                          # snapshot id -> frozen net (league)
    next_snap, last_snap = 1, time.time()

    def add_snapshot() -> None:
        nonlocal next_snap, last_snap
        snap = copy.deepcopy(net).eval()
        for prm in snap.parameters():
            prm.requires_grad_(False)
        pool[next_snap] = snap
        torch.save(net.state_dict(), out / f"snap_{next_snap:03d}.pt")
        next_snap += 1
        while len(pool) > args.pool_max:
            del pool[min(pool)]
        env.set_snapshots(sorted(pool), pfsp_weights(sorted(pool)))
        last_snap = time.time()
        print(f"league: snapshot {next_snap - 1} (pool {len(pool)})", flush=True)

    if args.opponent == "league" and args.init_pool:
        # continue a run under changed rules: its snapshots are the past opponents again
        for path in sorted(Path(args.init_pool).glob("snap_*.pt"))[-args.pool_max + 1:]:
            snap = load_policy(str(path), map_location=dev)
            snap.eval()
            for prm in snap.parameters():
                prm.requires_grad_(False)
            pool[next_snap] = snap
            torch.save(snap.state_dict(), out / f"snap_{next_snap:03d}.pt")
            next_snap += 1
        print(f"league: {len(pool)} snapshots from {args.init_pool}", flush=True)
    if args.opponent == "league" and args.init:
        add_snapshot()                        # the starting net is the first past opponent

    stacked: MixedStack | None = None       # all snapshots in one batched pass, rebuilt when the pool changes
    stacked_ids: list[int] = []

    def opponent_actions():
        """Sampled actions of all net opponents: one pass for the current net (self-play), one batched pass over
        all snapshots (stacked weights, groups padded to the largest). None without net opponents."""
        nonlocal stacked, stacked_ids
        outs = env.last
        idx = [i for i, o in enumerate(outs) if o.opp is not None]
        if not idx:
            return None, None
        acts = np.zeros((env.n, 5), np.int64)
        sts = np.zeros((env.n, 5), np.int64)
        groups: dict[int, list[int]] = {}
        for i in idx:
            groups.setdefault(outs[i].opp_id if outs[i].opp_id in pool else 0, []).append(i)
        stack = lambda ii, j: np.stack([outs[i].opp[j] for i in ii])  # noqa: E731
        with torch.no_grad():
            if 0 in groups:
                ii = groups.pop(0)
                a, st, _, _, _ = net.act(*(torch.from_numpy(stack(ii, j)).to(dev) for j in range(3)),
                                         **({"with_q": False} if net.arch == "entity_cr" else {}))
                acts[ii], sts[ii] = a.cpu().numpy(), st.cpu().numpy()
            if groups:
                ids = sorted(pool)
                if ids != stacked_ids:
                    stacked, stacked_ids = MixedStack([pool[k] for k in ids]), ids
                pos = {k: j for j, k in enumerate(ids)}
                bmax = max(len(ii) for ii in groups.values())
                o0_, u0_, m0_ = outs[idx[0]].opp[:3]
                ob = np.zeros((len(ids), bmax) + o0_.shape, np.float32)
                ub = np.zeros((len(ids), bmax) + u0_.shape, np.float32)
                mb = np.ones((len(ids), bmax) + m0_.shape, bool)
                for oid, ii in groups.items():
                    j = pos[oid]
                    ob[j, :len(ii)], ub[j, :len(ii)], mb[j, :len(ii)] = stack(ii, 0), stack(ii, 1), stack(ii, 2)
                a, st = stacked.act(torch.from_numpy(ob).to(dev), torch.from_numpy(ub).to(dev),
                                    torch.from_numpy(mb).to(dev))
                a, st = a.cpu().numpy(), st.cpu().numpy()
                for oid, ii in groups.items():
                    j = pos[oid]
                    acts[ii], sts[ii] = a[j, :len(ii)], st[j, :len(ii)]
        return acts, sts
    eps = args.opp_eps
    if eps > 0:
        env.set_opp_eps(eps)
    games_at_eps = 0
    n, T = env.n, args.steps
    credit = getattr(net, "credit", False) and args.credit_mode != "joint"   # per-unit logp, critics q_0..q_5
    perunit = credit or spirit is not None    # per-unit logp, advantage and PPO clip
    obs, units, mask, dec, sdec, _, _, _ = env.current()

    wins, rets, lens = deque(maxlen=200), deque(maxlen=200), deque(maxlen=200)
    wins_by = {k: deque(maxlen=200) for k in ("self", "snap", "heur", "heur2")}
    rets_by = {k: deque(maxlen=200) for k in ("self", "snap", "heur", "heur2")}
    t0 = time.time()
    total_steps, update = 0, 0
    log = open(out / "metrics.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["update", "minutes", "steps", "steps_per_s", "games", "win_rate", "mean_return", "mean_ticks",
                     "entropy", "value_loss", "opp_eps", "win_self", "win_snap", "win_heur", "win_heur2", "ret_self", "ret_snap", "ret_heur", "ret_heur2", "snapshots"])
    games = 0
    print(f"{n} envs, device {dev}", flush=True)
    while time.time() - t0 < args.minutes * 60:
        b_obs = np.zeros((T, n) + obs.shape[1:], np.float32)
        b_units = np.zeros((T, n) + units.shape[1:], np.float32)
        b_mask = np.zeros((T, n) + mask.shape[1:], bool)
        b_dec = np.zeros((T, n, 5), bool)
        b_act = np.zeros((T, n, 5), np.int64)
        b_sdec = np.zeros((T, n, 5), bool)
        b_st = np.zeros((T, n, 5), np.int64)
        b_logp = np.zeros((T, n, 5) if perunit else (T, n), np.float32)
        b_uval = np.zeros((T, n, 5), np.float32)
        b_urew = np.zeros((T, n, 5), np.float32)
        b_val = np.zeros((T, n), np.float32)
        b_q = np.zeros((T, n, 6), np.float32)
        b_rew = np.zeros((T, n), np.float32)
        b_done = np.zeros((T, n), np.float32)
        b_teach = np.full((T, n, 2, 5), -1, np.int64)
        for t in range(T):
            with torch.no_grad():
                o = torch.from_numpy(obs).to(dev)
                u = torch.from_numpy(units).to(dev)
                m = torch.from_numpy(mask).to(dev)
                a, st, logits, slog, v = net.act(o, u, m)
                dist = torch.distributions.Categorical(logits=logits)
                sdist = torch.distributions.Categorical(logits=slog)
                d = torch.from_numpy(dec).to(dev)
                sd = torch.from_numpy(sdec).to(dev)
                lp = dist.log_prob(a) * d + sdist.log_prob(st) * sd
                if not perunit:
                    lp = lp.sum(-1)
            b_obs[t], b_units[t], b_mask[t], b_dec[t], b_sdec[t] = obs, units, mask, dec, sdec
            if anchor is not None:
                b_teach[t] = env.teach()
            b_act[t] = a.cpu().numpy()
            b_st[t] = st.cpu().numpy()
            b_logp[t] = lp.cpu().numpy()
            if credit:
                b_q[t] = v.cpu().numpy()
                b_val[t] = b_q[t, :, 0]
            else:
                b_val[t] = (v[:, 0] if v.dim() == 2 else v).cpu().numpy()
            if spirit is not None:
                with torch.no_grad():
                    b_uval[t] = net.unit_values(net.last_x).cpu().numpy()
            oa, ost = opponent_actions()
            obs, units, mask, dec, sdec, rew, done, infos = env.step(b_act[t], b_st[t], oa, ost)
            b_rew[t], b_done[t] = rew, done
            if spirit is not None:
                b_urew[t] = env.urewards()
            for info in infos:
                if info:
                    games += 1
                    games_at_eps += 1
                    wins.append(info["win"])
                    if info.get("opp") == "snap":
                        snap_res.setdefault(info["opp_id"], deque(maxlen=100)).append(info["win"])
                    if info.get("opp") in wins_by:
                        wins_by[info["opp"]].append(info["win"])
                        rets_by[info["opp"]].append(info["return"])
                    rets.append(info["return"])
                    lens.append(info["ticks"])
        total_steps += T * n
        with torch.no_grad():
            _, _, last_v = net.heads(torch.from_numpy(obs).to(dev), torch.from_numpy(units).to(dev),
                                     torch.from_numpy(mask).to(dev))
            last_v = last_v.cpu().numpy()
        # GAE
        adv = np.zeros((T, n), np.float32)
        gae = np.zeros(n, np.float32)
        for t in reversed(range(T)):
            nxt = last_v if t == T - 1 else b_val[t + 1]
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + args.gamma * nxt * nonterm - b_val[t]
            gae = delta + args.gamma * args.lam * nonterm * gae
            adv[t] = gae
        ret = adv + b_val
        if credit:                              # unit i: own critic increment + beta * shared rest after all 5
            if args.credit_mode == "inc":
                uadv = (b_q[..., 1:] - b_q[..., :5]) + args.credit_beta * (ret - b_q[..., 5])[..., None]
            elif args.credit_mode == "base":
                uadv = ret[..., None] - b_q[..., :5]
            else:
                uadv = np.repeat(adv[..., None], 5, axis=-1)
        frac_s = min(1.0, (time.time() - t0) / (args.minutes * 60))
        tau = 0.0
        if spirit is not None:                  # team spirit: GAE of each unit's solo shaping, mixed in by 1 - tau
            with torch.no_grad():
                x_, _, _ = net.heads(torch.from_numpy(obs).to(dev), torch.from_numpy(units).to(dev),
                                     torch.from_numpy(mask).to(dev))
                last_uv = net.unit_values(x_).cpu().numpy()
            sadv = np.zeros((T, n, 5), np.float32)
            sg = np.zeros((n, 5), np.float32)
            for t in reversed(range(T)):
                nxt = last_uv if t == T - 1 else b_uval[t + 1]
                nonterm = (1.0 - b_done[t])[:, None]
                delta = b_urew[t] + args.gamma * nxt * nonterm - b_uval[t]
                sg = delta + args.gamma * args.lam * nonterm * sg
                sadv[t] = sg
            uret = sadv + b_uval
            tau = spirit[0] + (spirit[1] - spirit[0]) * frac_s
            uadv = adv[..., None] + (1.0 - tau) * args.spirit_scale * sadv

        N = T * n
        f = lambda x: torch.from_numpy(x.reshape((N,) + x.shape[2:])).to(dev)  # noqa: E731
        t_obs, t_units, t_mask, t_dec = f(b_obs), f(b_units), f(b_mask), f(b_dec).float()
        t_act, t_logp, t_adv, t_ret = f(b_act), f(b_logp), f(adv), f(ret)
        t_st, t_sdec = f(b_st), f(b_sdec).float()
        t_teach = f(b_teach) if anchor is not None else None
        anc_acc, anc_n = 0.0, 0
        kl_acc, clip_acc = 0.0, 0.0
        if spirit is not None:
            t_uret = f(uret)
        if perunit:
            t_adv = f(uadv)
            sel = t_dec > 0
            t_adv = (t_adv - t_adv[sel].mean()) / (t_adv[sel].std() + 1e-8)
        else:
            t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
        ent_acc, vl_acc, cnt = 0.0, 0.0, 0
        for g_ in opt.param_groups:            # lr warmup (fresh Adam state right after BC hurts the most)
            frac = min(1.0, (time.time() - t0) / (args.minutes * 60))
            sched = 1.0
            if args.lr_end is not None:          # cosine from lr to lr_end over the run (research #2)
                r = args.lr_end / args.lr
                sched = r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * frac))
            g_["lr"] = g_["base_lr"] * sched * (min(1.0, (update + 1) / args.warmup) if args.warmup else 1.0)
        frac = min(1.0, (time.time() - t0) / (args.minutes * 60))
        ent_coef = args.ent if args.ent_end is None else args.ent + (args.ent_end - args.ent) * frac
        stop = False
        for _ in range(args.epochs):
            if stop:
                break
            perm = torch.randperm(N, device=dev)
            for i in range(0, N, args.minibatch):
                idx = perm[i:i + args.minibatch]
                if spirit is not None:
                    x_, logits, v = net.heads(t_obs[idx], t_units[idx], t_mask[idx])
                    slog = net.stance_logits(x_, t_act[idx])
                    uv = net.unit_values(x_)
                else:
                    logits, slog, v = net(t_obs[idx], t_units[idx], t_mask[idx], t_act[idx], t_st[idx])
                dist = torch.distributions.Categorical(logits=logits)
                sdist = torch.distributions.Categorical(logits=slog)
                lp = dist.log_prob(t_act[idx]) * t_dec[idx] + sdist.log_prob(t_st[idx]) * t_sdec[idx]
                if perunit:                     # PPO clip per unit, averaged over deciding units
                    ratio = torch.exp(lp - t_logp[idx])
                    a_ = t_adv[idx]
                    obj = torch.min(ratio * a_, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a_)
                    if spirit is not None:      # sum over units, mean over samples: same scale as the team path
                        pg = -(obj * t_dec[idx]).sum() / len(idx)
                    else:
                        pg = -(obj * t_dec[idx]).sum() / t_dec[idx].sum().clamp(min=1)
                    if spirit is not None:
                        vl = 0.5 * ((v - t_ret[idx]) ** 2).mean() + 0.5 * ((uv - t_uret[idx]) ** 2).mean()
                    else:
                        vl = 0.5 * ((v - t_ret[idx].unsqueeze(-1)) ** 2).mean()
                else:
                    if v.dim() == 2:
                        v = v[:, 0]
                    ratio = torch.exp(lp.sum(-1) - t_logp[idx])
                    pg = -torch.min(ratio * t_adv[idx], torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * t_adv[idx]).mean()
                    vl = 0.5 * ((v - t_ret[idx]) ** 2).mean()
                # per deciding unit: command entropy (+ stance entropy in move ticks)
                ent = (((dist.entropy() * t_dec[idx]).sum(-1) + (sdist.entropy() * t_sdec[idx]).sum(-1))
                       / t_dec[idx].sum(-1).clamp(min=1)).mean()
                loss = pg + args.vf_coef * vl - ent_coef * ent
                if t_teach is not None:         # anchor: CE toward teacher labels (command, stance) where given
                    tc, ts = t_teach[idx][:, 0], t_teach[idx][:, 1]
                    mc, ms = tc >= 0, ts >= 0
                    if bool(mc.any()):
                        lc = -torch.log_softmax(logits, -1).gather(-1, tc.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                        ls = -torch.log_softmax(slog, -1).gather(-1, ts.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                        anc = (lc * mc).sum() / mc.sum() + (ls * ms).sum() / ms.sum().clamp(min=1)
                        loss = loss + args.anchor_coef * anc
                        anc_acc += anc.item()
                        anc_n += 1
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                with torch.no_grad():               # approx KL(old || new) and clip fraction of this minibatch
                    lr_ = torch.log(ratio)
                    kl_mb = ((ratio - 1) - lr_).mean().item()
                    kl_acc += kl_mb
                    clip_acc += ((ratio - 1).abs() > args.clip).float().mean().item()
                ent_acc += ent.item()
                if args.target_kl and kl_mb > args.target_kl:
                    stop = True
                vl_acc += vl.item()
                cnt += 1
                if stop:
                    break
        update += 1
        # curriculum: once the learner wins often enough against this eps (200 fresh games), weaken the noise
        if args.opponent == "league" and time.time() - last_snap >= args.snap_every * 60:
            add_snapshot()
        elif args.pfsp and pool and update % 10 == 0:
            env.set_snapshots(sorted(pool), pfsp_weights(sorted(pool)))
        if eps > 0 and games_at_eps >= 200 and np.mean(wins) >= args.eps_win:
            eps = max(0.0, round(eps - args.eps_step, 4))
            env.set_opp_eps(eps)
            games_at_eps = 0
            wins.clear()
            print(f"curriculum: opponent eps -> {eps:.2f}", flush=True)
        mins = (time.time() - t0) / 60
        sps = total_steps / (time.time() - t0)
        wr = float(np.mean(wins)) if wins else float("nan")
        mr = float(np.mean(rets)) if rets else float("nan")
        ml = float(np.mean(lens)) if lens else float("nan")
        writer.writerow([update, f"{mins:.2f}", total_steps, f"{sps:.0f}", games, f"{wr:.3f}", f"{mr:.3f}",
                         f"{ml:.1f}", f"{ent_acc / cnt:.3f}", f"{vl_acc / cnt:.4f}", f"{eps:.2f}"]
                        + [f"{np.mean(wins_by[k]):.3f}" if wins_by[k] else "" for k in ("self", "snap", "heur", "heur2")]
                        + [f"{np.mean(rets_by[k]):.3f}" if rets_by[k] else "" for k in ("self", "snap", "heur", "heur2")]
                        + [len(pool)])
        log.flush()
        if update % 5 == 0:
            print(f"upd {update:4d} | {mins:5.1f} min | {total_steps:8d} steps | {sps:5.0f}/s | games {games:5d} | "
                  f"win {wr:.2f} | ret {mr:+.2f} | ticks {ml:.0f} | ent {ent_acc / cnt:.2f} | eps {eps:.2f}"
                  + f" | kl {kl_acc / cnt:.4f} clip {clip_acc / cnt:.2f}"
                  + (f" | anchor ce {anc_acc / anc_n:.2f}" if anc_n else "")
                  + (f" | tau {tau:.2f}" if spirit is not None else "")
                  + (" | win/ret vs " + " ".join(f"{k} {np.mean(v):.2f}/{np.mean(rets_by[k]):+.2f}"
                                                 for k, v in wins_by.items() if v)
                     if args.opponent == "league" else ""), flush=True)
            torch.save(net.state_dict(), out / "model.pt")
            torch.save(opt.state_dict(), out / "opt.pt")
    torch.save(net.state_dict(), out / "model.pt")
    torch.save(opt.state_dict(), out / "opt.pt")
    env.close()
    print(f"done: {total_steps} steps, {games} games, win rate (last 200) {np.mean(wins) if wins else float('nan'):.2f}")


if __name__ == "__main__":
    main()
