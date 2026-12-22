"""Round-based fight resolution (rules v3.3).

A fight runs for up to `rounds` rounds. In each round every fighter deals damage proportional to its
power relative to the average power of everyone in the fight; a side focuses its damage on the enemy
with the lowest HP and overkill spills to the next target. Structures and minions add damage, the
engaging side gets a burst in round 1. After each round the clearly weaker side tries to retreat
(per-unit escape roll), so fights can end with kills, partial escapes or just HP trades.

HP is continuous (v5): 3.0 = full health, shown as a percentage in the UI.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import rules
from .config import Config
from .mapgraph import Team


@dataclass
class Fighter:
    uid: int
    team: Team
    name: str
    power: float
    hp: float
    dis: int
    eng: int
    forward: bool = False
    dmg_mult: float = 1.0            # e.g. Flash used in the fight
    dur: int = 3                     # durability: damage taken / (dur/3)^dur_exp
    reach: int = 3                   # backline access
    var: int = 3                     # randomness of this champion's fights
    join_round: int = 1              # > 1: collapses in from a neighbouring field at the start of that round
    join_surprise: bool = False      # the collapse came out of the fog
    stance: int = 2                  # v7 stance: scales damage dealt and taken (stance.fight_dealt / fight_taken)
    cc: int = 3                      # crowd control brought (comp.cc_*)
    ccv: int = 3                     # damage lost when crowd-controlled
    ench: float = 1.0                # enchanter power for the allies in this fight (comp.ench_*)
    burst: float = 3.0               # damage timing: front-loaded (5) vs ramping tank shredder (1)
    mob: float = 3.0                 # triangle profile: mobility (reach/dis), range, stat-check (duel/durability)
    rng_: float = 3.0
    stat: float = 3.0
    prot: float = 1.0                # this round: damage taken is divided by this (ally shields/heals)


@dataclass(frozen=True)
class FightContext:
    tick: int
    tower: Team | None = None        # owner of a living outer tower in the field
    base: Team | None = None         # owner of the base the fight happens in
    base_towers: int = 2             # living nexus towers there (base damage scales with them)
    minion_adv: int = 0              # blue minions minus red minions at the front (0 if no front)
    engager: Team | None = None      # None = both engaged
    surprise: bool = False           # engager came out of the defender's fog
    escape_shift: tuple[float, float] = (0.0, 0.0)  # escape logit shift for (blue, red) fighters, e.g. red buff slow
    lethality: float = 1.0           # low levels deal less damage relative to HP (v6, replaces the tick ramp)
    engage_mult: float = 1.0         # extra round-1 multiplier for the engaging side (terrain corridor)
    minion_aggro: float = 0.0        # v7: HP per round the enemy minions add against the aggressor
    aggressor_escape: float = 0.0    # v7: mid-fight escape logit malus of the aggressor when it loses
    tower_hp: float | None = None    # HP one tower deals over the whole fight (None: at the lab's reference level)


@dataclass
class FightResult:
    hp: dict[int, float]             # final HP of every fighter (0 = dead)
    dead: list[int]
    escaped: list[int]
    winner: Team | None
    rounds: int
    log: list[str] = field(default_factory=list)
    joined: list[int] = field(default_factory=list)   # collapsers that arrived (the others never got there)


def _side_strength(fs: list[Fighter]) -> float:
    return sum(f.power * max(f.hp, 0.0) for f in fs)


def triangle_score(a: Fighter, b: Fighter) -> float:
    """Cyclic matchup (Raphi 2026-12-21): mobility beats range, range beats stat-check, stat-check beats
    mobility. Profiles are shares, so only the mix counts; antisymmetric: score(a, b) = -score(b, a)."""
    sa, sb = a.mob + a.rng_ + a.stat, b.mob + b.rng_ + b.stat
    ma, ra, ta = a.mob / sa, a.rng_ / sa, a.stat / sa
    mb, rb, tb = b.mob / sb, b.rng_ / sb, b.stat / sb
    return (ma * rb - ra * mb) + (ra * tb - ta * rb) + (ta * mb - ma * tb)


def _deal(damage: float, targets: list[Fighter], dive: bool, dur_exp: float,
          taken: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)) -> dict[int, float]:
    """Focus fire with overkill spill. A frontline round hits the most durable targets first (tanks
    absorb), a dive round the strongest damage dealers; within that, low HP first. Durability reduces
    the damage a target takes. Returns for every target killed when in the round it died (share of the
    damage spent until then, 0..1): it only fought until that moment."""
    total = damage
    died: dict[int, float] = {}
    if dive:
        order = sorted(targets, key=lambda f: (-f.power / (f.dur / 3) ** dur_exp, f.hp, f.uid))
    else:
        order = sorted(targets, key=lambda f: (-f.dur, f.hp, f.uid))
    for t in order:
        if damage <= 0:
            break
        resist = (t.dur / 3) ** dur_exp / taken[t.stance] * t.prot
        take = min(damage / resist, t.hp)
        t.hp -= take
        damage -= take * resist
        if t.hp <= 1e-9 and total > 0:
            died[t.uid] = (total - damage) / total
    return died


def _mean(fs: list[Fighter], attr: str) -> float:
    return sum(getattr(f, attr) for f in fs) / len(fs) if fs else 3.0


def cc_budget(fs: list[Fighter]) -> float:
    """CC a side brings: 0 (cc 1) to 1 (cc 5) per champion."""
    return sum((f.cc - 1) / 4.0 for f in fs)


def cc_loads(targets: list[Fighter], threat: dict[int, float], casters: list[Fighter], alpha: float,
             noise: dict[int, float], cfg: Config) -> dict[int, float]:
    """CC load per target: the casters' budget spread (1 - alpha) evenly and alpha by threat (damage share),
    with lognormal noise per target (who actually gets hit)."""
    if not targets:
        return {}
    b = cc_budget(casters)
    tot = sum(threat.values())
    n = len(targets)
    return {f.uid: b * ((1.0 - alpha) / n + alpha * (threat[f.uid] / tot if tot > 0 else 1.0 / n)) * noise[f.uid]
            for f in targets}


def cc_effect(load: float, cfg: Config) -> float:
    """Saturating CC effect: ~load for small loads, at most comp.cc_sat (more CC than that is wasted)."""
    sat = cfg.comp.cc_sat
    return sat * (1.0 - math.exp(-load / sat))


def ench_loads(allies: list[Fighter], threat: dict[int, float], cfg: Config) -> dict[int, float]:
    """Enchant effect per ally: every other ally's power (ench - 1)/4, spread (1 - alpha) evenly and alpha by
    damage share (a Lulu buffs the carry), saturating at comp.ench_sat. An enchanter does not buff itself."""
    c = cfg.comp
    out = {}
    tot = sum(threat.values())
    n = len(allies)
    for f in allies:
        e = sum((g.ench - 1) / 4.0 for g in allies if g is not f)
        if e <= 0 or n < 2:
            out[f.uid] = 0.0
            continue
        w = threat[f.uid] / tot if tot > 0 else 1.0 / n
        # share of the enchanters' attention this ally gets: even over the n-1 others, or by damage share
        load = e * min(1.0, (1 - c.ench_alpha) / (n - 1) + c.ench_alpha * w)
        out[f.uid] = c.ench_sat * (1.0 - math.exp(-load / c.ench_sat))
    return out


def cc_escape_shift(load: float, cfg: Config) -> float:
    """Escape logit malus from CC load, relative to an average champion's CC on one defender."""
    c = cfg.comp
    return c.cc_escape * ((1.0 - math.exp(-load)) - (1.0 - math.exp(-c.cc_escape_ref)))


def resolve_fight(blue: list[Fighter], red: list[Fighter], ctx: FightContext,
                  cfg: Config, rng: random.Random) -> FightResult:
    fc = cfg.fight
    fighters = {Team.BLUE: blue, Team.RED: red}
    hp0 = {f.uid: f.hp for f in blue + red}
    p_ref = sum(f.power for f in blue + red) / len(blue + red)
    everyone = blue + red
    var_f = sum(f.var for f in everyone) / len(everyone) / 3.0
    # team noise shrinks with fight size: a 1v1 is a coin of outplays, a 5v5 mostly follows the stats
    size_f = min(1.0, (fc.noise_size_ref / len(everyone)) ** fc.noise_size_exp)
    noise = {t: math.exp(rng.gauss(0.0, fc.team_noise_sigma * var_f * size_f)) for t in Team}
    # the engage burst too: a pick lives from the first spell, a 5v5 much less (Raphi 2026-12-18: big fights follow stats)
    burst = 1.0 + (fc.engage_burst - 1.0) * min(1.0, (fc.noise_size_ref / len(everyone)) ** fc.burst_size_exp)
    unit_noise = {f.uid: math.exp(rng.gauss(0.0, fc.unit_noise_sigma * f.var / 3.0)) for f in everyone}
    big = {t: len(fighters[t]) >= 3 for t in Team}
    minion_k = rules.minion_k(ctx.tick, cfg)
    early = ctx.lethality
    # the tower only shoots if its owner was engaged (dive); if the owner engaged it is a safety net
    tower_shoots = ctx.tower is not None and ctx.engager != ctx.tower
    tower_hp = ctx.tower_hp if ctx.tower_hp is not None else rules.tower_fight_hp(None, cfg)
    active = {t: [f for f in fighters[t] if f.join_round <= 1] for t in Team}
    pending = {t: [f for f in fighters[t] if f.join_round > 1] for t in Team}
    cc = cfg.comp
    cc_alpha = {t: min(1.0, max(0.0, cc.cc_alpha + cc.cc_alpha_reach * (_mean(fighters[t], "reach") - 3.0)
                                + rng.gauss(0.0, cc.cc_alpha_sigma))) for t in Team}
    cc_noise = {f.uid: math.exp(rng.gauss(0.0, cc.cc_load_sigma)) for f in everyone}
    load: dict[Team, dict[int, float]] = {t: {} for t in Team}
    joined: list[int] = []
    escaped: list[int] = []
    log: list[str] = []
    rounds_played = 0

    for rnd in range(fc.rounds):
        if rnd > 0 and active[Team.BLUE] and active[Team.RED]:
            # collapsers arrive while the fight is still running
            for t in Team:
                for f in [f for f in pending[t] if f.join_round <= rnd + 1]:
                    pending[t].remove(f)
                    active[t].append(f)
                    joined.append(f.uid)
                    log.append(f"{f.name} joint in Runde {rnd + 1}" + (" aus dem Fog" if f.join_surprise else ""))
        if not active[Team.BLUE] or not active[Team.RED]:
            break
        rounds_played += 1
        dmg = {}
        share: dict[Team, dict[int, float]] = {}

        shape = 1.0 - 2.0 * rnd / max(1, fc.rounds - 1)          # +1 in round 1 ... -1 in the last round

        def unit_dmg(f: Fighter) -> float:
            d = ((f.power / p_ref) ** fc.power_exponent * unit_noise[f.uid] * f.dmg_mult
                 * cfg.stance.fight_dealt[f.stance])
            d *= max(0.1, 1.0 + cfg.comp.burst_k * (f.burst - 3) / 2 * shape)
            if cfg.comp.tri_k:
                foes = active[f.team.other]
                if foes:
                    d *= max(0.1, 1.0 + cfg.comp.tri_k * sum(triangle_score(f, e) for e in foes) / len(foes))
            if f.join_round > 1 and f.join_round == rnd + 1:
                d *= fc.engage_burst * (fc.surprise_burst if f.join_surprise else 1.0)
            return d
        raw = {t: {f.uid: unit_dmg(f) for f in active[t]} for t in Team}
        # CC (Raphi 2026-12-21): the enemy's CC lands on t's champions by threat with a focus drawn per fight,
        # and costs each one damage by its CC vulnerability
        for t in Team:
            load[t] = cc_loads(active[t], raw[t], active[t.other], cc_alpha[t.other], cc_noise, cfg)
        # enchanters (2026-12-21): shields/heals/buffs go to the allies, mostly the strongest one
        boost = {t: ench_loads(active[t], raw[t], cfg) for t in Team}
        for t in Team:
            for f in active[t]:
                f.prot = 1.0 + cfg.comp.ench_def * boost[t][f.uid]
        for t in Team:
            parts = {f.uid: raw[t][f.uid] * max(0.1, 1.0 - cfg.comp.cc_k * (f.ccv - 1) / 4.0
                                             * cc_effect(load[t][f.uid], cfg))
                     * (1.0 + cfg.comp.ench_dmg * boost[t][f.uid])
                     for f in active[t]}
            d = sum(parts.values()) * fc.dmg_per_round * noise[t] * early
            if rnd == 0 and (ctx.engager is None or ctx.engager == t):
                d *= burst * (fc.surprise_burst if ctx.surprise and ctx.engager == t else 1.0)
                if ctx.engager == t:
                    d *= ctx.engage_mult
            tot = sum(parts.values())
            share[t] = {uid: d * v / tot for uid, v in parts.items()} if tot > 0 else {}
            towers = (1.0 if ctx.tower == t and tower_shoots else 0.0) + \
                (ctx.base_towers * cfg.structures.base_aggro_factor if ctx.base == t else 0.0)   # nexus: none
            if towers:
                d += towers * tower_hp / fc.rounds          # one tower's fight damage, spread over the rounds
            adv = ctx.minion_adv * t.sign
            if adv > 0:
                d += minion_k * min(adv / fc.minion_ref, fc.minion_v_cap)
            if ctx.engager is not None and t != ctx.engager:
                d += ctx.minion_aggro                       # t's minions shoot the aggressor
            dmg[t] = d
        # Raphi: a champion killed mid-round only deals damage until it dies -> the round runs in substeps,
        # each dealing 1/k of the damage of the champions still alive (structures/minions keep shooting)
        k = fc.substeps
        dive = {}
        for t in Team:
            reach = sum(f.reach for f in active[t]) / len(active[t])
            dive[t] = rng.random() < min(0.95, fc.reach_dive * reach)
        extra = {t: dmg[t] - sum(share[t].values()) for t in Team}
        for _ in range(k):
            alive = {t: [f for f in active[t] if f.hp > 1e-9] for t in Team}
            if not alive[Team.BLUE] or not alive[Team.RED]:
                break
            step = {t: (sum(share[t][f.uid] for f in alive[t]) + extra[t]) / k for t in Team}
            for t in Team:
                exp_t = fc.dur_exp
                if cfg.comp.shred_k:
                    tot = sum(share[t][f.uid] for f in alive[t])
                    bt = sum(share[t][f.uid] * f.burst for f in alive[t]) / tot if tot > 0 else 3.0
                    exp_t = max(0.0, fc.dur_exp * (1.0 + cfg.comp.shred_k * (bt - 3) / 2))
                _deal(step[t], alive[t.other], dive[t], exp_t, cfg.stance.fight_taken)
        for t in Team:
            active[t] = [f for f in active[t] if f.hp > 1e-9]
        if not active[Team.BLUE] or not active[Team.RED] or rnd == fc.rounds - 1:
            break
        # the clearly weaker side tries to get out
        sb, sr = _side_strength(active[Team.BLUE]), _side_strength(active[Team.RED])
        if sb >= sr * fc.retreat_margin:
            loser = Team.RED
        elif sr >= sb * fc.retreat_margin:
            loser = Team.BLUE
        else:
            continue
        max_eng = max(f.eng for f in active[loser.other])
        stay = []
        for f in active[loser]:
            p = rules.escape_prob(f.dis, max_eng, ctx.tower == loser or ctx.base == loser,
                                  not f.forward, True, cfg)
            extra = max(0, len(active[loser.other]) - len(active[loser]))
            p = rules.sigmoid(math.log(p / (1 - p)) + fc.midfight_escape - fc.chase_per_extra * extra
                              + ctx.escape_shift[loser]
                              - (ctx.aggressor_escape if loser == ctx.engager else 0.0)
                              + (fc.teamfight_escape if big[loser] else 0.0)
                              + (fc.tower_safe_escape if ctx.tower == loser and not tower_shoots else 0.0)
                              - cc_escape_shift(load[loser].get(f.uid, 0.0), cfg))
            if rng.random() < p:
                escaped.append(f.uid)
                log.append(f"{f.name} entkommt nach Runde {rnd + 1} ({p:.0%})")
            else:
                stay.append(f)
        active[loser] = stay

    # winner = side that kept the larger share of its starting strength (continuous HP)
    took_part = {t: [f for f in fighters[t] if f.join_round <= 1 or f.uid in joined] for t in Team}
    keep = {t: _side_strength(took_part[t]) / max(1e-9, sum(f.power * hp0[f.uid] for f in took_part[t]))
            for t in Team}
    if abs(keep[Team.BLUE] - keep[Team.RED]) < 1e-9:
        winner = None
    else:
        winner = Team.BLUE if keep[Team.BLUE] > keep[Team.RED] else Team.RED

    # continuous HP (v5): no rounding
    final: dict[int, float] = {}
    dead: list[int] = []
    for f in blue + red:
        if f.hp <= 1e-9:
            final[f.uid] = 0.0
            dead.append(f.uid)
        else:
            final[f.uid] = f.hp
    return FightResult(hp=final, dead=dead, escaped=escaped, winner=winner, rounds=rounds_played, log=log,
                       joined=joined)
