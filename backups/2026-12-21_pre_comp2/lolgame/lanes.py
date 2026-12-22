"""Minion stock resolution for one lane in phase 3 (rules v3.1, section Wellen)."""

from __future__ import annotations

import math

from dataclasses import dataclass

from .config import Config
from .mapgraph import LANE_DEPTH, Team


@dataclass(frozen=True)
class LaneInput:
    pos: int
    blue: int
    red: int
    blue_clear: int          # total clear capacity of blue pushers in the front field (0 if zoned)
    red_clear: int
    blue_new: int = 0         # blue minions arriving at the front this tick (walking waves)
    red_new: int = 0
    blue_baron: bool = False
    red_baron: bool = False
    blue_def: tuple[bool, bool, bool] = (True, True, True)   # structure standing at depth 1..3 (T1, T2, T3/inhib)
    red_def: tuple[bool, bool, bool] = (True, True, True)
    # walking of an unopposed front (time model): lane edge costs (edge pos -> pos+1 at index pos + LANE_DEPTH),
    # movement points of a full tick, carried progress (+ towards red, - towards blue) and the nearest enemy wave
    # still in transit ahead of each side's front (the front stops where it meets it)
    costs: tuple[int, ...] = ()
    points: float = 0.0
    prog: float = 0.0
    blue_block: int | None = None
    red_block: int | None = None


@dataclass(frozen=True)
class LaneResult:
    pos: int
    blue: int
    red: int
    red_dead: int             # red minions killed by blue champions or blue minions
    blue_dead: int
    red_dead_by_tower: int    # red minions killed by a blue structure
    blue_dead_by_tower: int
    crash_on: Team | None     # owner of the structure the attacking minions reached (None: no structure)
    at_tower: int             # attacking minions that reached the structure this tick (before tower shots)
    crash_damage: float       # structure damage by those minions
    prog: float = 0.0         # movement points the front carries into the next tick (+ blue, - red)


def _defender_at(pos: int, inp: LaneInput) -> Team | None:
    """Owner of a structure that defends the front field (and kills attacking minions)."""
    if pos >= LANE_DEPTH or 1 <= pos <= 3 and inp.red_def[pos - 1]:
        return Team.RED
    if pos <= -LANE_DEPTH or -3 <= pos <= -1 and inp.blue_def[-pos - 1]:
        return Team.BLUE
    return None


def resolve_lane(inp: LaneInput, cfg: Config) -> LaneResult:
    lc = cfg.lanes
    b = inp.blue + inp.blue_new
    r = inp.red + inp.red_new

    # 1. champions clear (simultaneous)
    kill_r = min(r, inp.blue_clear)
    kill_b = min(b, inp.red_clear)
    r -= kill_r
    b -= kill_b
    red_dead, blue_dead = kill_r, kill_b

    # 2. minions trade (simultaneous). The clear takes the whole tick, so the cleared minions still fight part of
    # it (otherwise a fully cleared wave never hurts the other wave).
    rate_b = lc.baron_trade_rate if inp.blue_baron else lc.trade_rate
    rate_r = lc.baron_trade_rate if inp.red_baron else lc.trade_rate
    # a team's champions need kills / capacity of the tick for their clear; the cleared minions fight on average
    # clear_trade_share (half) of that time
    t_b = kill_r / inp.blue_clear if inp.blue_clear else 0.0      # time blue champions spend clearing red
    t_r = kill_b / inp.red_clear if inp.red_clear else 0.0
    b0, r0 = b + kill_b, r + kill_r
    eff_b = b + lc.clear_trade_share * t_r * kill_b
    eff_r = r + lc.clear_trade_share * t_b * kill_r
    # every fighting stock kills at least one (rounding let 1-2 minions live forever and stack with the next wave)
    kr = min(r, math.ceil(eff_b * rate_b - 1e-9))
    kb = min(b, math.ceil(eff_r * rate_r - 1e-9))
    r -= kr
    b -= kb
    red_dead += kr
    blue_dead += kb

    # 3. attacking minions that reach a structure hit it; the structure shoots some of them
    red_by_tower = blue_by_tower = 0
    crash_on: Team | None = None
    at_tower = 0
    defender = _defender_at(inp.pos, inp)
    if defender == Team.RED and b > 0:
        crash_on, at_tower = Team.RED, b
        blue_by_tower = min(b, int(round(lc.tower_kills)))
        b -= blue_by_tower
    elif defender == Team.BLUE and r > 0:
        crash_on, at_tower = Team.BLUE, r
        red_by_tower = min(r, int(round(lc.tower_kills)))
        r -= red_by_tower
    crash_damage = lc.minion_structure_dmg * at_tower

    # 4. the front moves. An unopposed wave walks for the part of the tick after the enemy wave died, with
    # movement points carried over (no field thresholds); two standing waves push one field at a big difference.
    pos, prog = inp.pos, 0.0
    if b > 0 and r == 0 and inp.costs:
        alive = 0.0 if r0 == 0 else (t_b if kr == 0 else 1.0)        # how long the red wave was still standing
        pos, prog = _walk(inp, pos, Team.BLUE, (1.0 - alive) * inp.points + max(inp.prog, 0.0), inp.blue_block)
    elif r > 0 and b == 0 and inp.costs:
        alive = 0.0 if b0 == 0 else (t_r if kb == 0 else 1.0)
        pos, prog = _walk(inp, pos, Team.RED, (1.0 - alive) * inp.points + max(-inp.prog, 0.0), inp.red_block)
        prog = -prog
    else:
        diff = b - r
        if diff >= lc.front_shift and pos < LANE_DEPTH:
            if _defender_at(pos, inp) != Team.RED:
                pos += 1
        elif diff <= -lc.front_shift and pos > -LANE_DEPTH:
            if _defender_at(pos, inp) != Team.BLUE:
                pos -= 1

    return LaneResult(pos=pos, blue=b, red=r, red_dead=red_dead, blue_dead=blue_dead,
                      red_dead_by_tower=red_by_tower, blue_dead_by_tower=blue_by_tower,
                      crash_on=crash_on, at_tower=at_tower, crash_damage=crash_damage, prog=prog)


def _walk(inp: LaneInput, pos: int, team: Team, pts: float, block: int | None) -> tuple[int, float]:
    """Walk an unopposed front towards the enemy base with `pts` movement points. It stops (and drops its
    progress) in a field defended by an enemy structure, at the end of the lane, or where it meets the nearest
    enemy wave in transit. Returns (new position, points carried into the next tick)."""
    sg = team.sign
    while True:
        if abs(pos + sg) > LANE_DEPTH or _defender_at(pos, inp) == team.other:
            return pos, 0.0
        if block is not None and (pos - block) * sg >= 0:
            return pos, 0.0
        step = inp.costs[pos + LANE_DEPTH] if sg > 0 else inp.costs[pos - 1 + LANE_DEPTH]
        if pts < step:
            return pos, pts
        pts -= step
        pos += sg
