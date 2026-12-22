"""Mutable game state. Plain dataclasses so it can be deep-copied and serialized."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any

from .config import Champion
from .mapgraph import Field, Lane, Team


class Phase(IntEnum):
    MOVE = 0
    COMBAT = 1
    FARM = 2


@dataclass
class Unit:
    uid: int
    team: Team
    champ: Champion
    field: Field
    hp: float
    alive: bool = True
    respawn_tick: int = -1
    spent: float = 0.0          # gold that already counts for power (items bought + XP)
    unspent: float = 0.0        # item gold not yet spent in base
    earned: float = 0.0         # total gold + XP gold ever earned (scoreboard)
    xp_earned: float = 0.0      # XP gold part of earned
    kills: int = 0
    assists: int = 0
    deaths: int = 0
    cs: float = 0.0                 # creep score: last-hit minion share + camps (display only)
    streak: int = 0                 # kills since the last death (shutdown bounty)
    death_streak: int = 0           # deaths since the last kill (lower kill gold)
    aggressive_last: bool = False   # pushed or positioned bold/all-in in the previous tick -> "vorne"
    stance: int = 1                 # v7: stance chosen with the last move (0 safe .. 3 all-in)
    pushed_tick: int = -1           # tick in which the unit last pushed (push fatigue in the next tick)
    lurk_tick: int = -1             # tick in which the unit last lurked unseen (ambush in the next tick)
    hover_tick: int = -1            # tick in which the unit hovers, ready to collapse into a neighbour fight
    flash_ready: int = 0            # tick from which Flash is available again
    tp_ready: int = 0               # tick from which Teleport is available again (if the champion has it)
    red_until: int = -1             # red buff active while tick < red_until
    blue_until: int = -1            # blue buff active while tick < blue_until
    # per-tick bookkeeping
    start_field: Field = Field.BASE_B
    fought: bool = False
    hit_tick: int = -1              # tick in which the unit last lost HP to a tower, poke, escape or fight (no recall)
    escaped: bool = False
    disengaged: bool = False        # escaped an engage this tick but stayed in the field


@dataclass
class LaneState:
    active: bool = False
    pos: int = 0        # -4 blue base ... +4 red base
    blue: int = 0       # blue minion units at the front (a cannon counts cannon_weight)
    red: int = 0        # red minion units at the front
    bgold: float = 0.0  # gold value of the blue stock at the front
    rgold: float = 0.0
    prog: float = 0.0   # movement points an unopposed front carries into the next tick (+ blue, - red)
    # waves still walking towards the front: per team a list of [pos, units, gold, movement points carried]
    transit: list[list[list[float]]] = field(default_factory=lambda: [[], []])


@dataclass
class Structures:
    outer_hp: list[list[float]]           # T1 [team][lane]
    inner_hp: list[list[float]]           # T2 [team][lane]
    base_hp: list[list[float]]            # T3 [team][lane]
    inhib_hp: list[list[float]]           # [team][lane]
    inhib_respawn_tick: list[list[int]]   # [team][lane], -1 = standing
    nexus_tower_hp: list[list[float]]     # [team][2]
    nexus_tower_respawn_tick: list[list[int]]
    nexus_hp: list[float]                 # [team]

    def tower_at(self, team: "Team", lane: "Lane", depth: int) -> str | None:
        """Structure of `team` standing in its tower field (lane, depth 1-3):
        'outer' (T1), 'inner' (T2), 'base' (T3), then 'inhib' in the T3 field, or None."""
        if depth == 1:
            return "outer" if self.outer_hp[team][lane] > 0 else None
        if depth == 2:
            return "inner" if self.inner_hp[team][lane] > 0 else None
        if self.base_hp[team][lane] > 0:
            return "base"
        if self.inhib_hp[team][lane] > 0:
            return "inhib"
        return None

    def shoots(self, team: "Team", lane: "Lane", depth: int) -> bool:
        """A living tower (not the inhibitor) stands in that field."""
        k = self.tower_at(team, lane, depth)
        return k is not None and k != "inhib"

    def exposed(self, team: "Team", lane: "Lane", depth: int) -> bool:
        """All structures in front of that depth are down (towers fall in order)."""
        return all(self.tower_at(team, lane, d) is None for d in range(1, depth))

    def lane_open(self, team: "Team", lane: "Lane") -> bool:
        """T3 of the lane down: the base is reachable from there."""
        return self.base_hp[team][lane] <= 0 and self.exposed(team, lane, 3)

    def base_target(self, team: "Team") -> str | None:
        """Next base structure: 'ntower', then 'nexus'; None while no inhibitor is down (invulnerable)."""
        if all(h > 0 for h in self.inhib_hp[team]):
            return None
        if any(h > 0 for h in self.nexus_tower_hp[team]):
            return "ntower"
        return "nexus"

    def base_defenders(self, team: "Team") -> int:
        """Living nexus towers of `team` (they shoot in the base)."""
        return sum(h > 0 for h in self.nexus_tower_hp[team])


@dataclass
class Objective:
    alive: bool = False
    hp: float = 0.0
    max_hp: float = 0.0             # HP at spawn; an objective nobody hits resets to it (leash reset)
    spawn_tick: int | None = None   # None = never again
    kind: str = ""                  # drake pit: "drake" | "elder"; baron pit: "grubs" | "herald" | "baron"


@dataclass
class TeamState:
    drakes: int = 0
    grubs: int = 0                  # Voidgrubs taken (champion structure damage bonus)
    herald: bool = False            # Rift Herald charge, used on the next champion structure hit
    elder_until: int = -1           # Elder buff active while tick < elder_until
    soul: bool = False
    baron_until: int = -1           # buff active while tick < baron_until
    baron_gold: float = 0.0         # Hand of Baron: flat fight gold per champion while the buff is active
    ward_charges: int = 0
    ward_next_regen: int = 0
    sweep_charges: int = 0
    sweep_next_regen: int = 0
    wards: dict[Field, int] = field(default_factory=dict)   # field -> expiry tick (exclusive)
    last_obj_tick: int = -10
    last_obj_field: Field | None = None
    behind_since: int = -1          # first tick of the current stretch behind by objective_threshold gold (-1 = not)


@dataclass
class GameState:
    tick: int
    phase: Phase
    units: list[Unit]
    lanes: list[LaneState]
    structures: Structures
    drake: Objective
    baron: Objective
    camps: dict[Field, int]             # quadrant -> tick from which camps are up
    teams: list[TeamState]
    vision_start: list[set[Field]]      # per team, vision at the start of the tick
    scuttle: dict[Field, int] = field(default_factory=dict)       # river pit field -> tick the crab is up
    camp_progress: dict[Field, list[int]] = field(default_factory=dict)  # camp -> [team, FARM ticks done]
    first_blood: bool = False
    first_tower: bool = False
    winner: Team | None = None
    terminal: bool = False
    returns: tuple[float, float] = (0.0, 0.0)
    events: list[str] = field(default_factory=list)

    def clone(self) -> "GameState":
        return copy.deepcopy(self)

    def team_units(self, team: Team) -> list[Unit]:
        return [u for u in self.units if u.team == team]

    def units_in(self, f: Field, team: Team | None = None, alive: bool = True) -> list[Unit]:
        return [u for u in self.units
                if u.field == f and (not alive or u.alive) and (team is None or u.team == team)]

    def elder_active(self, team: Team) -> bool:
        return self.tick < self.teams[team].elder_until

    def baron_active(self, team: Team) -> bool:
        return self.tick < self.teams[team].baron_until

    def front_field(self, lane: Lane) -> Field | None:
        from .mapgraph import lane_field
        ls = self.lanes[lane]
        return lane_field(lane, ls.pos) if ls.active else None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly snapshot (used by replays)."""
        def conv(o: Any) -> Any:
            if isinstance(o, dict):
                return {str(int(k)) if isinstance(k, IntEnum) else str(k): conv(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [conv(x) for x in o]
            if isinstance(o, set):
                return sorted(conv(x) for x in o)
            if isinstance(o, IntEnum):
                return int(o)
            if isinstance(o, float):
                return round(o, 2)
            return o
        d = asdict(self)
        d.pop("events")
        return conv(d)
