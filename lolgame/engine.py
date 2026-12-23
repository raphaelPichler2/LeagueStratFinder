"""Game engine: two decision phases per tick (rules v7: 15 s ticks, movement points, stances).

API:
    game = Game(cfg)
    s = game.initial_state()
    while not s.terminal:
        cmds = {uid: <cmd> for uid in game.deciding_units(s)}   # both teams, simultaneous
        game.apply(s, cmds, rng)

Commands per phase:
    MOVE:   MoveCmd(dest, ward, sweep, tp, hover, stance)   stance 0 safe .. 3 all-in, chosen blind
    FARM:   FarmCmd
After the moves, every field with both teams resolves at once from the stances (fight or poke); there is
no separate combat decision any more (Phase.COMBAT is kept only so phase indices stay stable).
Chance (fight, escape, poke) is drawn from the rng passed to apply().
"""

from __future__ import annotations

import dataclasses
import heapq
import math
import random
from dataclasses import dataclass, replace
from enum import IntEnum

from . import rules
from .config import Config, TeamsCfg
from .fight import FightContext, Fighter, cc_escape_shift, resolve_fight
from .lanes import LaneInput, resolve_lane
from .mapgraph import (
    TERRAIN, BASE, CAMP_KIND, CAMP_OWNER, CAMPS, DIST, FIELD_LABEL, LANE_DEPTH, LANE_FIELDS, ROLE_LANE, NEIGHBORS,
    SCUTTLE_FIELDS, TOWER_FIELD, TOWER_FIELD_INFO, Field, Lane, Team, all_pairs_points, base_owner, is_base,
    lane_field, point_costs,
)
from .state import GameState, LaneState, Objective, Phase, Structures, TeamState, Unit

# champion stats drawn fresh by draft_random(champ_rand > 0)
RANDOM_STATS = ("tf", "du", "ga", "wc", "eng", "dis", "dur", "reach", "var", "poke", "cc", "ccv", "ench", "burst", "range", "sus")


@dataclass(frozen=True)
class MoveCmd:
    dest: Field
    ward: bool = False
    sweep: bool = False
    tp: bool = False        # Teleport instead of walking (dest may be far away)
    hover: bool = False     # stay and hover: collapse into a fight in a neighbouring field (from round 2)
    stance: int = 1         # v7: 0 safe, 1 careful, 2 bold, 3 all-in (how aggressively the unit positions)


SAFE, CAREFUL, BOLD, ALL_IN = 0, 1, 2, 3
STANCES = (SAFE, CAREFUL, BOLD, ALL_IN)
STANCE_LABEL = {SAFE: "safe", CAREFUL: "vorsichtig", BOLD: "offensiv", ALL_IN: "all-in"}


class FarmCmd(IntEnum):
    FARM = 0
    PUSH = 1
    NO_FARM = 2
    HIT_STRUCTURE = 3
    HIT_OBJECTIVE = 4
    RECALL = 5
    LURK = 6         # wait unseen in this field (bush): ambush whoever walks in next tick


Command = MoveCmd | FarmCmd

def _name(u: Unit) -> str:
    return u.champ.name


def _fmt_tick(tick: int, cfg: Config) -> str:
    secs = int(tick * cfg.time.tick_seconds)
    return f"{secs // 60}:{secs % 60:02d}"


@dataclass(frozen=True)
class WaveSpawn:
    second: float
    units: int          # minion units (a cannon counts cannon_weight)
    gold: float         # gold value of the whole wave
    cannon: bool


def wave_schedule(cfg: Config) -> list[WaveSpawn]:
    """All regular wave spawns of a game on the seconds clock (Season 2026 timings, rules v6)."""
    lc = cfg.lanes
    end = cfg.time.time_cap * cfg.time.tick_seconds

    def phase(table: tuple, t: float):
        for limit, v in table:
            if t < limit:
                return v
        return table[-1][1]

    out = []
    t, n = float(lc.first_wave_sec), 1
    while t < end:
        normals = int(phase(lc.wave_normals_sec, t))
        cannon = n % int(phase(lc.cannon_every_sec, t)) == 0
        units, gold = normals, normals * lc.minion_gold
        if cannon:
            if t >= lc.cannon_replaces_from_sec:
                units, gold = units - 1, gold - lc.minion_gold
            g0, g1 = lc.cannon_gold
            units += lc.cannon_weight
            gold += g0 + (g1 - g0) * min(1.0, t / lc.cannon_gold_full_sec)
        out.append(WaveSpawn(t, units, gold, cannon))
        t += phase(lc.wave_interval_sec, t)
        n += 1
    return out


class Game:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        mc = cfg.movement
        self.cost = point_costs(mc.unit, mc.detour_lane, mc.detour_jungle, mc.detour_pit)
        self.pdist = all_pairs_points(self.cost)
        self._lane_field_set = {f for fs in LANE_FIELDS.values() for f in fs if not is_base(f)}
        self.waves = wave_schedule(cfg)
        self._dist_cache: dict[tuple, tuple[dict[Field, int], dict[Field, Field]]] = {}
        # lane step costs: cost of moving from lane position p to p + 1 (index p + LANE_DEPTH)
        self.lane_cost = {lane: [self.cost[a][b] for a, b in zip(fs, fs[1:])] for lane, fs in LANE_FIELDS.items()}
        self.spawns: dict[int, list[WaveSpawn]] = {}
        for w in self.waves:
            self.spawns.setdefault(int(w.second // cfg.time.tick_seconds), []).append(w)

    # ------------------------------------------------------------------ setup
    def draft_random(self, rng: random.Random, champ_rand: float = 0.0) -> TeamsCfg:
        """Random teams: per role, each side independently gets one champion from the pool of that role
        (all champions of that role in the config, both sides). Role order follows the blue config list.
        champ_rand: chance per pick that the champion gets fully random stats 1-5 (training only: lets the
        net generalize to champions it has never seen; role, TP and Smite stay)."""
        pool = {c.role: [] for c in self.cfg.teams.blue}
        for c in self.cfg.teams.blue + self.cfg.teams.red:
            if c not in pool[c.role]:
                pool[c.role].append(c)
        roles = [c.role for c in self.cfg.teams.blue]

        def pick(r: str):
            c = rng.choice(pool[r])
            if champ_rand > 0 and rng.random() < champ_rand:
                stats = {k: rng.randint(1, 5) for k in RANDOM_STATS}
                stats["ap"] = round(rng.random(), 2)
                c = dataclasses.replace(c, name=f"{c.name}*", **stats)
            return c
        blue = tuple(pick(r) for r in roles)
        return TeamsCfg(blue=blue, red=tuple(pick(r) for r in roles))

    def initial_state(self, teams: TeamsCfg | None = None) -> GameState:
        cfg = self.cfg
        teams_cfg = teams or cfg.teams
        units: list[Unit] = []
        for team, champs in ((Team.BLUE, teams_cfg.blue), (Team.RED, teams_cfg.red)):
            for champ in champs:
                units.append(Unit(uid=len(units), team=team, champ=champ, field=BASE[team],
                                  hp=cfg.power.max_hp, spent=cfg.gold.start_spent,
                                  earned=cfg.gold.start_spent, start_field=BASE[team]))
        sc = cfg.structures
        structures = Structures(
            outer_hp=[[float(sc.outer_hp)] * 3 for _ in Team],
            inner_hp=[[float(sc.inner_hp)] * 3 for _ in Team],
            base_hp=[[float(sc.base_tower_hp)] * 3 for _ in Team],
            inhib_hp=[[float(sc.inhib_hp)] * 3 for _ in Team],
            inhib_respawn_tick=[[-1] * 3 for _ in Team],
            nexus_tower_hp=[[float(sc.nexus_tower_hp)] * 2 for _ in Team],
            nexus_tower_respawn_tick=[[-1] * 2 for _ in Team],
            nexus_hp=[float(sc.nexus_hp)] * 2,
        )
        v = cfg.vision
        teams = [TeamState(ward_charges=v.ward_start, ward_next_regen=v.ward_regen,
                           sweep_charges=v.sweep_start, sweep_next_regen=v.sweep_regen)
                 for _ in Team]
        s = GameState(
            tick=0, phase=Phase.MOVE, units=units, lanes=[LaneState() for _ in Lane],
            structures=structures,
            drake=Objective(spawn_tick=cfg.objectives.drake.first_spawn, kind="drake"),
            baron=Objective(spawn_tick=cfg.objectives.pit.grubs_spawn, kind="grubs"),
            camps={q: cfg.jungle.camps[CAMP_KIND[q]].first_spawn for q in CAMPS},
            teams=teams, vision_start=[set(), set()],
            scuttle={f: cfg.objectives.scuttle.first_spawn for f in SCUTTLE_FIELDS},
        )
        self._start_tick(s)
        return s

    # ------------------------------------------------------------- queries
    def deciding_units(self, s: GameState) -> list[int]:
        if s.terminal:
            return []
        if s.phase == Phase.MOVE:
            return [u.uid for u in s.units if u.alive]
        # fight winners that stay in the field may still farm; escaped/retreated units may not
        return [u.uid for u in s.units if u.alive and not u.escaped]

    def legal_actions(self, s: GameState, uid: int) -> list[Command]:
        u = s.units[uid]
        if s.phase == Phase.MOVE:
            return self._legal_moves(s, u)
        return self._legal_farm(s, u)

    def vision(self, s: GameState, team: Team) -> set[Field]:
        seen = {BASE[team]}
        for u in s.units:
            if u.alive and u.team == team:
                seen.add(u.field)
        for f, expiry in s.teams[team].wards.items():
            if s.tick < expiry:
                seen.add(f)
        for (lane, owner, depth), f in TOWER_FIELD.items():
            if owner == team and s.structures.shoots(team, lane, depth):
                seen.add(f)
        if self.cfg.vision.minions:            # minions see: the front (if own minions stand there) and own waves on the way
            for lane in Lane:
                ls = s.lanes[lane]
                if ls.active and (ls.blue if team == Team.BLUE else ls.red) > 0:
                    seen.add(lane_field(lane, ls.pos))
                for pkt in ls.transit[int(team)]:
                    seen.add(lane_field(lane, int(round(pkt[0]))))
        return seen

    def fight_allowed(self, s: GameState, f: Field) -> bool:
        owner = base_owner(f)
        if owner is None:
            return True
        # a base is safe unless an enemy wave stands in it (blue base = pos -2, red base = pos +2)
        enemy_pos = -LANE_DEPTH * owner.sign
        return any(ls.active and ls.pos == enemy_pos for ls in s.lanes)

    def contact_fields(self, s: GameState) -> list[Field]:
        out = []
        for f in Field:
            teams = {u.team for u in s.units if u.alive and u.field == f}
            if len(teams) == 2 and self.fight_allowed(s, f):
                out.append(f)
        return out

    def is_forward(self, s: GameState, u: Unit) -> bool:
        info = TOWER_FIELD_INFO.get(u.field)
        return u.aggressive_last or (info is not None and info[1] != u.team)

    def lane_at_front(self, s: GameState, f: Field) -> Lane | None:
        for lane in Lane:
            if s.front_field(lane) == f:
                return lane
        return None

    # ------------------------------------------------------------- legality
    def _legal_moves(self, s: GameState, u: Unit) -> list[Command]:
        """Every base move (default stance) with every stance."""
        base = self.legal_moves_base(s, u)
        return [m if st == m.stance else replace(m, stance=st) for st in STANCES for m in base]

    def legal_moves_base(self, s: GameState, u: Unit) -> list[MoveCmd]:
        """Legal moves with the default stance; each is legal with any stance (the stance is a separate choice)."""
        ts = s.teams[u.team]
        out: list[MoveCmd] = []
        for dest in self.reachable(s, u.team, u.field, self.budget(u)):
            out.append(MoveCmd(dest))
            if ts.ward_charges > 0 and not is_base(dest):
                out.append(MoveCmd(dest, ward=True))
            if ts.sweep_charges > 0 and not is_base(dest):
                out.append(MoveCmd(dest, sweep=True))
        if u.field != BASE[u.team]:
            out.append(MoveCmd(u.field, hover=True))
        out.extend(MoveCmd(dest, tp=True) for dest in self.tp_targets(s, u))
        return out

    def is_legal(self, s: GameState, uid: int, cmd: Command) -> bool:
        u = s.units[uid]
        if s.phase == Phase.MOVE:
            if not isinstance(cmd, MoveCmd) or cmd.stance not in STANCES:
                return False
            return replace(cmd, stance=MoveCmd.stance) in self.legal_moves_base(s, u)
        return cmd in self._legal_farm(s, u)

    def budget(self, u: Unit) -> int:
        """Movement points of u this tick: base + boots + Homeguards (tick started in the own base)."""
        mc = self.cfg.movement
        pts = mc.points + (mc.boots_points if u.spent >= mc.boots_spent else 0)
        if u.field == BASE[u.team]:
            pts += mc.homeguard_points
        return int(round(pts))

    def _point_dists(self, s: GameState, team: Team, src: Field, avoid: frozenset[Field] = frozenset()
                     ) -> tuple[dict[Field, int], dict[Field, Field]]:
        """Point distances from src respecting can_enter (Dijkstra), and predecessors. can_enter only depends on
        which enemy lanes are open, so results without `avoid` are cached on that (callers must not mutate them)."""
        key = None
        if not avoid:
            key = (team, src, tuple(s.structures.lane_open(team.other, lane) for lane in Lane))
            hit = self._dist_cache.get(key)
            if hit is not None:
                return hit
        dist = {src: 0}
        prev: dict[Field, Field] = {}
        q = [(0, int(src))]
        while q:
            d, fi = heapq.heappop(q)
            f = Field(fi)
            if d > dist[f]:
                continue
            for n, w in self.cost[f].items():
                if n in avoid or not self.can_enter(s, team, f, n):
                    continue
                if d + w < dist.get(n, 1 << 30):
                    dist[n] = d + w
                    prev[n] = f
                    heapq.heappush(q, (d + w, int(n)))
        if key is not None:
            self._dist_cache[key] = (dist, prev)
        return dist, prev

    def reachable(self, s: GameState, team: Team, src: Field, budget: int | None = None) -> list[Field]:
        """Fields within `budget` movement points this tick (respecting can_enter), src first."""
        budget = int(round(self.cfg.movement.points)) if budget is None else budget
        dist, _ = self._point_dists(s, team, src)
        return [src] + sorted(f for f, d in dist.items() if 0 < d <= budget)

    def tp_targets(self, s: GameState, u: Unit) -> list[Field]:
        """Fields u can Teleport to now: own living outer towers (and the lane middle if the own wave
        stands there); from the unleash tick also
        own minions at a lane front and own wards. Adjacent fields are left out (just walk)."""
        tc = self.cfg.teleport
        if not u.champ.tp or not u.alive or s.tick < u.tp_ready:
            return []
        out = {f for (lane, owner, depth), f in TOWER_FIELD.items()
               if owner == u.team and s.structures.shoots(u.team, lane, depth)}
        # TP to the own T1 plus the short walk to an own wave in the lane middle
        for lane in Lane:
            ls = s.lanes[lane]
            own = ls.blue if u.team == Team.BLUE else ls.red
            if ls.active and ls.pos == 0 and own > 0 and s.structures.shoots(u.team, lane, 1):
                out.add(lane_field(lane, 0))
        if s.tick >= tc.unleashed:
            for lane in Lane:
                ls = s.lanes[lane]
                own = ls.blue if u.team == Team.BLUE else ls.red
                if ls.active and own > 0 and not is_base(lane_field(lane, ls.pos)):
                    out.add(lane_field(lane, ls.pos))
            out.update(f for f in s.teams[u.team].wards if not is_base(f))
        return sorted(f for f in out if self.pdist[u.field][f] > self.budget(u))

    def can_enter(self, s: GameState, team: Team, src: Field, dest: Field) -> bool:
        """Movement restrictions around enemy structures (v3.4).

        - Enemy base: only from the enemy T3 field of a lane whose T1, T2 and T3 are down.
        Enemy tower fields are open (v5); a living tower shoots champions there without minion cover.
        """
        if dest == src:
            return True
        enemy = team.other
        if dest == BASE[enemy]:
            info = TOWER_FIELD_INFO.get(src)
            return info is not None and info[1] == enemy and info[2] == 3 and s.structures.lane_open(enemy, info[0])
        return True

    def tower_danger(self, s: GameState, team: Team) -> set[Field]:
        """Enemy tower fields with a living tower where `team` has no minions (the tower would shoot)."""
        enemy = team.other
        out = set()
        for (lane, owner, depth), f in TOWER_FIELD.items():
            if owner != enemy or not s.structures.shoots(enemy, lane, depth):
                continue
            ls = s.lanes[lane]
            own = ls.blue if team == Team.BLUE else ls.red
            if not (ls.active and lane_field(lane, ls.pos) == f and own > 0):
                out.add(f)
        return out

    def path(self, s: GameState, team: Team, src: Field, target: Field,
             avoid: set[Field] | None = None) -> list[Field]:
        """Shortest point path src -> target (without src) respecting can_enter; [] if unreachable or
        already there. Fields in `avoid` (except the target) are only used if there is no other way."""
        if src == target:
            return []
        for av in ([frozenset(avoid - {target} - {src})] if avoid else []) + [frozenset()]:
            _, prev = self._point_dists(s, team, src, av)
            if target in prev:
                out = [target]
                while prev[out[-1]] != src:
                    out.append(prev[out[-1]])
                return out[::-1]
        return []

    def next_dest(self, s: GameState, team: Team, src: Field, target: Field,
                  avoid: set[Field] | None = None, budget: int | None = None) -> Field:
        """Where a unit walking towards target ends this tick (as far as its points reach)."""
        budget = int(round(self.cfg.movement.points)) if budget is None else budget
        cur, used = src, 0
        for f in self.path(s, team, src, target, avoid):
            used += self.cost[cur][f]
            if used > budget:
                break
            cur = f
        return cur

    def next_step(self, s: GameState, team: Team, src: Field, target: Field,
                  avoid: set[Field] | None = None) -> Field:
        """First field of the shortest point path (src if unreachable)."""
        p = self.path(s, team, src, target, avoid)
        return p[0] if p else src

    def retreat_field(self, f: Field, team: Team) -> Field:
        """Neighbour of f closest (in points) to the own base: where a fleeing unit falls back to."""
        base = BASE[team]
        if f == base:
            return f
        return min(NEIGHBORS[f], key=lambda n: (self.pdist[n][base], int(n)))

    def _legal_farm(self, s: GameState, u: Unit) -> list[Command]:
        out: list[Command] = [FarmCmd.NO_FARM]
        if u.hover_tick == s.tick and not u.fought:
            return out                                   # hovered for a collapse: no time to farm
        if u.field != BASE[u.team] and u.field not in self.vision(s, u.team.other):
            out.append(FarmCmd.LURK)
        lane = self.lane_at_front(s, u.field)
        if lane is not None:
            out.append(FarmCmd.FARM)
            if u.stance >= self.cfg.stance.push_min:      # pushing uses abilities: not from a safe stance
                out.append(FarmCmd.PUSH)
        elif u.field in CAMP_OWNER and self._camps_up(s, u.field):
            out.append(FarmCmd.FARM)
        elif u.field in s.scuttle and s.tick >= s.scuttle[u.field]:
            out.append(FarmCmd.FARM)                     # scuttle crab
        if self._structure_target(s, u) is not None:
            out.append(FarmCmd.HIT_STRUCTURE)
        if (u.field == Field.DRAKE and s.drake.alive) or (u.field == Field.BARON and s.baron.alive):
            out.append(FarmCmd.HIT_OBJECTIVE)
        if u.field != BASE[u.team]:
            out.append(FarmCmd.RECALL)
        return out

    def _camps_up(self, s: GameState, q: Field) -> bool:
        return s.tick >= s.camps[q]

    def _structure_target(self, s: GameState, u: Unit) -> tuple[str, Lane, Team] | None:
        """(kind, lane, owner) of the enemy structure u can hit from its field, or None.

        No minions needed (v5): without minion cover the champion deals less and the tower shoots it.
        In the enemy base the lane is the one where the own wave stands (most minions), else the one
        whose next structure is weakest."""
        enemy = u.team.other
        st = s.structures
        info = TOWER_FIELD_INFO.get(u.field)
        if info is not None and info[1] == enemy:
            lane, _, depth = info
            kind = st.tower_at(enemy, lane, depth)
            return (kind, lane, enemy) if kind is not None and st.exposed(enemy, lane, depth) else None
        if u.field != BASE[enemy]:
            return None
        kind = st.base_target(enemy)
        open_lanes = [ln for ln in Lane if st.lane_open(enemy, ln)]
        if kind is None or not open_lanes:
            return None

        def key(ln: Lane) -> tuple:
            ls = s.lanes[ln]
            own = (ls.blue if u.team == Team.BLUE else ls.red) if ls.active and lane_field(ln, ls.pos) == u.field else 0
            return (-own, int(ln))
        return (kind, min(open_lanes, key=key), enemy)

    # ------------------------------------------------------------- apply
    def apply(self, s: GameState, cmds: dict[int, Command], rng: random.Random) -> None:
        if s.terminal:
            raise ValueError("game is over")
        need = self.deciding_units(s)
        missing = [uid for uid in need if uid not in cmds]
        if missing:
            raise ValueError(f"missing commands for units {missing}")
        for uid in need:
            if not self.is_legal(s, uid, cmds[uid]):
                raise ValueError(f"illegal command {cmds[uid]!r} for {_name(s.units[uid])} in phase {s.phase.name}")
        mine = {uid: cmds[uid] for uid in need}
        if s.phase == Phase.MOVE:
            self._apply_move(s, mine, rng)
        else:
            self._apply_farm(s, mine, rng)

    # ---- phase 1 (moves + stances, then every contact resolves)
    def _apply_move(self, s: GameState, cmds: dict[int, Command], rng: random.Random) -> None:
        cfg = self.cfg
        for uid, cmd in cmds.items():
            assert isinstance(cmd, MoveCmd)
            u = s.units[uid]
            u.stance = cmd.stance
            if cmd.tp:
                tc = cfg.teleport
                cd = tc.unleashed_cooldown if s.tick >= tc.unleashed else tc.cooldown
                u.tp_ready = s.tick + cd
                u.start_field = cmd.dest        # the channel is visible: no fog surprise on arrival
                s.events.append(f"{_name(u)} teleportiert nach {FIELD_LABEL[cmd.dest]}")
            if cmd.dest != u.field:
                u.field = cmd.dest
            if cmd.hover:
                u.hover_tick = s.tick
        for uid, cmd in sorted(cmds.items()):
            u = s.units[uid]
            ts = s.teams[u.team]
            if cmd.ward and ts.ward_charges > 0:
                ts.ward_charges -= 1
                ts.wards[cmd.dest] = s.tick + cfg.vision.ward_duration
                s.events.append(f"{_name(u)} wardet {FIELD_LABEL[cmd.dest]}")
            if cmd.sweep and ts.sweep_charges > 0:
                ts.sweep_charges -= 1
                enemy = s.teams[u.team.other]
                if cmd.dest in enemy.wards:
                    del enemy.wards[cmd.dest]
                    s.events.append(f"{_name(u)} sweept {FIELD_LABEL[cmd.dest]} und entfernt einen Ward")
        for f in self.contact_fields(s):
            self._resolve_contact(s, f, rng)
        s.phase = Phase.FARM

    def _use_flash(self, s: GameState, u: Unit, why: str) -> None:
        u.flash_ready = s.tick + self.cfg.flash.cooldown
        s.events.append(f"{FIELD_LABEL[u.field]}: {_name(u)} flasht ({why})")

    def stance_level(self, u: Unit) -> float:
        """Effective aggression of a unit (v7): its stance, shifted by its engage value."""
        return u.stance + self.cfg.stance.eng_shift * (u.champ.eng - 3)

    def _resolve_contact(self, s: GameState, f: Field, rng: random.Random) -> None:
        """Both teams ended their move in f (v7): the stances decide whether a fight breaks out; the more
        aggressive side is the aggressor, its safe/careful targets may slip away (Flash automatic). No fight:
        poke champions chip damage."""
        cfg = self.cfg
        sc = cfg.stance
        side = {t: list(s.units_in(f, t)) for t in Team}
        lv = {t: max(self.stance_level(u) for u in side[t]) for t in Team}
        # ambush: a lurker waited here unseen and the other side walked into it -> always a fight
        att: Team | None = None
        ambush = False
        lurkers: list[Unit] = []
        for t in Team:
            lk = [a for a in side[t] if a.lurk_tick == s.tick - 1 and a.start_field == f]
            walked_in = [d for d in side[t.other] if d.start_field != f]
            if lk and walked_in and f not in s.vision_start[t.other]:
                att, ambush, lurkers = t, True, lk
                s.events.append(f"{FIELD_LABEL[f]}: Hinterhalt! {', '.join(_name(a) for a in lk)} lauerte im Busch")
                break
        if not ambush:
            gap = lv[Team.BLUE] - lv[Team.RED]
            att = Team.BLUE if gap >= sc.aggressor_gap else Team.RED if -gap >= sc.aggressor_gap else None
            p = rules.fight_chance(lv[Team.BLUE], lv[Team.RED], cfg)
            if att is None and max(lv.values()) < sc.mutual_min:
                p = 0.0                              # nobody presses: no fight, only poke (Raphi, v7)
            if rng.random() >= p:
                self._poke(s, f, side, rng)
                return
            s.events.append(f"{FIELD_LABEL[f]}: Haltung Blau {lv[Team.BLUE]:.1f} / Rot {lv[Team.RED]:.1f}, "
                            f"Fight bricht aus ({p:.0%})")
        if att is None:
            self._fight(s, f, side[Team.BLUE], side[Team.RED], None, False, rng)
            return
        dfn = att.other
        attackers = side[att]
        seen_all = not ambush and all(a.start_field == f or a.start_field in s.vision_start[dfn] for a in attackers)
        max_eng = max(a.champ.eng for a in attackers)
        info = TOWER_FIELD_INFO.get(f)
        own_tower = info is not None and info[1] == dfn and s.structures.shoots(dfn, info[0], info[2])
        att_flash = [a for a in attackers if s.tick >= a.flash_ready]
        p_att = self._side_power(s, attackers, "du")
        lethal = rules.lethality([rules.level(u.xp_earned, cfg) for u in attackers + side[dfn]], cfg)
        mean_lv = sum(rules.level(u.xp_earned, cfg) for u in attackers + side[dfn]) / len(attackers + side[dfn])
        ll = cfg.escape.low_level
        pts = list(ll) + [0.0]                          # bonus at L1, L2, ..., then 0; linear in between
        k = min(max(mean_lv - 1.0, 0.0), len(pts) - 1.0)
        i = min(int(k), len(pts) - 2)
        low_lv = pts[i] + (pts[i + 1] - pts[i]) * (k - i)
        stay: list[Unit] = []
        # CC of the aggressors (Raphi 2026-12-21): a team without CC hardly catches anyone
        cc_load = sum((a.champ.cc - 1) / 4.0 for a in attackers) / len(side[dfn])
        cc_shift = cc_escape_shift(cc_load, cfg)
        for d in side[dfn]:
            if d.stance > CAREFUL:
                stay.append(d)                       # bold / all-in defenders take the fight
                continue
            shift = (sc.escape_bonus[d.stance] + self._red_slow(s, attackers) + self._terrain_escape(s, f, dfn)
                     + self._direction_escape(f, d, attackers) + low_lv - cc_shift)
            if ambush and d.start_field != f:
                shift -= cfg.lurk.escape_malus
            ok, used_d, used_a = self._escape_roll(s, d, max_eng, own_tower, seen_all, shift, bool(att_flash), rng)
            if used_a:
                self._use_flash(s, att_flash.pop(0), "hinterher")
            if used_d:
                self._use_flash(s, d, "weg")
            if not ok:
                stay.append(d)
                continue
            # slipping away still costs HP (the aggressor got hits in), never lethal
            ratio = min(2.0, max(0.5, p_att / max(1e-9, self._side_power(s, [d], "du"))))
            d.hp = max(min(d.hp, 0.1), d.hp - sc.escape_hp * ratio * lethal)
            d.hit_tick = s.tick
            s.events.append(f"{FIELD_LABEL[f]}: {_name(d)} entkommt -> {d.hp / cfg.power.max_hp:.0%} HP")
            if cfg.escape.stay_in_field:
                d.disengaged = True
            else:
                d.escaped = True
                d.field = self.retreat_field(f, dfn)
        if stay:
            blue, red = (attackers, stay) if att == Team.BLUE else (stay, attackers)
            bonus = {a.uid: cfg.lurk.dmg_bonus for a in lurkers} if ambush else None
            self._fight(s, f, blue, red, att, not seen_all, rng, bonus)

    def _escape_roll(self, s: GameState, d: Unit, max_eng: int, own_tower: bool, seen: bool, shift: float,
                     att_flash: bool, rng: random.Random) -> tuple[bool, bool, bool]:
        """Pre-fight escape of a defender with automatic Flash: (escaped, defender flashed, aggressor flashed).
        A Flash is only used when it changes the outcome; both flashing cancel out."""
        cfg = self.cfg
        per = cfg.time.tick_seconds / cfg.escape.per_seconds

        def p(extra: float) -> float:
            return rules.escape_prob(d.champ.dis, max_eng, own_tower, not self.is_forward(s, d), seen, cfg,
                                     shift + extra) ** per

        d_flash = s.tick >= d.flash_ready
        eb, ab = cfg.flash.escape_bonus, cfg.flash.engage_bonus
        r = rng.random()
        if r < p(-ab):
            return True, False, False                # gets away even against a Flash
        if r < p(0.0):                               # gets away unless the aggressor flashes after it
            if not att_flash:
                return True, False, False
            return (True, True, True) if d_flash else (False, False, True)
        if r < p(eb):                                # caught unless it flashes away
            if not d_flash:
                return False, False, False
            return (False, True, True) if att_flash else (True, True, False)
        return False, False, False

    def _poke(self, s: GameState, f: Field, side: dict[Team, list[Unit]], rng: random.Random) -> None:
        """No fight although both teams are in f: poke champions chip a random enemy (skillshots: random)."""
        sc = self.cfg.stance
        for t in Team:
            targets = [e for e in side[t.other] if e.alive]
            for u in side[t]:
                if u.champ.poke <= 1 or not targets:
                    continue
                dmg = sc.poke_dmg * (u.champ.poke - 1) / 4 * rng.uniform(0.0, 2.0)
                tgt = rng.choice(targets)
                dmg /= 1.0 + self.cfg.comp.sus_poke * (tgt.champ.sus - 1) / 4
                if dmg < 1e-3 or tgt.hp <= sc.poke_floor:
                    continue
                tgt.hp = max(sc.poke_floor, tgt.hp - dmg)
                tgt.hit_tick = s.tick
                s.events.append(f"{FIELD_LABEL[f]}: {_name(u)} pokt {_name(tgt)} -> {tgt.hp / self.cfg.power.max_hp:.0%} HP")

    def ap_share(self, s: GameState, team: Team) -> float:
        """Power-weighted AP share of a team's damage, over all 5 champions (dead ones too)."""
        cfg = self.cfg
        w = [(rules.unit_power(u.champ, "tf", self.fight_spent(s, u), cfg.power.max_hp, 1.0, cfg,
                               rules.level(u.xp_earned, cfg)), u.champ.ap) for u in s.units if u.team == team]
        tot = sum(x for x, _ in w)
        return sum(x * a for x, a in w) / tot if tot > 0 else 0.5

    def mix_mult(self, s: GameState, team: Team) -> float:
        """Fight damage factor of a one-sided AD/AP team (enemies stack the matching resistance), ramping in."""
        c = self.cfg.comp
        ramp = min(1.0, max(0.0, (s.tick - c.mix_from) / max(1, c.mix_full - c.mix_from)))
        if ramp <= 0:
            return 1.0
        off = max(0.0, abs(self.ap_share(s, team) - 0.5) - c.mix_free) / (0.5 - c.mix_free)
        return 1.0 - c.mix_max * min(1.0, off) * ramp

    def fight_spent(self, s: GameState, u: Unit) -> float:
        """Item gold that counts in fights: items plus the Hand of Baron's flat fight gold while active."""
        return u.spent + (s.teams[u.team].baron_gold if s.baron_active(u.team) else 0.0)

    def baron_buff_gold(self, tick: int) -> float:
        bc = self.cfg.objectives.baron
        x = (tick - bc.buff_gold_from) / max(1, bc.buff_gold_full - bc.buff_gold_from)
        return bc.buff_gold_min + (bc.buff_gold_max - bc.buff_gold_min) * min(1.0, max(0.0, x))

    def _side_power(self, s: GameState, units: list[Unit], stat: str) -> float:
        cfg = self.cfg
        total = 0.0
        for u in units:
            ts = s.teams[u.team]
            total += rules.unit_power(u.champ, stat, self.fight_spent(s, u), u.hp,
                                      rules.team_bonus(ts.drakes, ts.soul, cfg), cfg,
                                      rules.level(u.xp_earned, cfg)) * self._fatigue(s, u) * self._blue(s, u)
        return total

    def _blue(self, s: GameState, u: Unit) -> float:
        return 1.0 + self.cfg.jungle.blue_power if s.tick < u.blue_until else 1.0

    def _red_slow(self, s: GameState, units: list[Unit]) -> float:
        """Escape logit shift for the enemies of `units` (red buff slow)."""
        return -self.cfg.jungle.red_escape if any(s.tick < u.red_until for u in units) else 0.0

    def engage_direction(self, f: Field, d: Unit, attackers: list[Unit]) -> str:
        """'behind' if an aggressor walked in from a field closer to the defender's base, 'side' if one came into a
        lane field out of jungle/river, 'front' otherwise (aggressors already standing in f count as front)."""
        base = BASE[d.team]
        here = self.pdist[f][base]
        lane_fields = self._lane_field_set
        kind = "front"
        for a in attackers:
            o = a.start_field
            if o is None or o == f:
                continue
            if self.pdist[o][base] < here:
                return "behind"
            if f in lane_fields and o not in lane_fields:
                kind = "side"
        return kind

    def _direction_escape(self, f: Field, d: Unit, attackers: list[Unit]) -> float:
        e = self.cfg.escape
        kind = self.engage_direction(f, d, attackers)
        if kind == "behind":
            return -e.cut_off
        if kind == "side":
            return -e.side
        return e.front[d.stance] if d.stance < len(e.front) else 0.0

    def _terrain_escape(self, s: GameState, f: Field, team: Team) -> float:
        """Escape logit shift from the terrain: corridors are hard to leave, so is a pit after hitting its objective."""
        fc = self.cfg.fight
        kind = TERRAIN[f]
        if kind == "corridor":
            return -fc.corridor_escape
        ts = s.teams[team]
        if kind == "pit" and ts.last_obj_field == f and ts.last_obj_tick == s.tick - 1:
            return -fc.pit_escape
        return 0.0

    def _fatigue(self, s: GameState, u: Unit) -> float:
        return 1.0 - self.cfg.stance.push_fatigue if u.pushed_tick == s.tick - 1 else 1.0

    def _lane_v(self, s: GameState, f: Field) -> float | None:
        lane = self.lane_at_front(s, f)
        if lane is None:
            return None
        ls = s.lanes[lane]
        return rules.minion_v(ls.blue, ls.red, self.cfg)

    def _fight(self, s: GameState, f: Field, blue: list[Unit], red: list[Unit],
               engager: Team | None, surprise: bool, rng: random.Random,
               bonus: dict[int, float] | None = None) -> None:
        cfg = self.cfg
        # units hovering next door collapse in from round 2
        teams_in = {u.team for u in blue + red}
        collapsers = [u for u in s.units
                      if u.alive and u.hover_tick == s.tick and not u.fought and u.team in teams_in
                      and u.field != f and self.pdist[u.field][f] <= cfg.movement.collapse_points
                      and u.field not in self.contact_fields(s)
                      and self.can_enter(s, u.team, u.field, f)]
        blue = blue + [u for u in collapsers if u.team == Team.BLUE]
        red = red + [u for u in collapsers if u.team == Team.RED]
        stat = "du" if max(len(blue), len(red)) <= cfg.power.duel_max_side else "tf"
        mix = {t: self.mix_mult(s, t) for t in Team}
        fighters = {}
        for u in blue + red:
            ts = s.teams[u.team]
            power = rules.unit_power(u.champ, stat, self.fight_spent(s, u), cfg.power.max_hp,
                                     rules.team_bonus(ts.drakes, ts.soul, cfg), cfg,
                                     rules.level(u.xp_earned, cfg)) * self._blue(s, u)
            mult = cfg.objectives.drake.elder_dmg_mult if s.elder_active(u.team) else 1.0
            mult *= self._fatigue(s, u) * (1.0 + (bonus or {}).get(u.uid, 0.0)) * mix[u.team]
            if s.tick < u.red_until and len(blue) + len(red) <= cfg.jungle.red_small_fight:
                mult *= 1.0 + cfg.jungle.red_dmg
            join = 2 if u in collapsers else 1
            fighters[u.uid] = Fighter(uid=u.uid, team=u.team, name=_name(u), power=power, hp=float(u.hp), stance=u.stance,
                                      dur=u.champ.dur, reach=u.champ.reach, var=u.champ.var,
                                      cc=u.champ.cc, ccv=u.champ.ccv, ench=u.champ.ench,
                                      burst=u.champ.burst, mob=(u.champ.reach + u.champ.dis) / 2,
                                      rng_=u.champ.range, stat=(u.champ.du + u.champ.dur) / 2,
                                      dis=u.champ.dis, eng=u.champ.eng, forward=self.is_forward(s, u),
                                      dmg_mult=mult, join_round=join,
                                      join_surprise=join > 1 and u.field not in s.vision_start[u.team.other])
        info = TOWER_FIELD_INFO.get(f)
        tower = info[1] if info is not None and s.structures.shoots(info[1], info[0], info[2]) else None
        lane = self.lane_at_front(s, f)
        minion_adv = s.lanes[lane].blue - s.lanes[lane].red if lane is not None else 0
        slow = (self._red_slow(s, red) + self._terrain_escape(s, f, Team.BLUE),
                self._red_slow(s, blue) + self._terrain_escape(s, f, Team.RED))
        bo = base_owner(f)
        base_towers = s.structures.base_defenders(bo) if bo is not None else 2
        lethal = rules.lethality([rules.level(u.xp_earned, cfg) for u in blue + red], cfg)
        owner = tower if tower is not None else bo
        tower_hp = None if owner is None else rules.tower_fight_hp(
            [rules.level(u.xp_earned, cfg) for u in (red if owner == Team.BLUE else blue)], cfg)
        # v7: the aggressor walks into the enemy minions in the field and gets shot by them
        aggro = 0.0
        if engager is not None and lane is not None:
            ls = s.lanes[lane]
            enemy_minions = ls.red if engager == Team.BLUE else ls.blue
            aggro = (cfg.stance.minion_aggro * rules.minion_k(s.tick, cfg)
                     * min(enemy_minions / cfg.fight.minion_ref, cfg.fight.minion_v_cap))
        ctx = FightContext(tick=s.tick, tower=tower, base=bo, base_towers=base_towers, minion_adv=minion_adv,
                           engager=engager, surprise=surprise, escape_shift=slow,
                           engage_mult=cfg.fight.corridor_engage if TERRAIN[f] == "corridor" else 1.0,
                           lethality=lethal, minion_aggro=aggro,
                           aggressor_escape=cfg.stance.aggressor_escape if engager is not None else 0.0,
                           tower_hp=tower_hp)
        res = resolve_fight([fighters[u.uid] for u in blue], [fighters[u.uid] for u in red], ctx, cfg, rng)
        names = lambda us: ", ".join(_name(u) for u in us)  # noqa: E731
        win = {Team.BLUE: "Blau vorne", Team.RED: "Rot vorne", None: "ausgeglichen"}[res.winner]
        s.events.append(f"{FIELD_LABEL[f]}: Fight {names(blue)} gegen {names(red)}, "
                        f"{res.rounds} Runde(n), {win}")
        s.events.extend(f"{FIELD_LABEL[f]}: {line}" for line in res.log)
        joined = set(res.joined)
        for u in collapsers:
            if u.uid in joined:
                u.field = f
        blue = [u for u in blue if u not in collapsers or u.uid in joined]
        red = [u for u in red if u not in collapsers or u.uid in joined]
        for u in blue + red:
            u.fought = True
            if res.hp[u.uid] < u.hp - 1e-9:
                u.hit_tick = s.tick
            u.hp = res.hp[u.uid]
        # deaths and kill gold
        for team_units, enemy_units in ((blue, red), (red, blue)):
            dead = [u for u in team_units if u.hp <= 0]
            value = {d.uid: self.kill_value(d) for d in dead}
            for d in dead:
                self._kill(s, d)
            survivors = [e for e in enemy_units if e.hp > 0]
            if dead and survivors:
                # the kill goes to one survivor (weighted by power), the other survivors assist
                fc = cfg.fight
                weights = [rules.gold_mult(rules.power_gold(e.spent, rules.level(e.xp_earned, cfg), cfg), e.champ.ga, cfg)
                           * (e.champ.tf + e.champ.du) for e in survivors]
                for d in dead:
                    killer = rng.choices(survivors, weights=weights)[0]
                    assists = [e for e in survivors if e is not killer]
                    gold = value[d.uid] + (0.0 if s.first_blood else fc.first_blood_bonus)
                    killer.streak += 1
                    killer.death_streak = 0
                    fb = "" if s.first_blood else " (First Blood)"
                    s.first_blood = True
                    # XP: League pool by victim level (shared pool when assisted), split equally, each receiver's
                    # share adjusted by its own level difference to the victim
                    vlv = rules.level(d.xp_earned, cfg)
                    takers = [killer] + assists
                    xp = {e.uid: rules.kill_xp(vlv, rules.level(e.xp_earned, cfg), bool(assists), cfg) / len(takers)
                          for e in takers}
                    killer.kills += 1
                    self._give(killer, gold, xp[killer.uid])
                    if assists:
                        early = fc.assist_early + (1 - fc.assist_early) * min(1.0, s.tick / max(1, fc.assist_full))
                        pool = min(fc.assist_share * gold, fc.assist_share * rules.kill_gold_base(vlv, cfg)) * early
                    for e in assists:
                        e.assists += 1
                        self._give(e, pool / len(assists), xp[e.uid])
                    s.events.append(f"{FIELD_LABEL[f]}: {_name(killer)} tötet {_name(d)}{fb}, "
                                    f"{gold:.0f} Gold" + (f", Assist {', '.join(_name(e) for e in assists)}" if assists else ""))
        # escaped units and the losing side's survivors fall back one field
        for u in blue + red:
            if u.alive and (u.uid in res.escaped or (res.winner is not None and u.team != res.winner)):
                u.field = self.retreat_field(f, u.team)
                u.escaped = True

    def _kill(self, s: GameState, u: Unit) -> None:
        u.alive = False
        u.hp = 0
        u.deaths += 1
        u.death_streak += 1
        if u.streak >= 3:
            s.events.append(f"Shutdown: {_name(u)} hatte {u.streak} Kills in Folge")
        u.streak = 0
        u.respawn_tick = s.tick + 1 + rules.respawn_ticks(s.tick, self.cfg)
        # buffs go to an enemy there (the strongest one, standing in for the killer)
        takers = s.units_in(u.field, u.team.other)
        if takers and (s.tick < u.red_until or s.tick < u.blue_until):
            taker = max(takers, key=lambda e: (e.spent, -e.uid))
            for attr in ("red_until", "blue_until"):
                if s.tick < getattr(u, attr):
                    setattr(taker, attr, max(getattr(taker, attr), getattr(u, attr)))
                    s.events.append(f"{_name(taker)} übernimmt {'Red' if attr == 'red_until' else 'Blue'} Buff")
        u.red_until = u.blue_until = -1
        u.field = BASE[u.team]
        s.events.append(f"{_name(u)} stirbt, respawnt in Tick {u.respawn_tick}")

    # ---- phase 3
    def _apply_farm(self, s: GameState, cmds: dict[int, Command], rng: random.Random) -> None:
        cfg = self.cfg
        act = {uid: c for uid, c in cmds.items()}
        actors = [s.units[uid] for uid in act]

        # jungle camps: a clear takes camp.clear FARM ticks in a row (1 from fast_clear_level), a second own
        # unit there (leash) saves one; enemies farming the same camp stall it, nobody farming resets it
        jc = cfg.jungle
        for q in CAMPS:
            farmers = [u for u in actors if u.field == q and act[u.uid] == FarmCmd.FARM and u.alive]
            if not farmers or not self._camps_up(s, q):
                s.camp_progress.pop(q, None)
                continue
            # both teams farming: the team that already cleared on it keeps clearing (else a coin flip); the
            # other team's Smite can steal it on the last tick (smite battle, like objectives)
            rivals: list[Unit] = []
            if len({u.team for u in farmers}) > 1:
                prog0 = s.camp_progress.get(q)
                team = Team(prog0[0]) if prog0 else (Team.BLUE if rng.random() < 0.5 else Team.RED)
                rivals = [u for u in farmers if u.team != team]
                farmers = [u for u in farmers if u.team == team]
            team = farmers[0].team
            kind = CAMP_KIND[q]
            camp = jc.camps[kind]
            lv = max(rules.level(u.xp_earned, cfg) for u in farmers)
            need = 1 if lv >= jc.fast_clear_level else camp.clear
            if len(farmers) >= 2:
                need = max(1, need - 1)
            prog = s.camp_progress.get(q)
            done = (prog[1] if prog and prog[0] == team else 0) + 1
            if done < need:
                s.camp_progress[q] = [int(team), done]
                s.events.append(f"{', '.join(_name(u) for u in farmers)} clearen {FIELD_LABEL[q]} ({done}/{need})")
                continue
            s.camp_progress.pop(q, None)
            smiters = [u for u in farmers if u.champ.smite]
            rival_smite = [u for u in rivals if u.champ.smite]
            if rival_smite:
                p = cfg.objectives.smite_duel if smiters else cfg.objectives.steal_prob
                if rng.random() < p:
                    s.events.append(f"{FIELD_LABEL[q]}: Smite-Steal durch {', '.join(_name(u) for u in rival_smite)} ({p:.0%})")
                    farmers, smiters = rivals, rival_smite
            takers, factor = (smiters, 1.0) if smiters else (farmers, jc.non_smite_factor)
            for u in takers:
                self._give(u, camp.gold * factor / len(takers), camp.xp * factor / len(takers))
                u.cs += camp.cs / len(takers)
            s.camps[q] = s.tick + camp.respawn
            extra = ""
            if kind in ("redbuff", "bluebuff"):
                holder = max(takers, key=lambda u: (u.champ.smite, u.spent, -u.uid))
                setattr(holder, "red_until" if kind == "redbuff" else "blue_until", s.tick + 1 + jc.buff)
                extra = f", {'Red' if kind == 'redbuff' else 'Blue'} Buff an {_name(holder)}"
            s.events.append(f"{', '.join(_name(u) for u in farmers)} farmt {FIELD_LABEL[q]}{extra}")

        # scuttle crabs: gold/XP plus vision of that river field
        sc = cfg.objectives.scuttle
        for f, up in list(s.scuttle.items()):
            farmers = [u for u in actors if u.field == f and act[u.uid] == FarmCmd.FARM]
            if farmers and s.tick >= up and len({u.team for u in farmers}) > 1:
                # both teams on the crab: a team with Smite there beats one without, else a 50 % smite duel
                sm = {t: any(u.champ.smite for u in farmers if u.team == t) for t in Team}
                win = (Team.BLUE if sm[Team.BLUE] else Team.RED) if sm[Team.BLUE] != sm[Team.RED] \
                    else (Team.BLUE if rng.random() < 0.5 else Team.RED)
                s.events.append(f"{FIELD_LABEL[f]}: Smite-Battle um die Krabbe, {'Blau' if win == Team.BLUE else 'Rot'} gewinnt")
                farmers = [u for u in farmers if u.team == win]
            if farmers and s.tick >= up:
                factor = 1.0 if any(u.champ.smite for u in farmers) else cfg.jungle.non_smite_factor
                for u in farmers:
                    self._give(u, sc.gold * factor / len(farmers), sc.xp * factor / len(farmers))
                    u.cs += 1.0 / len(farmers)
                s.scuttle[f] = s.tick + sc.respawn
                team = farmers[0].team
                s.teams[team].wards[f] = s.tick + sc.vision
                s.events.append(f"{', '.join(_name(u) for u in farmers)} holt die Krabbe ({FIELD_LABEL[f]}, Sicht)")

        # objectives
        for f, obj in ((Field.DRAKE, s.drake), (Field.BARON, s.baron)):
            hitters = [u for u in actors if u.field == f and act[u.uid] == FarmCmd.HIT_OBJECTIVE]
            if not obj.alive:
                continue
            if not hitters:
                # Raphi 12-18: left alone, it leashes and resets (no chipping Baron down over several visits)
                obj.max_hp = self._obj_max_hp(s, obj)
                obj.hp = obj.max_hp
                continue
            dmg = {t: 0.0 for t in Team}
            for u in hitters:
                dmg[u.team] += self._obj_hit(u)
                s.teams[u.team].last_obj_tick = s.tick
                s.teams[u.team].last_obj_field = f
            # the objective fights back: its damage per tick is split among the hitters (never lethal)
            back = self._objective_attack(obj.kind) / len(hitters)
            for u in hitters:
                u.hp = max(0.1, u.hp - back)
                u.hit_tick = s.tick  # counts as damage taken (no sustain regen this tick)
            obj.hp -= dmg[Team.BLUE] + dmg[Team.RED]
            if obj.hp <= 0:
                # last hit: random, weighted by damage share; then an enemy Smite in the field can steal it
                p_blue = dmg[Team.BLUE] / (dmg[Team.BLUE] + dmg[Team.RED])
                killer = Team.BLUE if rng.random() < p_blue else Team.RED
                smite = {t: any(u.champ.smite for u in s.units_in(f, t)) for t in Team}
                if smite[killer.other]:
                    p = cfg.objectives.smite_duel if smite[killer] else cfg.objectives.steal_prob
                    if rng.random() < p:
                        killer = killer.other
                        s.events.append(f"{FIELD_LABEL[f]}: Smite-Steal durch {'Blau' if killer == Team.BLUE else 'Rot'} ({p:.0%})")
                self._take_objective(s, f, killer)
            else:
                s.events.append(f"{FIELD_LABEL[f]}: {obj.hp:.2f} HP übrig")

        # lanes (champion structure hits are resolved inside, after minions arrived and were cleared)
        cover: dict[tuple[Field, Team], float] = {}
        hit_done: set[int] = set()
        for lane in Lane:
            got = self._resolve_lane(s, lane, act, hit_done)
            if s.terminal:
                return
            if got is not None:
                cover[(got[0], got[1])] = got[2]
        # champions hitting a structure without own minions there: reduced damage, the tower shoots them
        for u in actors:
            if act[u.uid] != FarmCmd.HIT_STRUCTURE or u.uid in hit_done or not u.alive:
                continue
            target = self._structure_target(s, u)
            if target is None:
                continue
            ats = s.teams[u.team]
            same = [x for x in actors if act[x.uid] == FarmCmd.HIT_STRUCTURE and x.uid not in hit_done
                    and x.alive and x.team == u.team and self._structure_target(s, x) == target]
            dmg = (self.champ_structure_damage(same, [u]) * cfg.structures.tank_hit_factor
                   * (1.0 + cfg.objectives.pit.grub_structure_bonus * ats.grubs)
                   * (cfg.objectives.baron.structure_mult if s.baron_active(u.team) else 1))
            who = f"{_name(u)} (ohne Minions)"
            if ats.herald:
                ats.herald = False
                dmg += cfg.objectives.pit.herald_damage
                who += " + Herald"
            self._damage_structure(s, target[0], target[1], target[2], dmg, who)
            if s.terminal:
                return

        # towers shoot first: a recall only completes if the unit took no damage at all this tick (tower, poke,
        # escape chip or fight) - damage interrupts the channel (Raphi)
        self._tower_aggro(s, cover)
        for u in actors:
            if act[u.uid] == FarmCmd.RECALL and u.alive:
                if u.hit_tick == s.tick:
                    s.events.append(f"{FIELD_LABEL[u.field]}: Recall von {_name(u)} unterbrochen (Schaden)")
                else:
                    u.field = BASE[u.team]
                    s.events.append(f"{_name(u)} recallt")

        # "vorne" for the next tick: pushed this tick or positioned bold / all-in
        for u in s.units:
            u.aggressive_last = act.get(u.uid) == FarmCmd.PUSH or u.stance >= BOLD
            if act.get(u.uid) == FarmCmd.PUSH:
                u.pushed_tick = s.tick
            if act.get(u.uid) == FarmCmd.LURK and u.alive and u.field not in self.vision(s, u.team.other):
                u.lurk_tick = s.tick

        self._end_tick(s)

    def _give(self, u: Unit, gold: float, xp: float) -> None:
        u.unspent += gold
        u.earned += gold + xp
        u.xp_earned += xp

    def _walk_waves(self, s: GameState, lane: Lane) -> list[tuple[int, float]]:
        """Spawn this tick's waves at the own base, walk all waves along the lane with the movement
        points of a tick and return per team (minion units, gold value) that reach the front now."""
        lc = self.cfg.lanes
        ls = s.lanes[lane]
        costs = self.lane_cost[lane]
        arrive: list[tuple[int, float]] = []
        for t in Team:
            sg = t.sign
            packets = ls.transit[t]
            for w in self.spawns.get(s.tick, []):
                if s.structures.inhib_hp[t.other][lane] <= 0:
                    packets.append([-LANE_DEPTH * sg, lc.super_wave_size, lc.super_wave_size * lc.minion_gold, 0])
                else:
                    packets.append([-LANE_DEPTH * sg, w.units, w.gold, 0])
            moved = []
            n_in, g_in = 0, 0.0
            for pos, n, g, prog in packets:
                prog += round(self.cfg.movement.points)
                while (ls.pos - pos) * sg > 0:
                    step = costs[pos + LANE_DEPTH] if sg > 0 else costs[pos - 1 + LANE_DEPTH]
                    if prog < step:
                        break
                    prog -= step
                    pos += sg
                if (pos - ls.pos) * sg >= 0:
                    n_in += n
                    g_in += g
                else:
                    moved.append([pos, n, g, prog])
            ls.transit[t] = moved
            arrive.append((n_in, g_in))
        return arrive

    def _resolve_lane(self, s: GameState, lane: Lane, act: dict[int, Command],
                      hit_done: set[int]) -> tuple[Field, Team, float] | None:
        """Resolve one lane; returns (field, attacking team, minion cover) if minions reached a structure."""
        cfg = self.cfg
        ls = s.lanes[lane]
        if not ls.active:
            return
        f = lane_field(lane, ls.pos)
        present = {t: [u for u in s.units_in(f, t)
                       if not u.escaped and act.get(u.uid) not in (None, FarmCmd.RECALL)]
                   for t in Team}
        farmers = {t: [u for u in present[t] if act[u.uid] in (FarmCmd.FARM, FarmCmd.PUSH)] for t in Team}
        # PUSH clears (1 + WC per tick), FARM last-hits and chips the wave a little (slow push)
        # Raphi 12-18: a unit that fought this tick used its abilities on champions -> weaker clear
        clear = {t: sum((rules.clear_cap(u.champ.wc, cfg) if act[u.uid] == FarmCmd.PUSH
                         else int(round(cfg.lanes.farm_kills)) if act[u.uid] == FarmCmd.FARM else 0)
                        * (cfg.lanes.fought_clear_factor if u.fought else 1.0)
                        for u in present[t])
                 for t in Team}
        st = s.structures
        arrive = self._walk_waves(s, lane)
        # average gold per minion unit of each side's stock (cannons are worth more than their weight)
        units = [ls.blue + arrive[0][0], ls.red + arrive[1][0]]
        golds = [ls.bgold + arrive[0][1], ls.rgold + arrive[1][1]]
        avg = [golds[t] / units[t] if units[t] else cfg.lanes.minion_gold for t in Team]
        inp = LaneInput(
            pos=ls.pos, blue=ls.blue, red=ls.red,
            blue_clear=clear[Team.BLUE], red_clear=clear[Team.RED],
            blue_new=arrive[Team.BLUE][0], red_new=arrive[Team.RED][0],
            blue_baron=s.baron_active(Team.BLUE), red_baron=s.baron_active(Team.RED),
            blue_def=tuple(st.tower_at(Team.BLUE, lane, d) is not None for d in (1, 2, 3)),
            red_def=tuple(st.tower_at(Team.RED, lane, d) is not None for d in (1, 2, 3)),
            costs=tuple(self.lane_cost[lane]), points=cfg.movement.points, prog=ls.prog,
            blue_block=min((int(p[0]) for p in ls.transit[Team.RED] if p[0] > ls.pos), default=None),
            red_block=max((int(p[0]) for p in ls.transit[Team.BLUE] if p[0] < ls.pos), default=None),
        )
        res = resolve_lane(inp, cfg)
        lc = cfg.lanes
        in_lane_phase = s.tick < cfg.roles.lane_phase_ticks

        def role_mult(u: Unit) -> float:
            if in_lane_phase and ROLE_LANE.get(u.champ.role) == lane:
                return 1.0 + cfg.roles.lane_bonus
            return 1.0

        for t, normal, by_tower in ((Team.BLUE, res.red_dead, res.red_dead_by_tower),
                                    (Team.RED, res.blue_dead, res.blue_dead_by_tower)):
            if farmers[t]:
                gold = avg[t.other] * (normal + lc.under_tower_farm * by_tower)
                for u in farmers[t]:
                    factor = (cfg.escape.farm_factor if u.disengaged else 1.0) * cfg.stance.lasthit[u.stance]
                    self._give(u, gold / len(farmers[t]) * role_mult(u) * factor, 0.0)
                    u.cs += (normal + lc.under_tower_farm * by_tower) / len(farmers[t]) * factor
            if present[t]:
                n = len(present[t])
                xp = lc.minion_xp * (normal + by_tower) * rules.xp_bonus(n, cfg) / n
                for u in present[t]:
                    self._give(u, 0.0, xp * role_mult(u))
        if res.crash_on is not None:
            # minions tank the structure for part of the tick; champions hit it for that long
            owner = res.crash_on
            attacker = owner.other
            mult = cfg.objectives.baron.structure_mult if s.baron_active(attacker) else 1
            cover = min(1.0, res.at_tower / lc.cover_full)
            depth = abs(ls.pos)
            kind = st.tower_at(owner, lane, depth) if depth <= 3 else st.base_target(owner)
            hitters = [u for u in present[attacker] if act.get(u.uid) == FarmCmd.HIT_STRUCTURE
                       and (t := self._structure_target(s, u)) is not None and t[:2] == (kind, lane)]
            for u in hitters:
                hit_done.add(u.uid)
            ats = s.teams[attacker]
            grub = 1.0 + cfg.objectives.pit.grub_structure_bonus * ats.grubs
            share = cover + (1.0 - cover) * cfg.structures.tank_hit_factor
            champ_dmg = self.champ_structure_damage(hitters, hitters) * share * grub
            dmg = (res.crash_damage + champ_dmg) * mult
            who = f"{res.at_tower} Minions" + (f" + {', '.join(_name(u) for u in hitters)} ({cover:.0%})"
                                               if hitters else "")
            if hitters and ats.herald:
                ats.herald = False
                dmg += cfg.objectives.pit.herald_damage
                who += " + Herald"
            if kind is not None:
                self._damage_structure(s, kind, lane, owner, dmg, who)
            self._set_lane(ls, res, avg)
            return f, attacker, cover
        self._set_lane(ls, res, avg)
        return None

    @staticmethod
    def _set_lane(ls: LaneState, res, avg: list[float]) -> None:
        ls.pos, ls.blue, ls.red, ls.prog = res.pos, res.blue, res.red, res.prog
        ls.bgold, ls.rgold = avg[0] * res.blue, avg[1] * res.red

    def champ_structure_damage(self, group: list[Unit], units: list[Unit]) -> float:
        """Structure damage per tick of `units`, while `group` (which contains them) hits the same structure:
        each scales with its power (gold and level), and Bulwark lowers everyone's share as the group grows."""
        sc, cfg = self.cfg.structures, self.cfg
        bulwark = 1.0 / (1.0 + sc.bulwark * max(0, len(group) - 1))
        total = 0.0
        for u in units:
            p = rules.gold_mult(rules.power_gold(u.spent, rules.level(u.xp_earned, cfg), cfg), u.champ.ga, cfg)
            total += sc.hit_damage * (p / sc.hit_power_ref) ** sc.hit_power_exp
        return total * bulwark

    def _damage_structure(self, s: GameState, kind: str, lane: Lane, owner: Team, dmg: float,
                          who: str) -> None:
        cfg = self.cfg
        sc = cfg.structures
        st = s.structures
        if kind == "outer" and s.tick < sc.fortify_until and lane.name.lower() in sc.fortify_lanes:
            dmg *= sc.fortify_factor
        if dmg <= 0:
            return
        tname = "Blau" if owner == Team.BLUE else "Rot"
        if kind == "ntower":
            i = next(i for i, h in enumerate(st.nexus_tower_hp[owner]) if h > 0)
            arr, idx, label = st.nexus_tower_hp[owner], i, f"Nexusturm {tname} {i + 1}"
        elif kind == "nexus":
            arr, idx, label = st.nexus_hp, owner, f"Nexus {tname}"
        else:
            arr = {"outer": st.outer_hp, "inner": st.inner_hp, "base": st.base_hp, "inhib": st.inhib_hp}[kind][owner]
            idx = lane
            label = {"outer": "T1", "inner": "T2", "base": "T3", "inhib": "Inhibitor"}[kind] + f" {tname} {lane.name}"
        before = arr[idx]
        after = max(0.0, before - dmg)
        arr[idx] = after
        s.events.append(f"{who} schlagen {label}: {before:.1f} -> {after:.1f}")
        depth = {"outer": 1, "inner": 2, "base": 3}.get(kind)
        there = [] if depth is None else s.units_in(TOWER_FIELD[(lane, owner, depth)], owner.other)
        if depth is not None and before > after:
            # plates (Season 2026: whole game, T1-T3): tower gold in proportion to the damage, to the attackers there
            total, hp_full = {1: (sc.outer_gold, sc.outer_hp), 2: (sc.inner_gold, sc.inner_hp),
                              3: (sc.base_tower_gold, sc.base_tower_hp)}[depth]
            plate = total * (before - after) / hp_full
            if there:
                for u in there:
                    self._give(u, plate / len(there), 0.0)
                s.events.append(f"Plates {plate:.0f} Gold an {', '.join(_name(u) for u in there)}")
        if before > 0 >= after:
            if kind == "nexus":
                self._finish(s, owner.other)
                return
            gold = {"inhib": sc.inhib_gold, "ntower": sc.nexus_tower_gold, "outer": sc.outer_global,
                    "inner": sc.inner_global, "base": sc.base_tower_global}.get(kind, 0.0)
            if gold:
                self._team_gold(s, owner.other, gold)
            if depth is not None and not s.first_tower:
                s.first_tower = True
                if there:
                    for u in there:
                        self._give(u, sc.first_tower_gold / len(there), 0.0)
                else:
                    self._team_gold(s, owner.other, sc.first_tower_gold)
                s.events.append(f"Erster Turm: +{sc.first_tower_gold:g} Gold")
            if kind in ("outer", "inner", "base", "ntower"):
                self._objective_bounty(s, owner.other, kind)
            if kind == "inhib":
                st.inhib_respawn_tick[owner][lane] = s.tick + sc.inhib_respawn
                s.events.append(f"Inhibitor {tname} {lane.name} fällt: Super-Minions bis Tick {st.inhib_respawn_tick[owner][lane]}")
            if kind == "ntower":
                st.nexus_tower_respawn_tick[owner][idx] = s.tick + sc.nexus_tower_respawn

    def _tower_aggro(self, s: GameState, cover: dict[tuple[Field, Team], float]) -> None:
        """Living towers shoot enemy champions in their field that are not covered by own minions."""
        sc = self.cfg.structures
        st = s.structures
        for owner in Team:
            fields = [(f, 1.0) for (lane, o, depth), f in TOWER_FIELD.items()
                      if o == owner and st.shoots(owner, lane, depth)]
            if st.base_defenders(owner) > 0:
                fields.append((BASE[owner], sc.base_aggro_factor))
            for f, mult in fields:
                c = cover.get((f, owner.other), 0.0)
                for u in s.units_in(f, owner.other):
                    if u.fought:
                        continue                       # a fight there already included the tower
                    hit = self.tower_aggro_hit(u) * mult * (1.0 - c)
                    if hit <= 0:
                        continue
                    u.hp -= hit
                    u.hit_tick = s.tick
                    if u.hp <= 1e-9:
                        defenders = s.units_in(f, owner)
                        value = self.kill_value(u)
                        self._kill(s, u)
                        s.events.append(f"{FIELD_LABEL[f]}: Turm tötet {_name(u)}")
                        for d in defenders:
                            self._give(d, value / len(defenders), 0.0)
                    else:
                        s.events.append(f"{FIELD_LABEL[f]}: Turm trifft {_name(u)} -> {u.hp / self.cfg.power.max_hp:.0%}"
                                        + (f" (Minions decken {c:.0%})" if c > 0 else ""))

    def _obj_hit(self, u: Unit) -> float:
        """Objective HP one champion takes off per tick (scales with its fight power)."""
        cfg = self.cfg
        g = rules.gold_mult(rules.power_gold(u.spent, rules.level(u.xp_earned, cfg), cfg), u.champ.ga, cfg)
        return cfg.objectives.hit_rate * (g / cfg.objectives.hit_power_ref) ** cfg.objectives.hit_power_exp

    def _obj_max_hp(self, s: GameState, obj) -> float:
        """Full HP of an objective: by the mean champion level (v6); Baron by the champions' strength instead
        (Raphi 12-18: even five average champions mostly need 2 ticks, at any game time)."""
        oc = self.cfg.objectives
        if obj.kind == "baron":
            mean_hit = sum(self._obj_hit(u) for u in s.units) / len(s.units)
            return oc.baron.hp_five_hits * 5 * mean_hit
        hp0, per = {"drake": (oc.drake.hp_base, oc.drake.hp_per_level),
                    "elder": (oc.drake.elder_hp_base, oc.drake.elder_hp_per_level),
                    "grubs": (oc.pit.grubs_hp_base, oc.pit.grubs_hp_per_level),
                    "herald": (oc.pit.herald_hp_base, oc.pit.herald_hp_per_level)}[obj.kind]
        mean_lv = sum(rules.level(u.xp_earned, self.cfg) for u in s.units) / len(s.units)
        return hp0 + per * (mean_lv - 1)

    def tower_aggro_hit(self, u: Unit) -> float:
        """HP a tower takes per tick from an uncovered champion: share of max HP by level, interpolated."""
        return rules.tower_frac(rules.level(u.xp_earned, self.cfg), self.cfg) * self.cfg.power.max_hp

    def gold_deficit(self, s: GameState, team: Team) -> float:
        """Team gold behind the enemy (gold earned, XP not counted)."""
        g = {t: sum(u.earned - u.xp_earned for u in s.team_units(t)) for t in Team}
        return g[team.other] - g[team]

    def _track_bounty(self, s: GameState) -> None:
        """Per tick: since when each team has been behind by the objective-bounty threshold."""
        th = self.cfg.bounty.objective_threshold
        for t in Team:
            ts = s.teams[t]
            if self.gold_deficit(s, t) >= th:
                if ts.behind_since < 0:
                    ts.behind_since = s.tick
            else:
                ts.behind_since = -1

    def _objective_bounty(self, s: GameState, team: Team, kind: str) -> None:
        """Comeback gold (League objective bounty) for a team behind in gold that takes an objective."""
        bc = self.cfg.bounty
        ts = s.teams[team]
        base = bc.objective_base.get(kind, 0.0)
        if (base <= 0 or s.tick < bc.objective_start or ts.behind_since < 0
                or s.tick - ts.behind_since < bc.objective_sustain):
            return
        deficit = self.gold_deficit(s, team)
        if deficit > 0:
            amount = min(bc.objective_cap, base + deficit * bc.objective_rate)
            self._team_gold(s, team, amount)
            s.events.append(f"Objective-Bounty für {'Blau' if team == Team.BLUE else 'Rot'}: {amount:.0f} Gold")

    def kill_value(self, u: Unit) -> float:
        """Gold for killing u (without First Blood): base minus death streak plus shutdown."""
        bc = self.cfg.bounty
        base = max(bc.kill_gold_min, rules.kill_gold_base(rules.level(u.xp_earned, self.cfg), self.cfg)
                   - bc.death_streak_drop * max(0, u.death_streak - 1))
        return base + min(bc.streak_cap, bc.streak_gold * max(0, u.streak - 1))

    def _team_gold(self, s: GameState, team: Team, amount: float) -> None:
        alive = [u for u in s.units if u.team == team and u.alive]
        for u in alive:
            u.unspent += amount / len(alive)
            u.earned += amount / len(alive)

    def _objective_attack(self, kind: str) -> float:
        oc = self.cfg.objectives
        return {"drake": oc.drake.attacker_dmg, "elder": oc.drake.elder_attacker_dmg,
                "grubs": oc.pit.grubs_attacker_dmg, "herald": oc.pit.herald_attacker_dmg,
                "baron": oc.baron.attacker_dmg}[kind]

    def _take_objective(self, s: GameState, f: Field, killer: Team) -> None:
        cfg = self.cfg
        ts = s.teams[killer]
        tname = "Blau" if killer == Team.BLUE else "Rot"
        self._objective_bounty(s, killer, s.drake.kind if f == Field.DRAKE else s.baron.kind)
        if f == Field.DRAKE and s.drake.kind == "elder":
            dc = cfg.objectives.drake
            s.drake.alive = False
            s.drake.spawn_tick = s.tick + dc.elder_delay
            ts.elder_until = s.tick + 1 + dc.elder_buff
            s.events.append(f"Elder Drake an {tname}")
        elif f == Field.DRAKE:
            dc = cfg.objectives.drake
            s.drake.alive = False
            ts.drakes += 1
            for u in s.units_in(f, killer):
                u.unspent += dc.gold_per_present
                u.earned += dc.gold_per_present
            if ts.drakes >= dc.soul_at:
                ts.soul = True
                s.drake.spawn_tick, s.drake.kind = s.tick + dc.elder_delay, "elder"
                s.events.append(f"Drake an {tname}: Soul, Elder kommt in Tick {s.drake.spawn_tick}")
            else:
                s.drake.spawn_tick = s.tick + dc.respawn
                s.events.append(f"Drake an {tname} ({ts.drakes}. Stack)")
        elif s.baron.kind == "grubs":
            pc = cfg.objectives.pit
            s.baron.alive = False
            ts.grubs += pc.grubs_count
            nxt = s.tick + pc.grubs_respawn
            s.baron.spawn_tick, s.baron.kind = ((nxt, "grubs") if nxt <= pc.grubs_last_spawn
                                                else (max(pc.herald_spawn, s.tick + 1), "herald"))
            s.events.append(f"Voidgrubs an {tname} ({ts.grubs} insgesamt)")
        elif s.baron.kind == "herald":
            s.baron.alive = False
            ts.herald = True
            s.baron.spawn_tick, s.baron.kind = cfg.objectives.baron.first_spawn, "baron"
            s.events.append(f"Rift Herald an {tname} (nächster Turmschlag +{cfg.objectives.pit.herald_damage:g} HP)")
        else:
            bc = cfg.objectives.baron
            s.baron.alive = False
            s.baron.spawn_tick = s.tick + bc.respawn
            ts.baron_until = s.tick + 1 + bc.buff
            ts.baron_gold = self.baron_buff_gold(s.tick)
            for u in s.units:
                if u.team == killer and u.alive:
                    u.unspent += bc.gold_per_alive
                    u.earned += bc.gold_per_alive
            there = s.units_in(f, killer)
            if there:
                taker = next((u for u in there if u.champ.smite), there[0])
                taker.unspent += bc.kill_gold
                taker.earned += bc.kill_gold
            s.events.append(f"Baron an {tname} (+{ts.baron_gold:.0f} Kampf-Gold pro Champion)")

    # ---- tick boundaries
    def _end_tick(self, s: GameState) -> None:
        cfg = self.cfg
        for u in s.units:
            u.unspent += cfg.gold.passive_per_tick
            u.earned += cfg.gold.passive_per_tick
        s.tick += 1
        if s.tick >= cfg.time.time_cap:
            self._finish_by_cap(s)
            return
        self._start_tick(s)

    def _start_tick(self, s: GameState) -> None:
        cfg = self.cfg
        # respawns
        for u in s.units:
            if not u.alive and s.tick >= u.respawn_tick:
                u.alive = True
                u.hp = cfg.power.max_hp
                u.field = BASE[u.team]
                s.events.append(f"{_name(u)} respawnt")
        # early-game regeneration outside the base
        every = rules.regen_interval(s.tick, cfg)
        if every > 0:
            for u in s.units:
                if u.alive and u.field != BASE[u.team]:
                    u.hp = min(cfg.power.max_hp, u.hp + 1.0 / every)
        # champion self-sustain (comp.sus_regen): only if the unit took no damage in the tick that just ended
        if cfg.comp.sus_regen > 0:
            for u in s.units:
                if u.alive and u.field != BASE[u.team] and u.champ.sus > 1 and u.hit_tick != s.tick - 1:
                    u.hp = min(cfg.power.max_hp, u.hp + cfg.comp.sus_regen * ((u.champ.sus - 1) / 4) ** cfg.comp.sus_curve)
        # base: buy and heal
        for u in s.units:
            if u.alive and u.field == BASE[u.team]:
                step = cfg.gold.buy_step
                bought = (u.unspent // step) * step if step > 0 else u.unspent
                u.spent += bought
                u.unspent -= bought
                u.hp = cfg.power.max_hp
        # lanes start with the first spawn (the waves still have to walk to the middle)
        if s.tick in self.spawns:
            for ls in s.lanes:
                if not ls.active:
                    ls.active, ls.pos, ls.blue, ls.red = True, 0, 0, 0
        # base towers respawn
        st = s.structures
        for t in Team:
            for lane in Lane:
                if st.inhib_hp[t][lane] <= 0 and 0 <= st.inhib_respawn_tick[t][lane] <= s.tick:
                    st.inhib_hp[t][lane] = float(cfg.structures.inhib_hp)
                    st.inhib_respawn_tick[t][lane] = -1
            for i in range(2):
                if st.nexus_tower_hp[t][i] <= 0 and 0 <= st.nexus_tower_respawn_tick[t][i] <= s.tick:
                    st.nexus_tower_hp[t][i] = float(cfg.structures.nexus_tower_hp)
                    st.nexus_tower_respawn_tick[t][i] = -1
        # objectives spawn
        oc = cfg.objectives
        bc = oc.baron
        if s.tick >= bc.first_spawn and s.baron.kind != "baron":
            # Baron replaces grubs/herald in the pit
            s.baron.alive, s.baron.kind, s.baron.spawn_tick = False, "baron", s.tick
        for obj in (s.drake, s.baron):
            if not obj.alive and obj.spawn_tick is not None and s.tick >= obj.spawn_tick:
                obj.alive = True
                obj.hp = obj.max_hp = self._obj_max_hp(s, obj)
                obj.spawn_tick = None
        # vision resources
        v = cfg.vision
        for ts in s.teams:
            ts.wards = {f: e for f, e in ts.wards.items() if e > s.tick}
            if s.tick >= ts.ward_next_regen:
                ts.ward_charges = min(v.ward_max, ts.ward_charges + 1)
                ts.ward_next_regen = s.tick + v.ward_regen
            if s.tick >= ts.sweep_next_regen:
                ts.sweep_charges = min(v.sweep_max, ts.sweep_charges + 1)
                ts.sweep_next_regen = s.tick + v.sweep_regen
        # per-tick bookkeeping
        self._track_bounty(s)
        s.vision_start = [self.vision(s, t) for t in Team]
        for u in s.units:
            u.start_field = u.field
            u.fought = False
            u.escaped = False
            u.disengaged = False
        s.phase = Phase.MOVE

    def _finish(self, s: GameState, winner: Team) -> None:
        s.terminal = True
        s.winner = winner
        s.returns = (1.0, -1.0) if winner == Team.BLUE else (-1.0, 1.0)
        s.events.append(f"Nexus fällt, {'Blau' if winner == Team.BLUE else 'Rot'} gewinnt")

    def structure_progress(self, s: GameState, team: Team) -> float:
        """Share (0..1) of the enemy's structures that `team` has destroyed, by HP fraction, nexus excluded."""
        sc, st, w = self.cfg.structures, s.structures, self.cfg.payoff.struct_weights
        e = team.other
        done = (w["outer"] * sum(1 - hp / sc.outer_hp for hp in st.outer_hp[e])
                + w["inner"] * sum(1 - hp / sc.inner_hp for hp in st.inner_hp[e])
                + w["base"] * sum(1 - hp / sc.base_tower_hp for hp in st.base_hp[e])
                + w["inhib"] * sum(1 - hp / sc.inhib_hp for hp in st.inhib_hp[e])
                + w["nexus_tower"] * sum(1 - hp / sc.nexus_tower_hp for hp in st.nexus_tower_hp[e]))
        total = 3 * (w["outer"] + w["inner"] + w["base"] + w["inhib"]) + 2 * w["nexus_tower"]
        return done / total

    def team_value(self, s: GameState, team: Team) -> float:
        """A team's economy in fight-power gold: gold earned (spent or not) + the gold value of its levels above
        level 1. Before 2026-12-18 this was gold + raw XP; with level gold (a level = ~1000) raw XP made a level
        lead look ~5x smaller than it is, and the agent learned to trade lane XP for kills."""
        cfg = self.cfg
        return sum(u.earned - u.xp_earned
                   + rules.level_gold(rules.level(u.xp_earned, cfg), cfg) - rules.level_gold(1, cfg)
                   for u in s.team_units(team))

    def time_limit_payoff(self, s: GameState) -> float:
        """Blue's payoff if the game ended now without a nexus kill (in (-1, 1), see payoff in the config)."""
        pc = self.cfg.payoff
        gold = self.team_value(s, Team.BLUE) - self.team_value(s, Team.RED)
        return (pc.struct_max * (self.structure_progress(s, Team.BLUE) - self.structure_progress(s, Team.RED))
                + pc.gold_max * math.tanh(gold / pc.gold_scale)
                + pc.soul * (int(s.teams[0].soul) - int(s.teams[1].soul))
                + pc.baron * (int(s.baron_active(Team.BLUE)) - int(s.baron_active(Team.RED))))

    def _finish_by_cap(self, s: GameState) -> None:
        pb = self.time_limit_payoff(s)
        s.terminal = True
        s.returns = (pb, -pb)
        lead = "Blau" if pb > 0 else "Rot" if pb < 0 else "keiner"
        s.events.append(f"Zeitlimit erreicht, {lead} liegt vorne (Payoff Blau {pb:+.2f})")


def _sample(probs: list[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


__all__ = ["Game", "MoveCmd", "FarmCmd", "Command", "DIST", "STANCES", "STANCE_LABEL", "SAFE", "CAREFUL", "BOLD", "ALL_IN"]
