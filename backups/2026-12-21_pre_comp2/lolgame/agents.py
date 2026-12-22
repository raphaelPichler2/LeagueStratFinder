"""Baseline agents: uniform random and simple scripted heuristics (for sanity checks, not strategy).

Heuristic jungle styles:
    farm    clear own camps, join drake when allies are close
    gank    like farm, but goes for visible enemies at a lane front near an allied laner
    invade  like farm, but takes enemy camps when its own are down and the enemy jungler is not seen nearby
The heuristics read camp timers from the full state (a small cheat that is fine for baselines).
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Protocol

import math

from .engine import ALL_IN, BOLD, CAREFUL, SAFE, Command, FarmCmd, Game, MoveCmd
from .mapgraph import BASE, CAMP_OWNER, LANE_DEPTH, ROLE_LANE, TOWER_FIELD_INFO, Field, Lane, Team, lane_field
from .state import GameState, Phase, Unit


class Agent(Protocol):
    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]: ...


class RandomAgent:
    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]:
        return {uid: rng.choice(game.legal_actions(s, uid)) for uid in uids}


class NoisyAgent:
    """Wraps an agent: each command is replaced by a uniformly random legal one with probability eps.
    Used as a weakened opponent for curriculum training."""

    def __init__(self, inner: Agent, eps: float):
        self.inner = inner
        self.eps = eps

    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]:
        out = self.inner.act(game, s, uids, rng)
        if self.eps > 0:
            for uid in uids:
                if rng.random() < self.eps:
                    out[uid] = rng.choice(game.legal_actions(s, uid))
        return out


def ticks_apart(game: Game, a: Field, b: Field) -> int:
    """Walking time between two fields in ticks (base movement points)."""
    return math.ceil(game.pdist[a][b] / game.cfg.movement.points)


def minute(game: Game, s: GameState) -> float:
    return s.tick * game.cfg.time.tick_seconds / 60.0


class HeuristicAgent:
    def __init__(self, jungle_style: str = "farm", engage_ratio: float = 1.4, flee_ratio: float = 0.8,
                 recall_gold: float = 1300, gank_range: int = 2, contest_ratio: float = 0.85):
        if jungle_style not in ("farm", "gank", "invade"):
            raise ValueError(jungle_style)
        self.jungle_style = jungle_style
        self.engage_ratio = engage_ratio
        self.flee_ratio = flee_ratio
        self.recall_gold = recall_gold
        self.gank_range = gank_range
        self.contest_ratio = contest_ratio

    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]:
        out: dict[int, Command] = {}
        for uid in uids:
            u = s.units[uid]
            if s.phase == Phase.MOVE:
                out[uid] = self._move(game, s, u, game.legal_moves_base(s, u))
            else:
                out[uid] = self._farm(game, s, u, game.legal_actions(s, uid))
        return out

    # ------------------------------------------------------------ targets
    def _wants_recall(self, u: Unit, minutes: float = 0.0) -> bool:
        if u.hp <= 1:
            return True
        # bigger item steps later; while sieging on the enemy side keep pushing even longer
        need = self.recall_gold * (2 if minutes >= 15 else 1)
        sieging = u.field in TOWER_FIELD_INFO and TOWER_FIELD_INFO[u.field][1] != u.team or u.field == BASE[u.team.other]
        return u.unspent >= (need * 1.5 if sieging else need)

    def _lane_target(self, s: GameState, u: Unit, lane: Lane) -> Field:
        ls = s.lanes[lane]
        pos = ls.pos if ls.active else 0
        enemy_base_pos = LANE_DEPTH * u.team.sign
        if pos != enemy_base_pos:
            # follow the front, defend inside the own base, stop before the enemy base
            pos = min(pos, LANE_DEPTH - 1) if u.team == Team.BLUE else max(pos, 1 - LANE_DEPTH)
        return lane_field(lane, pos)

    def _gank_target(self, game: Game, s: GameState, u: Unit) -> Field | None:
        seen = s.vision_start[u.team]
        best: tuple[int, Field] | None = None
        for lane in Lane:
            f = s.front_field(lane)
            if f is None or f not in seen or ticks_apart(game, u.field, f) > self.gank_range:
                continue
            enemies = s.units_in(f, u.team.other)
            allies = [a for a in s.team_units(u.team) if a.alive and a.uid != u.uid and ticks_apart(game, a.field, f) <= 1]
            if enemies and allies and len(enemies) <= len(allies):
                cand = (game.pdist[u.field][f], f)
                if best is None or cand < best:
                    best = cand
        return best[1] if best else None

    def _invade_target(self, game: Game, s: GameState, u: Unit) -> Field | None:
        seen = s.vision_start[u.team]
        enemy_jgl = [e for e in s.team_units(u.team.other) if e.champ.role == "jungle" and e.alive]
        options = []
        for q, owner in CAMP_OWNER.items():
            if owner == u.team or s.camps[q] > s.tick + ticks_apart(game, u.field, q):
                continue
            if any(e.field in seen and ticks_apart(game, e.field, q) <= 1 for e in enemy_jgl):
                continue
            options.append((game.pdist[u.field][q], q))
        return min(options)[1] if options else None

    def _jungle_target(self, game: Game, s: GameState, u: Unit) -> Field:
        if s.drake.alive:
            ally_near = sum(1 for a in s.team_units(u.team) if a.alive and ticks_apart(game, a.field, Field.DRAKE) <= 1)
            if ally_near >= 2:
                return Field.DRAKE
        if s.baron.alive and s.baron.kind in ("grubs", "herald"):
            ally_near = sum(1 for a in s.team_units(u.team)
                            if a.alive and a.uid != u.uid and ticks_apart(game, a.field, Field.BARON) <= 1)
            if ally_near >= 1 or ticks_apart(game, u.field, Field.BARON) <= 1:
                return Field.BARON
        own = [q for q, t in CAMP_OWNER.items() if t == u.team]
        wait = {q: max(s.camps[q] - s.tick, 0) for q in own}
        if all(w > 0 for w in wait.values()):
            crabs = [f for f, t in s.scuttle.items() if t <= s.tick + ticks_apart(game, u.field, f)]
            if crabs:
                return min(crabs, key=lambda f: (game.pdist[u.field][f], int(f)))
        if self.jungle_style == "gank":
            g = self._gank_target(game, s, u)
            if g is not None:
                return g
        best_own = min(own, key=lambda q: (max(wait[q], ticks_apart(game, u.field, q)), game.pdist[u.field][q], q))
        if self.jungle_style == "invade":
            inv = self._invade_target(game, s, u)
            if inv is not None and ticks_apart(game, u.field, inv) <= max(wait[best_own], ticks_apart(game, u.field, best_own)) + 1:
                return inv
        return best_own

    def _defend_target(self, game: Game, s: GameState, u: Unit) -> Field | None:
        """An enemy wave inside the own base: the two closest alive units go back and clear it."""
        own_base = BASE[u.team]
        for lane in Lane:
            ls = s.lanes[lane]
            enemy = ls.red if u.team == Team.BLUE else ls.blue
            if ls.active and lane_field(lane, ls.pos) == own_base and enemy >= 3:
                alive = sorted((a for a in s.team_units(u.team) if a.alive),
                               key=lambda a: (game.pdist[a.field][own_base], a.uid))
                if u in alive[:2]:
                    return own_base
        return None

    def _siege_target(self, game: Game, s: GameState, u: Unit) -> Field | None:
        """After the laning phase: with a numbers advantage or Baron, group on the most pushed lane."""
        if s.tick < game.cfg.roles.lane_phase_ticks:
            return None
        allies = sum(a.alive for a in s.team_units(u.team))
        enemies = sum(e.alive for e in s.team_units(u.team.other))
        gold = {t: sum(a.earned for a in s.team_units(t)) for t in Team}
        ahead = gold[u.team] - gold[u.team.other] >= 4000 and allies >= enemies
        # late game: a numbers advantage of one is enough once the enemy base is open somewhere
        open_base = any(s.structures.lane_open(u.team.other, ln) for ln in Lane)
        late_push = minute(game, s) >= 20 and open_base and allies - enemies >= 1
        if not (allies - enemies >= 2 or s.baron_active(u.team) or ahead or late_push):
            return None
        if allies - enemies >= 2:
            # a numbers advantage first takes Baron / Elder if they are up
            if s.baron.alive and s.baron.kind == "baron":
                return Field.BARON
            if s.drake.alive and s.drake.kind == "elder":
                return Field.DRAKE
        sg = u.team.sign
        lane = max(Lane, key=lambda ln: (s.lanes[ln].pos * sg, -int(ln)))
        f = self._lane_target(s, u, lane)
        return f

    def _target(self, game: Game, s: GameState, u: Unit) -> Field:
        if self._wants_recall(u, minute(game, s)):
            return u.field
        defend = self._defend_target(game, s, u)
        if defend is not None:
            return defend
        siege = self._siege_target(game, s, u)
        if siege is not None:
            return siege
        if u.champ.role == "jungle":
            return self._jungle_target(game, s, u)
        target = self._lane_target(s, u, ROLE_LANE[u.champ.role])
        if target == BASE[u.team.other]:
            # do not walk into the enemy base alone: wait at the tower field for at least two allies
            near = sum(1 for a in s.team_units(u.team) if a.alive and a.uid != u.uid and ticks_apart(game, a.field, target) <= 1)
            if near < 2:
                lane = ROLE_LANE[u.champ.role]
                return lane_field(lane, (LANE_DEPTH - 1) * u.team.sign)
        return target

    # ------------------------------------------------------------ phases
    def _move(self, game: Game, s: GameState, u: Unit, legal: list[MoveCmd]) -> Command:
        """`legal`: the legal moves with the default stance (any stance may be chosen on top)."""
        hover = MoveCmd(u.field, hover=True)
        if u.champ.role == "jungle" and hover in legal and not self._wants_recall(u, minute(game, s)):
            # an ally laner duels next door: hover to collapse if the fight breaks out
            for nb in game.cost[u.field]:
                if game.cost[u.field][nb] > game.cfg.movement.collapse_points:
                    continue
                allies = s.units_in(nb, u.team)
                enemies = s.units_in(nb, u.team.other)
                if allies and enemies and len(enemies) <= len(allies) + 1 and game.can_enter(s, u.team, u.field, nb):
                    return MoveCmd(u.field, hover=True, stance=BOLD)
        target = self._target(game, s, u)
        # Teleport if the target is far and a TP destination lands (next to) it
        tps = [replace(c, stance=BOLD) for c in legal if c.tp]
        if tps and ticks_apart(game, u.field, target) >= 3:
            best = min(tps, key=lambda c: (game.pdist[c.dest][target], int(c.dest)))
            if ticks_apart(game, best.dest, target) <= 1:
                return best
        dest = game.next_dest(s, u.team, u.field, target, avoid=game.tower_danger(s, u.team), budget=game.budget(u))
        st = self._stance(game, s, u, dest)
        if (u.champ.role == "support" and dest == u.field and s.tick % 8 == 0
                and MoveCmd(dest, ward=True) in legal):
            return MoveCmd(dest, ward=True, stance=st)
        cmd = MoveCmd(dest, stance=st)
        return cmd if MoveCmd(dest) in legal else MoveCmd(u.field, stance=st)

    def _stance(self, game: Game, s: GameState, u: Unit, dest) -> int:
        """v7: how aggressively to position, chosen blind from the enemies seen at the start of the tick
        around the destination (allies that can get there count too)."""
        if self._wants_recall(u, minute(game, s)) or u.hp <= 1:
            return SAFE
        seen = s.vision_start[u.team]
        enemies = [e for e in s.team_units(u.team.other) if e.alive and e.field in seen
                   and ticks_apart(game, e.field, dest) <= 1]
        lane_unit = game.lane_at_front(s, dest) is not None or dest in TOWER_FIELD_INFO
        pushing = lane_unit and (u.champ.wc >= 4 or s.tick >= game.cfg.roles.lane_phase_ticks)
        if not enemies:
            return BOLD if pushing else CAREFUL
        allies = [a for a in s.team_units(u.team) if a.alive and ticks_apart(game, a.field, dest) <= 1]
        if u not in allies:
            allies.append(u)
        stat = "du" if max(len(allies), len(enemies)) <= game.cfg.power.duel_max_side else "tf"
        ratio = game._side_power(s, allies, stat) / game._side_power(s, enemies, stat)
        if ratio >= self.engage_ratio:
            return ALL_IN
        if ratio <= self.flee_ratio:
            return SAFE
        if ratio >= 1.1 or pushing:
            return BOLD
        info = TOWER_FIELD_INFO.get(dest)
        at_tower = info is not None and info[1] == u.team and s.structures.shoots(u.team, info[0], info[2])
        return CAREFUL if ratio >= self.contest_ratio - (0.15 if at_tower else 0.0) else SAFE

    def _safe_to_hit(self, game: Game, s: GameState, u: Unit) -> bool:
        """Hit a structure with own minions there, or tank it with enough HP / enough allies."""
        lane = game.lane_at_front(s, u.field)
        if lane is not None and self._enemy_minions(game, s, lane, u.team.other) > 0:
            return True
        allies = sum(1 for a in s.units_in(u.field, u.team))
        return u.hp >= 2.0 or allies >= 3

    @staticmethod
    def _enemy_minions(game: Game, s: GameState, lane, team: Team) -> int:
        """Enemy minions at the front now plus the enemy wave that reaches it this tick."""
        ls = s.lanes[lane]
        enemy = team.other
        n = ls.red if team == Team.BLUE else ls.blue
        # packets one lane field away arrive this tick (approximation)
        n += sum(int(c) for pos, c, *_ in ls.transit[enemy] if abs(pos - ls.pos) <= 1)
        return n

    def _farm(self, game: Game, s: GameState, u: Unit, legal: list[Command]) -> Command:
        if u.field == BASE[u.team]:
            if game.lane_at_front(s, u.field) is None:
                return FarmCmd.NO_FARM
            if FarmCmd.PUSH in legal:
                return FarmCmd.PUSH          # clear the enemy wave in the own base
        if self._wants_recall(u, minute(game, s)) and FarmCmd.RECALL in legal:
            return FarmCmd.RECALL
        if FarmCmd.HIT_OBJECTIVE in legal:
            return FarmCmd.HIT_OBJECTIVE
        if FarmCmd.HIT_STRUCTURE in legal and self._safe_to_hit(game, s, u):
            # clear the enemy wave first so the own minions survive to tank the structure:
            # the ally with the best waveclear pushes, the others hit
            lane = game.lane_at_front(s, u.field)
            if lane is not None and FarmCmd.PUSH in legal:
                enemy = self._enemy_minions(game, s, lane, u.team)
                own = self._enemy_minions(game, s, lane, u.team.other)
                survive = own - enemy * game.cfg.lanes.trade_rate
                allies = [a for a in s.units_in(u.field, u.team) if not a.escaped]
                pusher = max(allies, key=lambda a: (a.champ.wc, -a.uid))
                if pusher is u and enemy > 0 and (len(allies) > 1 or survive < 2):
                    return FarmCmd.PUSH
            return FarmCmd.HIT_STRUCTURE
        if u.champ.role == "support":
            return FarmCmd.NO_FARM
        # push with good waveclear, and with everyone after the laning phase (moves the wave to the enemy)
        if FarmCmd.PUSH in legal and (u.champ.wc >= 4 or s.tick >= game.cfg.roles.lane_phase_ticks):
            return FarmCmd.PUSH
        if FarmCmd.FARM in legal:
            return FarmCmd.FARM
        # nothing to farm outside the lanes: a jungler waits in the bush for whoever walks in
        if u.champ.role == "jungle" and FarmCmd.LURK in legal and not game.lane_at_front(s, u.field):
            return FarmCmd.LURK
        return FarmCmd.NO_FARM


class GroupHeuristicAgent(HeuristicAgent):
    """Heuristic v2 (Raphi): like HeuristicAgent in the laning phase, plus
    - defend the base: visible enemy champions at an own T2/T3 field or in the own base pull everybody back
      (far units recall, the top laner teleports),
    - from group_minute on the whole team groups and sieges one lane down, tower by tower (waits in front of an
      enemy tower until enough allies are there), takes drake/Baron on the way when it is not behind in numbers,
    - shared backs: when the group is hurt or several want to buy, everybody recalls together.
    v2.1 (Raphi, 2026-12-18):
    - base defence also reacts to one enemy at an own T3/base, to structure damage at T2/T3/inhib/nexus
      (enemies under fog) and to a big enemy wave at the own T3/base; everybody comes back,
    - fog caution: with several living enemies unseen, no more than "vorsichtig" on the enemy half unless an
      ally is close,
    - no walking alone into several enemies: a move to a field where seen enemies outnumber the allies there
      is replaced by a step back towards the own base, unless the enemies are low or clearly weaker.
    """

    def __init__(self, jungle_style: str = "farm", group_minute: float = 25.0, gather: int = 3,
                 back_gold: float = 2600, group_gold: float = 1300, group_hp: float = 2.1,
                 defend_more: bool = True, fog_caution: bool = False, avoid_outnumbered: bool = True, **kw):
        # measured vs v1 (160 games, random drafts, 2026-12-18 rules): base defence +0.32, fog caution -0.15,
        # avoiding outnumbered fields about 0; grouping from 14:00 -0.26, 25:00 -0.16, never 0.00 (level gold makes
        # giving up side lanes expensive)
        super().__init__(jungle_style, **kw)
        self.group_minute = group_minute
        self.gather = gather
        self.back_gold = back_gold
        self.group_gold = group_gold        # shared back when the group carries this much unspent gold on average ...
        self.group_hp = group_hp            # ... or its mean HP falls below this (do not siege half dead and broke)
        self._lane: dict[Team, Lane | None] = {Team.BLUE: None, Team.RED: None}
        self._struct_hp: dict[Team, dict[Field, float]] = {Team.BLUE: {}, Team.RED: {}}
        self._force: set[int] = set()
        self._threat_local = False
        self.defend_more, self.fog_caution, self.avoid_outnumbered = defend_more, fog_caution, avoid_outnumbered
        self._target_of: dict[int, Field] = {}

    # ------------------------------------------------------------ per tick team plan
    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]:
        if uids:
            self._plan(game, s, s.units[uids[0]].team)
        return super().act(game, s, uids, rng)

    def _plan(self, game: Game, s: GameState, team: Team) -> None:
        if s.tick == 0:
            self._lane = {Team.BLUE: None, Team.RED: None}
            self._struct_hp = {Team.BLUE: {}, Team.RED: {}}
        mine = [u for u in s.team_units(team) if u.alive]
        for u in s.team_units(team):
            self._force.discard(u.uid)
            self._target_of.pop(u.uid, None)
        if not mine:
            return
        threat = self._threat(game, s, team)
        if threat is not None and self._threat_local:
            # only the two closest units defend (no forced recall), the others keep their plan
            for u in sorted(mine, key=lambda a: (game.pdist[a.field][threat], a.uid))[:2]:
                self._target_of[u.uid] = threat
            threat = None
            if minute(game, s) < self.group_minute:
                return
        if threat is not None:
            for u in mine:
                self._target_of[u.uid] = threat
                if u.field != BASE[team] and ticks_apart(game, u.field, threat) >= 3 and not u.champ.tp:
                    self._force.add(u.uid)            # too far to walk: recall, then defend from the base
            return
        if minute(game, s) < self.group_minute:
            return
        # shared back: the group is hurt, carries unspent gold or several want to buy; not while most enemies
        # are dead (deaths are public), then the siege goes on
        out = [u for u in mine if u.field != BASE[team]]
        wants = sum(1 for u in out if u.hp <= 1.2 or u.unspent >= self.back_gold)
        mean_hp = sum(u.hp for u in mine) / len(mine)
        mean_gold = sum(u.unspent for u in mine) / len(mine)
        enemies_up = sum(1 for u in s.team_units(team.other) if u.alive)
        if out and enemies_up >= 3 and (wants >= 2 or mean_hp < self.group_hp or mean_gold >= self.group_gold):
            for u in out:
                self._force.add(u.uid)
            return
        dest = self._group_target(game, s, team, mine)
        for u in mine:
            if u.uid in self._target_of:
                continue                              # defending the base against a wave
            if u.field == BASE[team] and u.hp < game.cfg.power.max_hp - 0.3:
                continue                              # heal up before walking back out
            self._target_of[u.uid] = dest

    def _structure_hp(self, s: GameState, team: Team) -> dict[Field, float]:
        """HP of the own structures per field: T2, T3 + inhibitor per lane, nexus towers + nexus in the base."""
        st = s.structures
        out: dict[Field, float] = {}
        for f, (lane, t, depth) in TOWER_FIELD_INFO.items():
            if t != team or depth < 2:
                continue
            out[f] = st.inner_hp[team][lane] if depth == 2 else st.base_hp[team][lane] + st.inhib_hp[team][lane]
        out[BASE[team]] = sum(st.nexus_tower_hp[team]) + st.nexus_hp[team]
        return out

    def _threat(self, game: Game, s: GameState, team: Team) -> Field | None:
        """The deepest own T2/T3 field or base under attack: two visible enemy champions at a T2, one at a
        T3/base, structure HP lost since the last tick (enemies may be in fog), or a big enemy wave at T3/base."""
        seen = s.vision_start[team]
        hp = self._structure_hp(s, team)
        prev, self._struct_hp[team] = self._struct_hp[team], hp
        best: tuple[int, int, Field] | None = None
        cands = [(f, info[2]) for f, info in TOWER_FIELD_INFO.items() if info[1] == team and info[2] >= 2]
        cands.append((BASE[team], 4))
        for f, depth in cands:
            n = sum(1 for e in s.team_units(team.other) if e.alive and e.field == f and f in seen)
            hit = f in prev and hp.get(f, 0.0) < prev[f] - 1e-6
            wave = 0
            for lane in Lane:
                ls = s.lanes[lane]
                if ls.active and lane_field(lane, ls.pos) == f:
                    wave = max(wave, ls.red if team == Team.BLUE else ls.blue)
            if not self.defend_more:
                hit, wave, n = False, 0, (n if n >= 2 else 0)
            team_danger = n >= 2 or (n >= 1 and depth >= 3)
            local = depth >= 3 and (hit or wave >= 6)    # minions or fogged enemies: the closest two go
            if (team_danger or local) and (best is None or (team_danger, depth, n) > best[:3]):
                best = (team_danger, depth, n, f)
        if best is None:
            return None
        self._threat_local = not best[0]
        return best[3]

    def _danger(self, game: Game, s: GameState, u: Unit, dest: Field) -> bool:
        """Moving to `dest` walks into seen enemies that outnumber the allies there and are not low or weak."""
        seen = s.vision_start[u.team]
        enemies = [e for e in s.team_units(u.team.other) if e.alive and e.field in seen
                   and ticks_apart(game, e.field, dest) <= 1]
        if len(enemies) < 2:
            return False
        allies = [a for a in s.team_units(u.team) if a.alive and ticks_apart(game, a.field, dest) <= 1]
        if u not in allies:
            allies.append(u)
        if len(allies) >= len(enemies):
            return False
        if sum(e.hp for e in enemies) / len(enemies) <= 1.0:
            return False                              # they are low: go for it
        stat = "du" if max(len(allies), len(enemies)) <= game.cfg.power.duel_max_side else "tf"
        return game._side_power(s, allies, stat) < self.engage_ratio * game._side_power(s, enemies, stat)

    def _stance(self, game: Game, s: GameState, u: Unit, dest) -> int:
        st = super()._stance(game, s, u, dest)
        if st <= CAREFUL or not self.fog_caution:
            return st
        seen = s.vision_start[u.team]
        missing = sum(1 for e in s.team_units(u.team.other) if e.alive and e.field not in seen)
        enemy_half = game.pdist[dest][BASE[u.team.other]] < game.pdist[dest][BASE[u.team]]
        ally_near = any(a.alive and a.uid != u.uid and ticks_apart(game, a.field, dest) <= 1
                        for a in s.team_units(u.team))
        if missing >= 3 and enemy_half and not ally_near:
            return CAREFUL
        return st

    def _group_target(self, game: Game, s: GameState, team: Team, mine: list[Unit]) -> Field:
        enemy = team.other
        alive_e = sum(e.alive for e in s.team_units(enemy))
        st = s.structures
        # objectives on the way while not behind in numbers
        if len(mine) >= alive_e:
            if s.baron.alive and s.baron.kind == "baron" and len(mine) - alive_e >= 1:
                return Field.BARON
            if s.drake.alive and any(ticks_apart(game, u.field, Field.DRAKE) <= 2 for u in mine):
                return Field.DRAKE
        if len(mine) < max(3, alive_e):
            # outnumbered: hold the own mid wave
            return self._lane_target(s, mine[0], Lane.MID)
        lane = self._lane[team]
        if lane is None or st.inhib_hp[enemy][lane] <= 0 and st.base_target(enemy) is None:
            # sticky choice: the lane with most enemy structures down, then the most pushed front
            def score(ln: Lane) -> tuple:
                down = sum(st.tower_at(enemy, ln, d) is None for d in (1, 2, 3)) + (st.inhib_hp[enemy][ln] <= 0)
                return (down, s.lanes[ln].pos * team.sign, -int(ln))
            open_lanes = [ln for ln in Lane if st.inhib_hp[enemy][ln] > 0] or list(Lane)
            lane = self._lane[team] = max(open_lanes, key=score)
        # next enemy structure in that lane (towers fall in order), else the enemy base
        goal = next((lane_field(lane, d * team.sign) for d in (1, 2, 3) if st.tower_at(enemy, lane, d) is not None),
                    BASE[enemy] if st.base_target(enemy) is not None else lane_field(lane, 3 * team.sign))
        front = self._lane_target(s, mine[0], lane)
        # follow the own wave up to the goal, never past it
        depth = lambda f: (next((d for d in range(-LANE_DEPTH, LANE_DEPTH + 1) if lane_field(lane, d) == f), 0)  # noqa: E731
                           * team.sign) if f != BASE[enemy] else LANE_DEPTH
        target = front if depth(front) < depth(goal) else goal
        if target in TOWER_FIELD_INFO and TOWER_FIELD_INFO[target][1] == enemy or target == BASE[enemy]:
            near = sum(1 for u in mine if ticks_apart(game, u.field, target) <= 1)
            if near < self.gather:
                # wait one field in front of the tower until enough allies are there
                d = depth(target) - 1
                return lane_field(lane, d * team.sign)
        return target

    # ------------------------------------------------------------ hooks into the base heuristic
    def _wants_recall(self, u: Unit, minutes: float = 0.0) -> bool:
        return u.uid in self._force or super()._wants_recall(u, minutes)

    def _target(self, game: Game, s: GameState, u: Unit) -> Field:
        if u.uid in self._force:
            return u.field
        t = self._target_of.get(u.uid)
        if t is not None:
            return t
        return super()._target(game, s, u)

    def _move(self, game: Game, s: GameState, u: Unit, legal: list[MoveCmd]) -> Command:
        cmd = self._move_plan(game, s, u, legal)
        if (self.avoid_outnumbered and isinstance(cmd, MoveCmd) and not cmd.tp and cmd.dest != u.field and cmd.dest != BASE[u.team]
                and self._danger(game, s, u, cmd.dest)):
            back = game.next_dest(s, u.team, u.field, BASE[u.team], avoid=game.tower_danger(s, u.team),
                                  budget=game.budget(u))
            if self._danger(game, s, u, back) or MoveCmd(back) not in legal:
                back = u.field
            return MoveCmd(back, stance=SAFE)
        return cmd

    def _move_plan(self, game: Game, s: GameState, u: Unit, legal: list[MoveCmd]) -> Command:
        if u.uid in self._target_of:
            # grouped / defending: no jungle hover detour, otherwise the base movement (TP, stance, pathing)
            target = self._target_of[u.uid]
            tps = [replace(c, stance=BOLD) for c in legal if c.tp]
            if tps and ticks_apart(game, u.field, target) >= 3:
                best = min(tps, key=lambda c: (game.pdist[c.dest][target], int(c.dest)))
                if ticks_apart(game, best.dest, target) <= 1:
                    return best
            dest = game.next_dest(s, u.team, u.field, target, avoid=game.tower_danger(s, u.team), budget=game.budget(u))
            st = self._stance(game, s, u, dest)
            cmd = MoveCmd(dest, stance=st)
            return cmd if MoveCmd(dest) in legal else MoveCmd(u.field, stance=st)
        return super()._move(game, s, u, legal)
