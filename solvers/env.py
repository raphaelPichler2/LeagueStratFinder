"""RL interface for the macro game: observations, action vocabulary, masks and a parallel vector env.

Observation (per team, fog of war): only what that team can know.
Action: one command per own unit from a fixed vocabulary (VOCAB); illegal entries are masked. In the move
phase every unit also picks a stance (0 safe .. 3 all-in) from a second head (v7).
A team acts for all of its deciding units at once (factored policy, one head per unit).
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import random
from dataclasses import dataclass

import numpy as np

from lolgame import Game, load_config
from lolgame.agents import GroupHeuristicAgent, HeuristicAgent, NoisyAgent, RandomAgent
from lolgame.engine import STANCES, FarmCmd, MoveCmd
from lolgame.mapgraph import BASE, CAMP_OWNER, SCUTTLE_FIELDS, TOWER_FIELD, Field, Lane, Team
from lolgame.rules import level, level_gold
from lolgame.state import GameState, Phase

N_FIELDS = len(Field)
ROLES = ("top", "jungle", "mid", "adc", "support")
N_STANCES = len(STANCES)

# ------------------------------------------------------------------ action vocabulary
VOCAB: list[object] = []
for _f in Field:
    VOCAB += [MoveCmd(_f), MoveCmd(_f, ward=True), MoveCmd(_f, sweep=True), MoveCmd(_f, tp=True)]
HOVER_IDX = len(VOCAB)
VOCAB.append("HOVER")                                   # MoveCmd(current field, hover=True)
for _c in FarmCmd:
    VOCAB.append(_c)
N_ACTIONS = len(VOCAB)
_INDEX = {c: i for i, c in enumerate(VOCAB) if c != "HOVER"}
_DEFAULT_STANCE = MoveCmd(Field.BASE_B).stance


def cmd_index(c: object) -> int:
    """Vocabulary index of a command (the stance of a move is chosen by the stance head, not here)."""
    if isinstance(c, MoveCmd):
        if c.hover:
            return HOVER_IDX
        return _INDEX[c if c.stance == _DEFAULT_STANCE else dataclasses.replace(c, stance=_DEFAULT_STANCE)]
    return _INDEX[c]


def decode(idx: int, field: Field, stance: int = _DEFAULT_STANCE) -> object:
    c = VOCAB[idx]
    if c == "HOVER":
        return MoveCmd(field, hover=True, stance=stance)
    if isinstance(c, MoveCmd):
        return dataclasses.replace(c, stance=stance)
    return c


# ------------------------------------------------------------------ observation
UNIT_FEATS = 1 + 1 + N_FIELDS + 12 + 10 + 5 + 4     # alive, visible, field, dyn, champ stats, role, flags
FIELD_FEATS = 12
GLOBAL_FEATS = 3 + 1 + 12 + 2 * 15 + 8
MEM_ENEMY_FEATS = 1 + N_FIELDS + 5                   # known, last field, age, hp, flash, red, blue
MEM_FIELD_FEATS = 4                                  # vision age, enemy ward, enemy camp, scuttle
MEM_DIM = 5 * MEM_ENEMY_FEATS + N_FIELDS * MEM_FIELD_FEATS
BASE_OBS_DIM = N_FIELDS * FIELD_FEATS + 10 * UNIT_FEATS + GLOBAL_FEATS   # observation before memory (v6_cur5)
COMP_DIM = 10 * 3 + 4                                # ap/cc/ccv per unit, AP share + AD/AP factor per team
COMP2_DIM = 10 * 3                                   # ench/burst/range per unit (2026-12-21), appended after the comp block
COMP3_DIM = 10                                       # sus per unit (2026-12-22), appended after comp2
OBS_DIM = BASE_OBS_DIM + MEM_DIM + COMP_DIM + COMP2_DIM + COMP3_DIM   # appended blocks at the end (zero-init transfer)
UNIT_SELF_DIM = UNIT_FEATS                            # per-unit input of the policy head
MEM_HORIZON = 40                                     # ticks (10 min) after which a memory counts as fully stale


class Memory:
    """What one team remembers from its own past observations (explicit memory instead of a recurrent net).

    Updated only from information the team actually saw (vision-gated) plus public events (deaths, respawn in
    the base). Feed it every observation of one game in order; a smaller tick than the last one starts a new game.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tick = -1
        self.enemy: dict[int, list[float]] = {}     # uid -> [field, tick seen, hp, flash ready, red_until, blue_until]
        self.vis_tick = np.full(N_FIELDS, -10 ** 6, dtype=np.int64)
        self.ward: dict[int, int] = {}              # field -> expiry tick of an enemy ward we saw there
        self.camp: dict[int, int] = {}              # enemy camp field -> respawn tick last seen
        self.scuttle: dict[int, int] = {}           # river field -> respawn tick last seen

    def update(self, s: GameState, team: Team, vis: set) -> None:
        if s.tick < self.tick:
            self.reset()
        self.tick = s.tick
        enemy = team.other
        for u in s.units:
            if u.team != enemy:
                continue
            m = self.enemy.get(u.uid)
            if m is None:                           # game start: everybody is in the base at tick 0
                m = self.enemy[u.uid] = [float(BASE[enemy]), 0.0, u.hp, 1.0, 0.0, 0.0]
            if not u.alive:                         # deaths are public; the respawn is in the own base
                m[0], m[1], m[2], m[4], m[5] = float(BASE[enemy]), float(u.respawn_tick), 3.0, 0.0, 0.0
            elif u.field in vis:
                m[:] = [float(u.field), float(s.tick), u.hp, 1.0 if s.tick >= u.flash_ready else 0.0,
                        float(u.red_until), float(u.blue_until)]
        for f in vis:
            self.vis_tick[f] = s.tick
            exp = s.teams[enemy].wards.get(f)
            if exp is not None and s.tick < exp:
                self.ward[f] = exp
            else:
                self.ward.pop(f, None)
            if f in s.camps and CAMP_OWNER[f] == enemy:
                self.camp[f] = s.camps[f]
            if f in s.scuttle:
                self.scuttle[f] = s.scuttle[f]

    def features(self, s: GameState, team: Team, vis: set, cfg) -> np.ndarray:
        out = np.zeros(MEM_DIM, dtype=np.float32)
        o = 0
        for u in (x for x in s.units if x.team == team.other):
            m = self.enemy.get(u.uid)
            if m is not None:
                out[o] = 1.0
                out[o + 1 + int(m[0])] = 1.0
                p = o + 1 + N_FIELDS
                out[p] = min(1.0, max(0.0, (s.tick - m[1]) / MEM_HORIZON))
                out[p + 1] = m[2] / 3
                out[p + 2] = m[3]
                out[p + 3] = max(0.0, m[4] - s.tick) / cfg.jungle.buff
                out[p + 4] = max(0.0, m[5] - s.tick) / cfg.jungle.buff
            o += MEM_ENEMY_FEATS
        fm = out[o:].reshape(N_FIELDS, MEM_FIELD_FEATS)
        fm[:, 0] = np.minimum(1.0, (s.tick - self.vis_tick) / MEM_HORIZON)
        for f, exp in self.ward.items():
            if s.tick < exp:
                fm[f, 1] = (exp - s.tick) / cfg.vision.ward_duration
        for f, t in self.camp.items():
            if f not in vis:
                fm[f, 2] = 1.0 if s.tick >= t else -min(1.0, (t - s.tick) / 20)
        for f, t in self.scuttle.items():
            if f not in vis:
                fm[f, 3] = 1.0 if s.tick >= t else -1.0
        return out


def _structure_vec(s: GameState, team: Team) -> list[float]:
    st = s.structures
    out = []
    for t in (team, team.other):
        for lane in Lane:
            out += [st.outer_hp[t][lane] / 6, st.inner_hp[t][lane] / 3.5, st.base_hp[t][lane] / 3,
                    st.inhib_hp[t][lane] / 3]
        out += [h / 3 for h in st.nexus_tower_hp[t]] + [st.nexus_hp[t] / 4]
    return out


def encode(game: Game, s: GameState, team: Team, mem: Memory | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(obs vector, unit block [5, UNIT_FEATS] of the own units in uid order).

    `mem` is the team's memory of this game and is updated here; without one the memory block only holds what
    is visible now (plus the tick-0 assumption that enemies start in their base)."""
    cfg = game.cfg
    vis = game.vision(s, team)
    if mem is None:
        mem = Memory()
    mem.update(s, team, vis)
    enemy = team.other
    fields = np.zeros((N_FIELDS, FIELD_FEATS), dtype=np.float32)
    for u in s.units:
        if not u.alive:
            continue
        if u.team == team:
            fields[u.field, 0] += 1
        elif u.field in vis:
            fields[u.field, 1] += 1
    for f in vis:
        fields[f, 2] = 1
    for f, exp in s.teams[team].wards.items():
        if s.tick < exp:
            fields[f, 3] = 1
    for f, exp in s.teams[enemy].wards.items():
        if s.tick < exp and f in vis:
            fields[f, 4] = 1
    for (lane, owner, depth), f in TOWER_FIELD.items():
        k = s.structures.tower_at(owner, lane, depth)
        if k is not None:
            fields[f, 5 if owner == team else 6] = 1
    for lane in Lane:
        ls = s.lanes[lane]
        if ls.active:
            from lolgame.mapgraph import lane_field
            f = lane_field(lane, ls.pos)
            own, opp = (ls.blue, ls.red) if team == Team.BLUE else (ls.red, ls.blue)
            fields[f, 7] = own / 12
            fields[f, 8] = opp / 12
    for q, t in s.camps.items():
        if CAMP_OWNER[q] == team or q in vis:
            fields[q, 9] = 1.0 if s.tick >= t else -min(1.0, (t - s.tick) / 20)
            prog = s.camp_progress.get(q)
            if prog is not None and prog[0] == int(team):
                fields[q, 9] = 0.5                   # own clear in progress
    for f in SCUTTLE_FIELDS:
        if f in vis:
            fields[f, 10] = 1.0 if s.tick >= s.scuttle[f] else 0.0
    for f, obj in ((Field.DRAKE, s.drake), (Field.BARON, s.baron)):
        fields[f, 11] = obj.hp / 6 if obj.alive else 0.0

    units = np.zeros((10, UNIT_FEATS), dtype=np.float32)
    order = [u for u in s.units if u.team == team] + [u for u in s.units if u.team == enemy]
    for i, u in enumerate(order):
        own = u.team == team
        seen = own or (u.alive and u.field in vis)
        row = units[i]
        row[0] = 1.0 if u.alive else 0.0
        row[1] = 1.0 if seen else 0.0
        o = 2
        if seen and u.alive:
            row[o + int(u.field)] = 1.0
        o += N_FIELDS
        dyn = [u.hp / 3 if seen else 0.0, u.spent / 10000, (u.unspent / 2000) if own else 0.0,
               level(u.xp_earned, cfg) / 18, 1.0 if s.tick >= u.flash_ready else 0.0,
               (1.0 if s.tick >= u.tp_ready else 0.0) if u.champ.tp else -1.0,
               max(0, u.respawn_tick - s.tick) / 20 if not u.alive else 0.0,
               u.kills / 10, u.deaths / 10, 1.0 if (seen and game.is_forward(s, u)) else 0.0,
               max(0, u.red_until - s.tick) / cfg.jungle.buff if seen else 0.0,
               max(0, u.blue_until - s.tick) / cfg.jungle.buff if seen else 0.0]
        row[o:o + 12] = dyn
        o += 12
        c = u.champ
        row[o:o + 10] = [c.tf / 5, c.du / 5, c.ga / 5, c.wc / 5, c.eng / 5, c.dis / 5, c.dur / 5, c.reach / 5,
                         c.var / 5, c.poke / 5]
        o += 10
        row[o + ROLES.index(c.role)] = 1.0
        o += 5
        if own:
            row[o:o + 4] = [1.0 if u.lurk_tick == s.tick - 1 else 0.0, 1.0 if u.hover_tick == s.tick else 0.0,
                            1.0 if u.fought else 0.0, 1.0 if u.escaped else 0.0]

    ts, es = s.teams[team], s.teams[enemy]
    glob = [s.tick / game.cfg.time.time_cap] + [1.0 if int(s.phase) == p else 0.0 for p in range(3)]
    glob += [ts.drakes / 4, es.drakes / 4, float(ts.soul), float(es.soul),
             float(s.baron_active(team)), float(s.baron_active(enemy)), float(s.elder_active(team)),
             float(s.elder_active(enemy)), ts.grubs / 6, es.grubs / 6, float(ts.herald), float(es.herald)]
    glob += _structure_vec(s, team)
    glob += [ts.ward_charges / 2, ts.sweep_charges / 2, float(s.first_blood),
             float(s.drake.alive), float(s.baron.alive), (s.drake.kind == "elder") * 1.0,
             (s.baron.kind == "baron") * 1.0, 1.0 if team == Team.BLUE else -1.0]
    comp = [x for u in order for x in (u.champ.ap, u.champ.cc / 5, u.champ.ccv / 5)]
    comp += [game.ap_share(s, team), game.ap_share(s, enemy), game.mix_mult(s, team), game.mix_mult(s, enemy)]
    obs = np.concatenate([fields.ravel(), units.ravel(), np.asarray(glob, dtype=np.float32),
                          mem.features(s, team, vis, cfg), np.asarray(comp, dtype=np.float32),
                          np.asarray([x for u in order for x in ((u.champ.ench - 1) / 4, u.champ.burst / 5,
                                                                 u.champ.range / 5)], dtype=np.float32),
                          np.asarray([(u.champ.sus - 1) / 4 for u in order], dtype=np.float32)])
    return obs, units[:5].copy()


def masks(game: Game, s: GameState, team: Team) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mask [5, N_ACTIONS] bool, deciding [5] bool, stance decision [5] bool) for the own units in uid order.
    Every legal move is legal with every stance, so the stance head needs no mask."""
    m = np.zeros((5, N_ACTIONS), dtype=bool)
    dec = np.zeros(5, dtype=bool)
    deciding = set(game.deciding_units(s))
    for i, u in enumerate(x for x in s.units if x.team == team):
        if u.uid not in deciding:
            m[i, 0] = True              # dummy, ignored
            continue
        dec[i] = True
        legal = game.legal_moves_base(s, u) if s.phase == Phase.MOVE else game.legal_actions(s, u.uid)
        for c in legal:
            m[i, cmd_index(c)] = True
    sdec = dec & (s.phase == Phase.MOVE)
    return m, dec, sdec


def potential(game: Game, s: GameState, team: Team) -> float:
    """Shaping potential = the time-limit payoff from `team`'s view (bounded, potential-based, so the optimum
    is unchanged; it pays progress toward the nexus as it happens instead of only at the end)."""
    pb = game.time_limit_payoff(s)
    return pb if team == Team.BLUE else -pb


SOLO_GOLD_SCALE = 20000.0     # solo potential unit: gold / 20k (same scale as payoff.gold_scale)
SOLO_DEATH_GOLD = 400.0       # a death counts as this much own gold lost (kill gold + respawn time)


def solo_potential(game: Game, s: GameState, team: Team) -> np.ndarray:
    """Per own unit (obs order): own economy (item gold + level gold above L1, as in Game.team_value) minus a
    death price, in gold / 20k, as the deviation from the team mean. Sums to 0 over the team, so team-spirit
    shaping built from it (research rec. 3) only moves credit between teammates, never the team's reward."""
    cfg = game.cfg
    l1 = level_gold(1, cfg)
    phi = np.array([u.earned - u.xp_earned + level_gold(level(u.xp_earned, cfg), cfg) - l1 - SOLO_DEATH_GOLD * u.deaths
                    for u in s.units if u.team == team], dtype=np.float32) / SOLO_GOLD_SCALE
    return phi - phi.mean()


# ------------------------------------------------------------------ single env (learner vs opponent)
@dataclass
class StepOut:
    obs: np.ndarray
    units: np.ndarray
    mask: np.ndarray
    deciding: np.ndarray
    sdec: np.ndarray            # [5] units that also choose a stance now (move phase)
    reward: float
    done: bool
    info: dict
    opp_id: int = -1            # league: -1 scripted opponent, 0 current net (self-play), k >= 1 snapshot k
    opp: tuple | None = None    # net opponent: (obs, units, mask, deciding, sdec) of the opponent team
    teach: np.ndarray | None = None   # anchor: [2, 5] teacher command / stance index per own unit, -1 = no label
    ureward: np.ndarray | None = None  # [5] solo shaping per own unit (gamma*phi_i' - phi_i of solo_potential)


LEAGUE_KINDS = ("self", "snap", "heur", "heur2")      # heur2 = GroupHeuristicAgent (groups, backports, sieges)


class MacroEnv:
    """The learner plays one team (random side each game) against a scripted opponent, or in "league" mode
    against a mix of the current net (self-play), older snapshots and the heuristic, drawn per game. Net
    opponents are run by the trainer (batched on the GPU): this env hands out their observation in
    StepOut.opp and takes their actions in step()."""

    def __init__(self, opponent: str = "heuristic", seed: int = 0, shaping: float = 1.0, gamma: float = 0.9975,
                 random_teams: bool = True, mix: tuple[float, ...] = (0.5, 0.35, 0.15),
                 anchor: tuple[int, frozenset] | None = None, champ_rand: float = 0.0):
        self.game = Game(load_config())
        self.champ_rand = champ_rand        # chance per pick of fully random champion stats (generalization)
        # anchor (DAgger-style): the lane teacher labels the learner's own states until tick anchor[0] for the
        # roles in anchor[1]; the trainer adds a small cross-entropy toward these labels
        self.anchor = anchor
        self.teach_rng = random.Random(seed + 77)
        self.snap_w: tuple[float, ...] | None = None   # league: PFSP weights per snapshot id (None = uniform)
        self.random_teams = random_teams    # random champions per role and side each game (else config teams)
        self.opp_kind = opponent
        self.rng = random.Random(seed)
        self.shaping = shaping
        self.gamma = gamma          # must match the learner's gamma, else shaping changes the optimum
        self.s: GameState | None = None
        self.opp_eps = 0.0                  # curriculum: share of random opponent commands (set by the trainer)
        self.mix = mix                      # league: P(self-play), P(snapshot), P(heuristic)
        self.snap_ids: tuple[int, ...] = ()  # league: snapshot ids the trainer holds (set by the trainer)
        self.opp_id = -1
        self.opp_kind_now = opponent

    def _opp(self):
        """Draw this game's opponent: a scripted agent, or None for a net opponent (self.opp_id >= 0)."""
        self.opp_id = -1
        self.opp_kind_now = self.opp_kind
        if self.opp_kind == "league":
            weights = tuple(self.mix) + (0.0,) * (len(LEAGUE_KINDS) - len(self.mix))
            kind = self.rng.choices(LEAGUE_KINDS, weights=weights)[0]
            if kind == "snap" and not self.snap_ids:
                kind = "self"
            self.opp_kind_now = kind
            if kind == "self":
                self.opp_id = 0
                return None
            if kind == "snap":
                self.opp_id = self.rng.choices(self.snap_ids, weights=self.snap_w)[0] if self.snap_w \
                    else self.rng.choice(self.snap_ids)
                return None
            return GroupHeuristicAgent() if kind == "heur2" else HeuristicAgent()
        if self.opp_kind != "heuristic":
            return RandomAgent()
        return NoisyAgent(HeuristicAgent(), self.opp_eps) if self.opp_eps > 0 else HeuristicAgent()

    def reset(self) -> StepOut:
        teams = self.game.draft_random(self.rng, self.champ_rand) if self.random_teams else None
        self.s = self.game.initial_state(teams)
        self.team = Team(self.rng.randrange(2))
        self.mem = Memory()
        self.opp_mem = Memory()
        self.opp = self._opp()
        self.teacher = GroupHeuristicAgent(group_minute=99) if self.anchor else None
        self.phi = potential(self.game, self.s, self.team)
        self._advance_opponent_only()
        self.uphi = solo_potential(self.game, self.s, self.team)
        return self._out(0.0, False, {})

    def _advance_opponent_only(self) -> None:
        """Skip steps where only the scripted opponent decides (e.g. all learner units dead). A net opponent
        cannot act here, so such steps go to the trainer with an empty learner decision."""
        while self.opp is not None and not self.s.terminal:
            uids = self.game.deciding_units(self.s)
            if any(self.s.units[u].team == self.team for u in uids):
                return
            cmds = self.opp.act(self.game, self.s, uids, self.rng)
            self.game.apply(self.s, cmds, self.rng)

    def _out(self, reward: float, done: bool, info: dict, ureward: np.ndarray | None = None) -> StepOut:
        obs, units = encode(self.game, self.s, self.team, self.mem)
        mask, dec, sdec = masks(self.game, self.s, self.team)
        opp = None
        if self.opp is None:
            o_obs, o_units = encode(self.game, self.s, self.team.other, self.opp_mem)
            opp = (o_obs, o_units) + masks(self.game, self.s, self.team.other)
        return StepOut(obs, units, mask, dec, sdec, reward, done, info, self.opp_id, opp, self._teach(dec),
                       np.zeros(5, np.float32) if ureward is None else ureward)

    def _teach(self, dec: np.ndarray) -> np.ndarray | None:
        if self.anchor is None:
            return None
        lab = np.full((2, 5), -1, dtype=np.int64)
        ticks, roles = self.anchor
        if self.s.tick >= ticks:
            return lab
        own = [u for u in self.s.units if u.team == self.team]
        uids = [u.uid for i, u in enumerate(own) if dec[i] and u.champ.role in roles]
        if not uids:
            return lab
        # the teacher sees every own deciding unit (its plan may depend on teammates), labels only `roles`
        cmds = self.teacher.act(self.game, self.s, [u.uid for i, u in enumerate(own) if dec[i]], self.teach_rng)
        for i, u in enumerate(own):
            c = cmds.get(u.uid)
            if u.uid in uids and c is not None:
                lab[0, i] = cmd_index(c)
                if isinstance(c, MoveCmd):
                    lab[1, i] = c.stance
        return lab

    def step(self, actions: np.ndarray, stances: np.ndarray | None = None,
             opp_actions: np.ndarray | None = None, opp_stances: np.ndarray | None = None) -> StepOut:
        s, g = self.s, self.game
        uids = g.deciding_units(s)
        cmds = {}
        for team, acts, sts in ((self.team, actions, stances), (self.team.other, opp_actions, opp_stances)):
            if team != self.team and self.opp is not None:
                continue
            for i, u in enumerate(x for x in s.units if x.team == team):
                if u.uid in uids:
                    cmds[u.uid] = decode(int(acts[i]), u.field, 1 if sts is None else int(sts[i]))
        if self.opp is not None:
            cmds.update(self.opp.act(g, s, [u for u in uids if s.units[u].team != self.team], self.rng))
        g.apply(s, cmds, self.rng)
        self._advance_opponent_only()
        phi = potential(g, s, self.team)
        # potential-based shaping F = gamma * phi' - phi (Ng et al. 1999). The undiscounted phi' - phi paid
        # the lead back only at the end, discounted -> the agent learned to delay the end (v6 run, 2026-12-16)
        old_phi = self.phi
        reward = self.shaping * (self.gamma * phi - old_phi)
        self.phi = phi
        old_uphi = self.uphi
        if not s.terminal:
            self.uphi = solo_potential(g, s, self.team)
            ureward = self.gamma * self.uphi - old_uphi
        else:
            ureward = -old_uphi                  # solo phi(terminal) = 0, like the team potential
        if s.terminal:
            ret = s.returns[self.team]
            info = {"return": ret, "win": float(s.winner == self.team), "ticks": s.tick, "nexus": s.winner is not None,
                    "opp": self.opp_kind_now, "opp_id": self.opp_id}
            reward = ret - self.shaping * old_phi   # terminal: true payoff, phi(terminal) = 0
            out = self.reset()
            return StepOut(out.obs, out.units, out.mask, out.deciding, out.sdec, reward, True, info, out.opp_id, out.opp,
                           out.teach, ureward)
        return self._out(reward, False, {}, ureward)


# ------------------------------------------------------------------ parallel vector env
def _worker(conn, n_envs: int, opponent: str, seed: int, shaping: float, gamma: float,
            random_teams: bool = True, mix: tuple[float, ...] = (0.5, 0.35, 0.15), anchor=None,
            champ_rand: float = 0.0) -> None:
    envs = [MacroEnv(opponent, seed * 1000 + i, shaping, gamma, random_teams, mix, anchor, champ_rand)
            for i in range(n_envs)]
    outs = [e.reset() for e in envs]
    conn.send(outs)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        if isinstance(msg, tuple) and msg[0] == "eps":    # takes effect at each env's next reset
            for e in envs:
                e.opp_eps = msg[1]
            conn.send(None)
            continue
        if isinstance(msg, tuple) and msg[0] == "snaps":  # snapshot ids for the next opponent draws
            for e in envs:
                e.snap_ids = tuple(msg[1])
                e.snap_w = tuple(msg[2]) if len(msg) > 2 and msg[2] is not None else None
            conn.send(None)
            continue
        outs = [e.step(*m) for e, m in zip(envs, msg)]
        conn.send(outs)


class VecEnv:
    """n_workers processes x envs_per_worker environments, stepped in lockstep."""

    def __init__(self, n_workers: int = 8, envs_per_worker: int = 8, opponent: str = "heuristic",
                 seed: int = 0, shaping: float = 1.0, gamma: float = 0.9975, random_teams: bool = True,
                 mix: tuple[float, ...] = (0.5, 0.35, 0.15), anchor: tuple[int, frozenset] | None = None,
                 champ_rand: float = 0.0):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, envs_per_worker, opponent, seed + w, shaping, gamma, random_teams, mix, anchor,
                                                   champ_rand),
                            daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.n = n_workers * envs_per_worker
        self.epw = envs_per_worker
        self.last = [o for c in self.conns for o in c.recv()]

    def _stack(self, outs: list[StepOut]):
        return (np.stack([o.obs for o in outs]), np.stack([o.units for o in outs]),
                np.stack([o.mask for o in outs]), np.stack([o.deciding for o in outs]), np.stack([o.sdec for o in outs]),
                np.array([o.reward for o in outs], dtype=np.float32), np.array([o.done for o in outs]),
                [o.info for o in outs])

    def current(self):
        return self._stack(self.last)

    def teach(self) -> np.ndarray | None:
        """[n, 2, 5] anchor labels of the current step (None without anchor)."""
        if self.last[0].teach is None:
            return None
        return np.stack([o.teach for o in self.last])

    def urewards(self) -> np.ndarray:
        """[n, 5] solo shaping per own unit of the last step (team spirit)."""
        return np.stack([o.ureward for o in self.last])

    def step(self, actions: np.ndarray, stances: np.ndarray, opp_actions: np.ndarray | None = None,
             opp_stances: np.ndarray | None = None):
        if opp_actions is None:
            opp_actions = opp_stances = [None] * self.n
        for w, c in enumerate(self.conns):
            sl = slice(w * self.epw, (w + 1) * self.epw)
            c.send(list(zip(actions[sl], stances[sl], opp_actions[sl], opp_stances[sl])))
        self.last = [o for c in self.conns for o in c.recv()]
        return self._stack(self.last)

    def set_snapshots(self, ids: list[int], weights: list[float] | None = None) -> None:
        for c in self.conns:
            c.send(("snaps", list(ids), weights))
        for c in self.conns:
            c.recv()

    def set_opp_eps(self, eps: float) -> None:
        for c in self.conns:
            c.send(("eps", eps))
        for c in self.conns:
            c.recv()

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=5)
