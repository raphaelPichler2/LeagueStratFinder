"""Interactive session used by the local web UI: watch AI matches, take over one side at any point.

Every decision point (tick, phase) is stored as a snapshot, so the UI can scrub back and forth
and branch off ("ab hier selbst spielen") from any earlier point.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .agents import Agent, GroupHeuristicAgent, HeuristicAgent, RandomAgent
from . import rules
from .engine import Command, Game
from .mapgraph import FIELD_LABEL, Field, Team, map_meta
from .render import TEAM_LABEL, cmd_label, clock
from .state import GameState, Phase

AGENTS: dict[str, Any] = {
    "heuristic": lambda: HeuristicAgent("farm"),
    "heuristic_gank": lambda: HeuristicAgent("gank"),
    "heuristic_invade": lambda: HeuristicAgent("invade"),
    "heuristic_group": lambda: GroupHeuristicAgent(),
    "random": RandomAgent,
}


@dataclass
class Frame:
    state: GameState                 # state at the decision point (before the commands)
    rng_state: Any
    cmds: dict[int, Command] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)


class Session:
    def __init__(self, game: Game, blue: str, red: str, seed: int, human: Team | None = None,
                 random_teams: bool = False):
        self.game = game
        self.agent_names = {Team.BLUE: blue, Team.RED: red}
        self.agents: dict[Team, Agent] = {t: AGENTS[n]() for t, n in self.agent_names.items()}
        self.human = human
        self.seed = seed
        self.rng = random.Random(seed)
        # random draft like in training (one champion per role and side from both config teams), seeded
        teams = game.draft_random(random.Random(seed + 99991)) if random_teams else None
        self.state = game.initial_state(teams)
        self.state.events.clear()
        self.frames: list[Frame] = []

    # ------------------------------------------------------------ stepping
    def _ai_cmds(self, team: Team) -> dict[int, Command]:
        uids = [u for u in self.game.deciding_units(self.state) if self.state.units[u].team == team]
        return self.agents[team].act(self.game, self.state, uids, self.rng)

    def step(self, human_cmds: dict[int, Command] | None = None) -> None:
        """Advance one decision point. The human team's commands must be given if a human plays."""
        s = self.state
        if s.terminal:
            return
        frame = Frame(state=s.clone(), rng_state=self.rng.getstate())
        cmds: dict[int, Command] = {}
        for t in Team:
            if t == self.human:
                need = [u for u in self.game.deciding_units(s) if s.units[u].team == t]
                given = human_cmds or {}
                missing = [u for u in need if u not in given]
                if missing:
                    raise ValueError(f"missing commands for {missing}")
                cmds.update({u: given[u] for u in need})
            else:
                cmds.update(self._ai_cmds(t))
        s.events.clear()
        self.game.apply(s, cmds, self.rng)
        frame.cmds = cmds
        frame.events = list(s.events)
        self.frames.append(frame)

    def run_ai_until_human(self, max_steps: int = 10_000) -> None:
        """Let the AI play until the human has to decide (or the game ends)."""
        for _ in range(max_steps):
            if self.state.terminal:
                return
            if self.human is not None and self._human_must_act():
                return
            self.step()

    def _human_must_act(self) -> bool:
        s = self.state
        return any(s.units[u].team == self.human for u in self.game.deciding_units(s))

    def take_over(self, frame_idx: int, human: Team | None) -> None:
        """Rewind to a stored decision point and continue from there (optionally as a human)."""
        if frame_idx >= len(self.frames):   # "from now on"
            self.human = human
            return
        fr = self.frames[frame_idx]
        self.state = fr.state.clone()
        self.state.events.clear()
        self.rng.setstate(fr.rng_state)
        self.frames = self.frames[:frame_idx]
        self.human = human

    # ------------------------------------------------------------ views
    def view(self, s: GameState, team_view: Team | None) -> dict[str, Any]:
        """JSON view of a state, fog-of-war filtered for team_view (None = everything)."""
        g = self.game
        visible = g.vision(s, team_view) if team_view is not None else set(Field)
        units = []
        for u in s.units:
            hidden = team_view is not None and u.team != team_view and (not u.alive or u.field not in visible)
            d = {"uid": u.uid, "team": int(u.team), "name": u.champ.name, "hidden": hidden,
                 "alive": u.alive, "respawn": u.respawn_tick, "kills": u.kills, "deaths": u.deaths, "assists": u.assists, "cs": round(u.cs),
                 "smite": u.champ.smite, "role": u.champ.role,
                 "level": rules.level(u.xp_earned, g.cfg), "has_tp": bool(u.champ.tp),
                 "streak": u.streak, "bounty": round(g.kill_value(u)),
                 "stats": {k: getattr(u.champ, k) for k in ("tf", "du", "ga", "wc", "eng", "dis", "dur", "reach", "var", "poke")}}
            if not hidden or not u.alive:
                d.update(field=int(u.field), hp=round(u.hp, 2), forward=g.is_forward(s, u), flash_ready=u.flash_ready, red=max(0, u.red_until - s.tick), blue=max(0, u.blue_until - s.tick),
                         tp_ready=u.tp_ready if u.champ.tp else None)
            if team_view is None or u.team == team_view:
                # hidden intentions: only visible to the own team (or with reveal)
                d.update(spent=round(u.spent), unspent=round(u.unspent),
                         lurk=u.alive and u.lurk_tick >= s.tick - 1 and u.field == u.start_field,
                         hover=u.alive and u.hover_tick == s.tick)
            units.append(d)
        lanes = []
        for i, ls in enumerate(s.lanes):
            lanes.append({"active": ls.active, "pos": ls.pos, "blue": ls.blue, "red": ls.red,
                          "transit": [[list(p) for p in ls.transit[t]] for t in Team]})
        wards = [{"field": int(f), "team": int(t)} for t in Team for f in s.teams[t].wards
                 if team_view is None or t == team_view or f in visible]
        st = s.structures
        return {
            "tick": s.tick, "clock": clock(s.tick, g.cfg), "phase": int(s.phase),
            "terminal": s.terminal, "winner": None if s.winner is None else int(s.winner),
            "returns": list(s.returns),
            "units": units, "lanes": lanes, "wards": wards,
            "visible": sorted(int(f) for f in visible),
            "outer": [[round(h, 1) for h in t] for t in st.outer_hp],
            "inner": [[round(h, 1) for h in t] for t in st.inner_hp],
            "base": [[round(h, 1) for h in t] for t in st.base_hp],
            "inhib": [[round(h, 1) for h in t] for t in st.inhib_hp],
            "inhib_respawn": st.inhib_respawn_tick,
            "ntower": [[round(h, 1) for h in t] for t in st.nexus_tower_hp],
            "nexus": [round(h, 1) for h in st.nexus_hp],
            "drake": {"alive": s.drake.alive, "hp": round(s.drake.hp, 2), "spawn": s.drake.spawn_tick, "kind": s.drake.kind},
            "baron": {"alive": s.baron.alive, "hp": round(s.baron.hp, 2), "spawn": s.baron.spawn_tick, "kind": s.baron.kind},
            "scuttle": {int(f): t for f, t in s.scuttle.items()},
            "teams": [{"drakes": ts.drakes, "soul": ts.soul, "baron": s.baron_active(Team(i)),
                       "grubs": ts.grubs, "herald": ts.herald, "elder": s.elder_active(Team(i)),
                       "wards": ts.ward_charges if team_view in (None, Team(i)) else None,
                       "sweeps": ts.sweep_charges if team_view in (None, Team(i)) else None,
                       "gold": round(sum(u.earned - u.xp_earned for u in s.team_units(Team(i))))   # gold only, XP shows as level
                       if team_view in (None, Team(i)) else None}
                      for i, ts in enumerate(s.teams)],
            "camps": {str(int(q)): t for q, t in s.camps.items()} if team_view is None else
                     {str(int(q)): t for q, t in s.camps.items() if q in visible},
        }

    def _filter_events(self, events: list[str], s_before: GameState, s_after: GameState,
                       team_view: Team | None) -> list[str]:
        if team_view is None:
            return events
        g = self.game
        visible = g.vision(s_before, team_view) | g.vision(s_after, team_view)
        hidden_fields = [FIELD_LABEL[f] for f in Field if f not in visible]
        hidden_names = [u.champ.name for u in s_after.units if u.team != team_view
                        and s_after.units[u.uid].field not in visible and s_before.units[u.uid].field not in visible]
        out = []
        for e in events:
            if any(e.startswith(h + ":") for h in hidden_fields):
                continue
            if any(n in e for n in hidden_names) and not any(u.champ.name in e for u in s_after.team_units(team_view)):
                continue
            out.append(e)
        return out

    def snapshot(self, team_view: Team | None) -> dict[str, Any]:
        """Current state plus history and, if the human must act, the legal commands."""
        s = self.state
        history = []
        for i, fr in enumerate(self.frames):
            after = self.frames[i + 1].state if i + 1 < len(self.frames) else s
            cmds = {str(uid): cmd_label(c, fr.state.units[uid].field) for uid, c in fr.cmds.items()
                    if team_view is None or fr.state.units[uid].team == team_view}
            history.append({"tick": fr.state.tick, "phase": int(fr.state.phase), "cmds": cmds,
                            "events": self._filter_events(fr.events, fr.state, after, team_view),
                            "view": self.view(fr.state, team_view)})
        legal: dict[str, list[dict[str, Any]]] = {}
        if self.human is not None and not s.terminal:
            for uid in self.game.deciding_units(s):
                u = s.units[uid]
                if u.team == self.human:
                    legal[str(uid)] = [{"idx": i, "label": cmd_label(c, u.field)}
                                       for i, c in enumerate(self.game.legal_actions(s, uid))]
        return {
            "human": None if self.human is None else int(self.human),
            "agents": {TEAM_LABEL[t]: n for t, n in self.agent_names.items()},
            "seed": self.seed,
            "fields": {str(int(f)): n for f, n in FIELD_LABEL.items()},
            "map": map_meta(self.game.cost, self.game.pdist),
            "phase_names": ["Bewegung + Haltung", "(unbenutzt)", "Farmen"],
            "current": self.view(s, team_view),
            "history": history,
            "legal": legal,
        }

    def human_step(self, choice: dict[str, int]) -> None:
        s = self.state
        cmds: dict[int, Command] = {}
        for uid in self.game.deciding_units(s):
            if s.units[uid].team == self.human:
                legal = self.game.legal_actions(s, uid)
                cmds[uid] = legal[int(choice[str(uid)])]
        self.step(cmds)
        self.run_ai_until_human()

    @property
    def phase(self) -> Phase:
        return self.state.phase
