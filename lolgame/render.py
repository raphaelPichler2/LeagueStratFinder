"""Text rendering of states and commands (German labels, like the rules doc)."""

from __future__ import annotations

from .config import Config
from .engine import STANCE_LABEL, Command, FarmCmd, Game, MoveCmd
from .mapgraph import FIELD_LABEL, Field, Lane, Team, lane_field
from .state import GameState, Phase

FARM_LABEL = {
    FarmCmd.FARM: "Farmen", FarmCmd.PUSH: "Pushen", FarmCmd.NO_FARM: "Nicht farmen",
    FarmCmd.HIT_STRUCTURE: "Turm schlagen", FarmCmd.HIT_OBJECTIVE: "Objective schlagen",
    FarmCmd.RECALL: "Recall", FarmCmd.LURK: "Im Busch lauern",
}
PHASE_LABEL = {Phase.MOVE: "Phase 1 Bewegung", Phase.COMBAT: "(unbenutzt)", Phase.FARM: "Phase 2 Farmen"}
TEAM_LABEL = {Team.BLUE: "Blau", Team.RED: "Rot"}


def cmd_label(cmd: Command, current: Field | None = None) -> str:
    if isinstance(cmd, MoveCmd):
        if cmd.tp:
            return f"Teleport -> {FIELD_LABEL[cmd.dest]} · {STANCE_LABEL[cmd.stance]}"
        if cmd.hover:
            return f"Bleiben + Collapse bereit · {STANCE_LABEL[cmd.stance]}"
        base = "Bleiben" if cmd.dest == current else f"Gehen -> {FIELD_LABEL[cmd.dest]}"
        if cmd.ward:
            base += " + Ward"
        if cmd.sweep:
            base += " + Sweep"
        return f"{base} · {STANCE_LABEL[cmd.stance]}"
    return FARM_LABEL[cmd]


def clock(tick: int, cfg: Config) -> str:
    secs = int(tick * cfg.time.tick_seconds)
    return f"{secs // 60}:{secs % 60:02d}"


def render_state(game: Game, s: GameState, team_view: Team | None = None) -> str:
    """Full state (team_view=None) or roughly what one team knows."""
    cfg = game.cfg
    lines: list[str] = []
    lines.append(f"=== Tick {s.tick} ({clock(s.tick, cfg)}) · {PHASE_LABEL[s.phase]} ===")
    for t in Team:
        ts = s.teams[t]
        baron = f", Baron bis Tick {ts.baron_until}" if s.baron_active(t) else ""
        gold = sum(u.earned for u in s.team_units(t))
        lines.append(f"{TEAM_LABEL[t]:4}: Gold {gold:7.0f} · Drakes {ts.drakes}{' (Soul)' if ts.soul else ''}"
                     f" · Wards {ts.ward_charges} · Sweep {ts.sweep_charges}{baron}")
    st = s.structures
    for lane in Lane:
        ls = s.lanes[lane]
        front = f"Front {FIELD_LABEL[lane_field(lane, ls.pos)]:<10} {ls.blue:>2}:{ls.red:<2}" if ls.active else "noch keine Welle"
        lines.append(f"{lane.name:<3} {front} · T1 B {st.outer_hp[0][lane]:.1f} R {st.outer_hp[1][lane]:.1f}"
                     f" · T2 B {st.inner_hp[0][lane]:.1f} R {st.inner_hp[1][lane]:.1f}"
                     f" · T3 B {st.base_hp[0][lane]:.1f} R {st.base_hp[1][lane]:.1f}"
                     f" · Inhib B {st.inhib_hp[0][lane]:.1f} R {st.inhib_hp[1][lane]:.1f}")
    lines.append(f"Nexus B {st.nexus_hp[0]:.1f} R {st.nexus_hp[1]:.1f} · "
                 f"Drake {'lebt ' + format(s.drake.hp, '.2f') if s.drake.alive else 'Spawn Tick ' + str(s.drake.spawn_tick)} · "
                 f"Baron {'lebt ' + format(s.baron.hp, '.2f') if s.baron.alive else 'Spawn Tick ' + str(s.baron.spawn_tick)}")
    visible = game.vision(s, team_view) if team_view is not None else None
    lines.append("Felder:")
    for f in Field:
        parts = []
        for t in Team:
            us = [u for u in s.units_in(f, t)]
            if visible is not None and t != team_view and f not in visible:
                continue
            if us:
                parts.append(f"{TEAM_LABEL[t]}[" + ", ".join(
                    f"{u.champ.name} {u.hp / 3:.0%}{' vorne' if game.is_forward(s, u) else ''}" for u in us) + "]")
        wards = [TEAM_LABEL[t] for t in Team if f in s.teams[t].wards
                 and (team_view is None or t == team_view)]
        if parts or wards:
            w = f"  (Ward {', '.join(wards)})" if wards else ""
            lines.append(f"  {FIELD_LABEL[f]:<14} " + " ".join(parts) + w)
    dead = [u for u in s.units if not u.alive]
    if dead:
        lines.append("Tot: " + ", ".join(f"{u.champ.name} (Respawn Tick {u.respawn_tick})" for u in dead))
    lines.append("Einheiten:")
    for u in s.units:
        if team_view is not None and u.team != team_view:
            continue
        lines.append(f"  {u.uid} {u.champ.name:<9} {TEAM_LABEL[u.team]:<4} {FIELD_LABEL[u.field]:<14} "
                     f"HP {u.hp / 3:4.0%} · spent {u.spent:6.0f} · unspent {u.unspent:5.0f} · K/D/A {u.kills}/{u.deaths}/{u.assists}")
    return "\n".join(lines)
