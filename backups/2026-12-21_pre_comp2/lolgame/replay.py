"""Play a match between two agents and record it as a JSON replay."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agents import Agent
from .engine import Command, Game
from .mapgraph import FIELD_LABEL, Team
from .render import cmd_label
from .state import GameState


def play_match(game: Game, blue: Agent, red: Agent, seed: int = 0,
               record: bool = True, max_steps: int = 10_000, teams=None) -> tuple[GameState, dict[str, Any] | None]:
    rng = random.Random(seed)
    s = game.initial_state(teams)
    frames: list[dict[str, Any]] = []
    for _ in range(max_steps):
        if s.terminal:
            break
        uids = game.deciding_units(s)
        cmds: dict[int, Command] = {}
        cmds.update(blue.act(game, s, [u for u in uids if s.units[u].team == Team.BLUE], rng))
        cmds.update(red.act(game, s, [u for u in uids if s.units[u].team == Team.RED], rng))
        before = s.to_dict() if record else None
        labels = {str(uid): cmd_label(c, s.units[uid].field) for uid, c in cmds.items()}
        s.events.clear()
        game.apply(s, cmds, rng)
        if record:
            frames.append({"tick": before["tick"], "phase": before["phase"], "state": before,
                           "cmds": labels, "events": list(s.events)})
    if not s.terminal:
        raise RuntimeError("match did not terminate")
    replay = None
    if record:
        replay = {
            "version": 1,
            "seed": seed,
            "fields": {str(int(f)): name for f, name in FIELD_LABEL.items()},
            "champions": [asdict(u.champ) | {"uid": u.uid, "team": int(u.team)} for u in s.units],
            "frames": frames,
            "final": s.to_dict(),
            "returns": list(s.returns),
        }
    return s, replay


def save_replay(replay: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(replay, f, ensure_ascii=False, separators=(",", ":"))
