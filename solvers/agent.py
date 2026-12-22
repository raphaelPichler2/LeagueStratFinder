"""A trained TeamPolicy as a game agent (for the viewer, evaluation and as a league opponent)."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from lolgame.engine import Command, Game
from lolgame.mapgraph import Team
from lolgame.state import GameState

from .env import Memory, decode, encode, masks
from .model import load_policy


class NetAgent:
    """Keeps one Memory per team; feed it the states of one game in order (a new game resets it by tick)."""

    def __init__(self, path: str | Path, greedy: bool = False, device: str = "cpu"):
        self.net = load_policy(path, map_location=device)
        self.net.eval()
        self.greedy = greedy
        self.mem = {Team.BLUE: Memory(), Team.RED: Memory()}

    def act(self, game: Game, s: GameState, uids: list[int], rng: random.Random) -> dict[int, Command]:
        if not uids:
            return {}
        team = s.units[uids[0]].team
        obs, units = encode(game, s, team, self.mem[team])
        mask, dec, sdec = masks(game, s, team)
        if not self.greedy:
            torch.manual_seed(rng.getrandbits(62))    # sampling follows the game rng: replays are seed-reproducible
        with torch.no_grad():
            a, st, _, _, _ = self.net.act(torch.from_numpy(obs)[None], torch.from_numpy(units)[None],
                                          torch.from_numpy(mask)[None], greedy=self.greedy,
                                          **({"with_q": False} if self.net.arch == "entity_cr" else {}))
        a, st = a[0].numpy(), st[0].numpy()
        own = [u for u in s.units if u.team == team]
        out: dict[int, Command] = {}
        for i, u in enumerate(own):
            if u.uid in uids:
                out[u.uid] = decode(int(a[i]), u.field, int(st[i]))
        return out
