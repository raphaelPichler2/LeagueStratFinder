"""Lurking in bushes, collapsing into a neighbouring fight, push fatigue (v5 step 3)."""
import random

import pytest

from lolgame import FarmCmd, Field, Game, MoveCmd, Phase, load_config
from lolgame.engine import ALL_IN, SAFE
from lolgame.mapgraph import NEIGHBORS


@pytest.fixture()
def game():
    return Game(load_config())


def _place(game, positions, tick=20):
    """State in MOVE phase with the given units placed (others stay in base), no waves."""
    s = game.initial_state()
    s.tick = tick
    for uid, f in positions.items():
        s.units[uid].field = f
        s.units[uid].start_field = f
    for ls in s.lanes:
        ls.active = False
    s.vision_start = [game.vision(s, t) for t in (0, 1)]
    return s


def _stay(game, s, extra=None):
    cmds = {uid: MoveCmd(s.units[uid].field) for uid in game.deciding_units(s)}
    cmds.update(extra or {})
    return cmds


def test_lurk_needs_no_enemy_vision(game):
    s = _place(game, {1: Field.GROMP_B})
    s.phase = Phase.FARM
    assert FarmCmd.LURK in game.legal_actions(s, 1)
    s.teams[1].wards[Field.GROMP_B] = s.tick + 5
    assert FarmCmd.LURK not in game.legal_actions(s, 1)


def test_ambush_beats_walking_in(game):
    """Vi lurks in a river field, Sylas walks in: ambush with surprise and a flee malus."""
    river = Field.PIXEL_TOP                  # neighbour of Mid Mitte, no vision of red there
    trapped = 0
    for seed in range(40):
        s = _place(game, {1: river, 7: Field.MID_M})
        rng = random.Random(seed)
        s.phase = Phase.FARM
        game.apply(s, {uid: (FarmCmd.LURK if uid == 1 else FarmCmd.NO_FARM) for uid in game.deciding_units(s)}, rng)
        assert s.units[1].lurk_tick == s.tick - 1
        game.apply(s, _stay(game, s, {1: MoveCmd(river, stance=SAFE), 7: MoveCmd(river, stance=SAFE)}), rng)
        trapped += any("Hinterhalt" in e for e in s.events)
    assert trapped == 40


def test_collapse_joins_from_round_two(game):
    """Orianna and Sylas fight in Mid Mitte; Vi hovers next door and joins."""
    nb = next(f for f in NEIGHBORS[Field.MID_M] if not f.name.startswith("BASE"))
    joined = 0
    for seed in range(40):
        s = _place(game, {2: Field.MID_M, 7: Field.MID_M, 1: nb})
        rng = random.Random(seed)
        game.apply(s, _stay(game, s, {1: MoveCmd(nb, hover=True), 2: MoveCmd(Field.MID_M, stance=ALL_IN),
                                      7: MoveCmd(Field.MID_M, stance=ALL_IN)}), rng)
        if any("Vi joint" in e for e in s.events):
            joined += 1
            assert s.units[1].fought and s.units[1].field in (Field.MID_M, nb, Field.BASE_B)
        else:
            assert s.units[1].field == nb
            assert game.legal_actions(s, 1) == [FarmCmd.NO_FARM]
    assert joined > 10


def test_push_fatigue_lowers_power(game):
    s = _place(game, {2: Field.MID_M})
    u = s.units[2]
    fresh = game._side_power(s, [u], "du")
    u.pushed_tick = s.tick - 1
    assert game._side_power(s, [u], "du") == pytest.approx(fresh * (1 - game.cfg.stance.push_fatigue))



def test_terrain_corridor_and_pit_make_escapes_harder():
    from lolgame import Game, load_config
    from lolgame.mapgraph import TERRAIN, Team
    game = Game(load_config())
    fc = game.cfg.fight
    s = game.initial_state()
    assert TERRAIN[Field.GROMP_B] == "corridor" and TERRAIN[Field.DRAKE] == "pit" and TERRAIN[Field.MID_M] == "open"
    assert game._terrain_escape(s, Field.WOLVES_R, Team.BLUE) == -fc.corridor_escape
    assert game._terrain_escape(s, Field.MID_M, Team.BLUE) == 0.0
    s.tick = 30
    s.teams[Team.RED].last_obj_field, s.teams[Team.RED].last_obj_tick = Field.DRAKE, 29
    assert game._terrain_escape(s, Field.DRAKE, Team.RED) == -fc.pit_escape
    assert game._terrain_escape(s, Field.DRAKE, Team.BLUE) == 0.0


def test_recall_is_interrupted_by_any_damage(game):
    """Raphi: a recall only completes if the unit took no damage this tick - a tower shot interrupts it."""
    s = _place(game, {1: Field.MID_R1, 2: Field.GROMP_B})
    s.phase = Phase.FARM
    cmds = {uid: FarmCmd.NO_FARM for uid in game.deciding_units(s)}
    cmds[1] = cmds[2] = FarmCmd.RECALL
    game.apply(s, cmds, random.Random(0))
    assert s.units[2].field == Field.BASE_B                      # untouched: recall completes
    assert s.units[1].field == Field.MID_R1 and s.units[1].hit_tick == s.tick - 1 or not s.units[1].alive
    assert any("unterbrochen" in e for e in s.events) or not s.units[1].alive


def test_objective_left_alone_resets_to_full_hp():
    game = Game(load_config())
    s = game.initial_state()
    s.drake.alive, s.drake.kind, s.drake.hp, s.drake.max_hp = True, "drake", 0.5, 6.0
    rng = random.Random(0)
    for _ in range(2):                                 # one tick: move + farm, nobody hits the drake
        game.apply(s, {u: game.legal_actions(s, u)[0] for u in game.deciding_units(s)}, rng)
    assert s.drake.hp == s.drake.max_hp == game._obj_max_hp(s, s.drake) > 0.5


def test_objective_bounty_counts_gold_only_and_waits_for_14_minutes():
    """Raphi 2026-12-18: comeback bounty only on the GOLD deficit (as in League), from 14:00, after 60 s behind."""
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    game = Game(load_config())
    bc = game.cfg.bounty
    s = game.initial_state()
    blue = s.team_units(Team.BLUE)
    for u in s.team_units(Team.RED):
        u.earned += 10_000                       # pure XP lead: no bounty for blue
        u.xp_earned += 10_000
    s.tick = bc.objective_start + 10
    game._track_bounty(s)
    assert s.teams[Team.BLUE].behind_since < 0
    for u in s.team_units(Team.RED):
        u.earned += 1_000                        # 5000 gold lead
    game._track_bounty(s)
    before = sum(u.earned for u in blue)
    game._objective_bounty(s, Team.BLUE, "drake")
    assert sum(u.earned for u in blue) == before            # not behind long enough yet
    s.tick += bc.objective_sustain
    game._objective_bounty(s, Team.BLUE, "drake")
    gained = sum(u.earned for u in blue) - before
    assert gained == min(bc.objective_cap, bc.objective_base["drake"] + 5_000 * bc.objective_rate)
