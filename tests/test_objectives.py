import random

import pytest

from lolgame import Field, Game, Lane, Team, load_config
from lolgame.engine import FarmCmd
from tests.test_rules import _all_stay


@pytest.fixture
def game():
    return Game(load_config())


def test_pit_cycle_grubs_herald_baron(game):
    cfg = game.cfg
    s = game.initial_state()
    assert s.baron.kind == "grubs" and s.baron.spawn_tick == cfg.objectives.pit.grubs_spawn
    game._take_objective(s, Field.BARON, Team.BLUE)            # (pretend) first grubs
    assert s.teams[Team.BLUE].grubs == cfg.objectives.pit.grubs_count
    s.tick = cfg.objectives.pit.grubs_last_spawn
    game._take_objective(s, Field.BARON, Team.RED)
    assert s.baron.kind == "herald"
    game._take_objective(s, Field.BARON, Team.RED)
    assert s.teams[Team.RED].herald and s.baron.kind == "baron"
    assert s.baron.spawn_tick == cfg.objectives.baron.first_spawn


def test_soul_spawns_elder_and_elder_buffs_fights(game):
    cfg = game.cfg
    s = game.initial_state()
    s.teams[Team.BLUE].drakes = cfg.objectives.drake.soul_at - 1
    game._take_objective(s, Field.DRAKE, Team.BLUE)
    assert s.teams[Team.BLUE].soul and s.drake.kind == "elder"
    game._take_objective(s, Field.DRAKE, Team.RED)
    assert s.elder_active(Team.RED) and not s.elder_active(Team.BLUE)


def test_plates_pay_attackers_all_game_on_every_tower(game):
    sc = game.cfg.structures
    s = game.initial_state()
    u = s.units[5]
    u.field = Field.TOP_B1                                       # red champion at the blue top T1
    s.tick = 200                                                 # late game: plates still pay
    gold0 = u.unspent
    game._damage_structure(s, "outer", Lane.TOP, Team.BLUE, 2.0, "test")
    assert u.unspent - gold0 == pytest.approx(2 * sc.outer_gold / sc.outer_hp)
    u.field = Field.TOP_B2                                       # T2 plates
    gold0 = u.unspent
    game._damage_structure(s, "inner", Lane.TOP, Team.BLUE, 1.0, "test")
    assert u.unspent - gold0 == pytest.approx(sc.inner_gold / sc.inner_hp)


def test_first_tower_bonus_once(game):
    sc = game.cfg.structures
    s = game.initial_state()
    u = s.units[5]
    u.field = Field.TOP_B1
    s.tick = 200
    gold0 = u.unspent
    game._damage_structure(s, "outer", Lane.TOP, Team.BLUE, sc.outer_hp, "test")
    assert s.first_tower
    assert u.unspent - gold0 == pytest.approx(sc.outer_gold + sc.first_tower_gold + sc.outer_global / 5)
    u.field = Field.MID_B1
    gold0 = u.unspent
    game._damage_structure(s, "outer", Lane.MID, Team.BLUE, sc.outer_hp, "test")
    assert u.unspent - gold0 == pytest.approx(sc.outer_gold + sc.outer_global / 5)


def _jungler(s, team):
    return next(u for u in s.team_units(team) if u.champ.smite)


def test_buff_camp_takes_two_ticks_leash_one_and_gives_the_buff(game):
    cfg = game.cfg
    rng = random.Random(0)
    s = game.initial_state()
    s.tick = cfg.jungle.camps["bluebuff"].first_spawn
    j = _jungler(s, Team.BLUE)
    j.field = Field.BLUEBUFF_B
    game._apply_farm(s, {j.uid: FarmCmd.FARM}, rng)               # (each call also ends the tick)
    assert j.xp_earned == 0 and s.camp_progress[Field.BLUEBUFF_B] == [int(Team.BLUE), 1]
    game._apply_farm(s, {j.uid: FarmCmd.FARM}, rng)
    assert j.xp_earned > 0 and s.tick < j.blue_until
    assert s.camps[Field.BLUEBUFF_B] > s.tick
    # leash: a laner there makes it one tick, and only the Smite user gets paid
    s2 = game.initial_state()
    s2.tick = cfg.jungle.camps["redbuff"].first_spawn
    j2 = _jungler(s2, Team.BLUE)
    laner = next(u for u in s2.team_units(Team.BLUE) if not u.champ.smite)
    j2.field = laner.field = Field.REDBUFF_B
    game._apply_farm(s2, {j2.uid: FarmCmd.FARM, laner.uid: FarmCmd.FARM}, rng)
    assert s2.tick < j2.red_until and laner.xp_earned == 0 and j2.xp_earned > 0


def test_leaving_a_camp_resets_the_clear(game):
    rng = random.Random(0)
    s = game.initial_state()
    s.tick = game.cfg.jungle.camps["bluebuff"].first_spawn
    j = _jungler(s, Team.BLUE)
    j.field = Field.BLUEBUFF_B
    game._apply_farm(s, {j.uid: FarmCmd.FARM}, rng)
    game._apply_farm(s, {j.uid: FarmCmd.NO_FARM}, rng)
    assert Field.BLUEBUFF_B not in s.camp_progress


def test_buff_goes_to_the_enemy_on_death(game):
    s = game.initial_state()
    j = _jungler(s, Team.BLUE)
    e = s.units[5]
    j.field = e.field = Field.GROMP_B
    j.red_until = s.tick + 5
    game._kill(s, j)
    assert e.red_until == s.tick + 5 and j.red_until == -1


def test_objective_hurts_hitters_and_smite_can_steal(game):
    cfg = game.cfg
    s = game.initial_state()
    s.tick = 100                                                 # no regeneration any more
    s.drake.alive, s.drake.hp = True, 100.0
    hitters = [u for u in s.team_units(Team.BLUE)][:2]
    for u in hitters:
        u.field = Field.DRAKE
    game._apply_farm(s, {u.uid: FarmCmd.HIT_OBJECTIVE for u in hitters}, random.Random(0))
    for u in hitters:
        assert u.hp == pytest.approx(cfg.power.max_hp - cfg.objectives.drake.attacker_dmg / 2)
    # enemy jungler in the pit, no own Smite: steals with steal_prob
    steals = 0
    for seed in range(400):
        s = game.initial_state()
        s.drake.alive, s.drake.hp = True, 0.01
        hitter = next(u for u in s.team_units(Team.BLUE) if not u.champ.smite)
        hitter.field = Field.DRAKE
        _jungler(s, Team.RED).field = Field.DRAKE
        game._apply_farm(s, {hitter.uid: FarmCmd.HIT_OBJECTIVE}, random.Random(seed))
        steals += s.teams[Team.RED].drakes
    assert abs(steals / 400 - cfg.objectives.steal_prob) < 0.07


def test_kill_value_shutdown_and_death_streak(game):
    b, fc = game.cfg.bounty, game.cfg.fight
    s = game.initial_state()
    u = s.units[0]
    assert game.kill_value(u) == fc.kill_gold
    u.streak = 4
    assert game.kill_value(u) == fc.kill_gold + 3 * b.streak_gold
    u.streak, u.death_streak = 0, 10
    assert game.kill_value(u) == b.kill_gold_min


def test_scuttle_gives_gold_and_vision(game):
    cfg = game.cfg
    s = game.initial_state()
    rng = random.Random(0)
    while s.tick < cfg.objectives.scuttle.first_spawn:
        game.apply(s, _all_stay(game, s), rng)
    jgl = s.units[1]
    jgl.field = Field.DRAKE
    game.apply(s, _all_stay(game, s), rng)                      # move phase, nobody else there
    cmds = _all_stay(game, s)
    assert FarmCmd.FARM in game.legal_actions(s, jgl.uid)
    cmds[jgl.uid] = FarmCmd.FARM
    gold0 = jgl.unspent
    game.apply(s, cmds, rng)
    assert jgl.unspent > gold0 and Field.DRAKE in s.teams[Team.BLUE].wards
