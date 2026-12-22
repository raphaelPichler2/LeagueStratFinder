"""v7 stances: chosen blind with the move, they decide fight chance, aggressor, escapes, last hits and pushing."""
import random

import pytest

from lolgame import FarmCmd, Field, Game, Lane, MoveCmd, Phase, Team, load_config
from lolgame.engine import ALL_IN, BOLD, CAREFUL, SAFE


@pytest.fixture()
def game():
    return Game(load_config())


def _setup_mid_duel(game):
    """Orianna (blue mid, uid 2) and Sylas (red mid, uid 7) both stand on Mid Mitte with an active wave,
    MOVE phase: the next move (staying) with chosen stances resolves the contact."""
    s = game.initial_state()
    rng = random.Random(0)
    paths = {2: [Field.MID_B2, Field.MID_M], 7: [Field.MID_R2, Field.MID_M]}
    while not (s.units[2].field == Field.MID_M and s.units[7].field == Field.MID_M and s.lanes[Lane.MID].active
               and s.phase == Phase.MOVE):
        cmds = {}
        for uid in game.deciding_units(s):
            u = s.units[uid]
            if s.phase == Phase.MOVE:
                p = paths.get(uid)
                cmds[uid] = MoveCmd(p.pop(0) if p else u.field, stance=SAFE)
            else:
                cmds[uid] = FarmCmd.NO_FARM
        game.apply(s, cmds, rng)
    for u in s.units:                    # walking in safely may have cost poke HP
        u.hp = game.cfg.power.max_hp
    return s


def _duel(game, s, blue_stance, red_stance, seed):
    cmds = {uid: MoveCmd(s.units[uid].field, stance=SAFE) for uid in game.deciding_units(s)}
    cmds[2] = MoveCmd(Field.MID_M, stance=blue_stance)
    cmds[7] = MoveCmd(Field.MID_M, stance=red_stance)
    game.apply(s, cmds, random.Random(seed))
    assert s.phase == Phase.FARM
    return s


# kept for the older tests that import it
_combat = _duel


def test_every_move_is_legal_with_every_stance(game):
    s = _setup_mid_duel(game)
    legal = game.legal_actions(s, 2)
    for st in (SAFE, CAREFUL, BOLD, ALL_IN):
        assert MoveCmd(Field.MID_M, stance=st) in legal


def test_fight_chance_table_corners():
    from lolgame import rules
    cfg = load_config()
    fp = cfg.stance.fight_prob
    assert rules.fight_chance(0, 0, cfg) == fp[0][0] == 0
    assert rules.fight_chance(3, 3, cfg) == fp[3][3] == 1.0
    assert rules.fight_chance(1.5, 1, cfg) == pytest.approx((fp[1][1] + fp[2][1]) / 2)
    assert rules.fight_chance(9, -2, cfg) == fp[3][0]          # clamped


def test_safe_vs_safe_never_fights(game):
    for seed in range(40):
        s = _setup_mid_duel(game)
        _duel(game, s, SAFE, SAFE, seed)
        assert not s.units[7].fought and not s.units[2].fought


def test_all_in_vs_all_in_almost_always_fights(game):
    from lolgame import rules
    s = _setup_mid_duel(game)
    lv = [ALL_IN + game.cfg.stance.eng_shift * (s.units[u].champ.eng - 3) for u in (2, 7)]
    assert rules.fight_chance(lv[0], lv[1], game.cfg) > 0.9      # engage values shift it slightly
    fights = 0
    for seed in range(40):
        s = _setup_mid_duel(game)
        _duel(game, s, ALL_IN, ALL_IN, seed)
        fights += s.units[7].fought and s.units[2].fought
    assert fights >= 34


def test_bold_vs_bold_fights_about_as_often_as_the_table_says(game):
    from lolgame import rules
    fights, n = 0, 300
    for seed in range(n):
        s = _setup_mid_duel(game)
        _duel(game, s, BOLD, BOLD, seed)
        fights += s.units[7].fought or s.units[7].disengaged
    lv = [game.stance_level(s.units[2]), game.stance_level(s.units[7])]
    p = rules.fight_chance(lv[0], lv[1], game.cfg)
    assert abs(fights / n - p) < 0.08


def test_safe_defender_slips_away_more_often_than_careful(game):
    def escapes(stance, n=300):
        """Escape rate given that a fight broke out (a safe stance also makes the fight itself rarer)."""
        ok = caught = 0
        for seed in range(n):
            s = _setup_mid_duel(game)
            s.units[2].flash_ready = s.units[7].flash_ready = 10 ** 6     # no Flash noise
            s.units[2].xp_earned = s.units[7].xp_earned = 6000           # mid game: no level-1 escape bonus
            _duel(game, s, ALL_IN, stance, seed)
            ok += s.units[7].disengaged
            caught += s.units[7].fought
        return ok / max(1, ok + caught)
    assert escapes(SAFE) > escapes(CAREFUL) + 0.03


def test_escape_costs_hp_but_stays_and_can_farm(game):
    stayed = 0
    for seed in range(80):
        s = _setup_mid_duel(game)
        _duel(game, s, ALL_IN, SAFE, seed)
        sy = s.units[7]
        if sy.disengaged:
            stayed += 1
            assert sy.alive and sy.field == Field.MID_M and not sy.fought
            assert sy.hp < game.cfg.power.max_hp
            assert 7 in game.deciding_units(s) and FarmCmd.FARM in game.legal_actions(s, 7)
    assert stayed > 0


def test_fight_winner_can_still_farm(game):
    for seed in range(40):
        s = _setup_mid_duel(game)
        _duel(game, s, ALL_IN, ALL_IN, seed)
        deciders = set(game.deciding_units(s))
        for uid in (2, 7):
            u = s.units[uid]
            assert (uid in deciders) == (u.alive and not u.escaped)
            if uid in deciders:
                assert u.field == Field.MID_M


def test_push_needs_a_bold_stance(game):
    for st, can_push in ((SAFE, False), (CAREFUL, False), (BOLD, True), (ALL_IN, True)):
        s = _setup_mid_duel(game)
        s.units[7].field = Field.MID_R1          # alone in the lane: no contact
        cmds = {uid: MoveCmd(s.units[uid].field, stance=SAFE) for uid in game.deciding_units(s)}
        cmds[2] = MoveCmd(Field.MID_M, stance=st)
        game.apply(s, cmds, random.Random(0))
        assert (FarmCmd.PUSH in game.legal_actions(s, 2)) == can_push


def test_safe_stance_misses_last_hits(game):
    cfg = game.cfg

    def farm_gold(stance):
        s = _setup_mid_duel(game)
        s.units[7].field = Field.MID_R1
        ls = s.lanes[Lane.MID]                    # steady wave in the middle
        ls.pos, ls.blue, ls.red, ls.transit = 0, 12, 12, [[], []]
        ls.bgold = ls.rgold = 12 * cfg.lanes.minion_gold
        cmds = {uid: MoveCmd(s.units[uid].field, stance=SAFE) for uid in game.deciding_units(s)}
        cmds[2] = MoveCmd(Field.MID_M, stance=stance)
        game.apply(s, cmds, random.Random(0))
        cmds = {uid: FarmCmd.NO_FARM for uid in game.deciding_units(s)}
        cmds[2] = FarmCmd.FARM
        g0 = s.units[2].unspent
        game.apply(s, cmds, random.Random(0))
        return s.units[2].unspent - g0 - cfg.gold.passive_per_tick
    full = farm_gold(BOLD)
    assert full > 0
    assert farm_gold(SAFE) == pytest.approx(full * cfg.stance.lasthit[SAFE] / cfg.stance.lasthit[BOLD])


def test_aggressor_takes_minion_damage():
    from lolgame.fight import FightContext, Fighter, resolve_fight
    cfg = load_config()

    def blue_hp(aggro, n=300):
        tot = 0.0
        for seed in range(n):
            b = [Fighter(0, Team.BLUE, "A", 2.0, cfg.power.max_hp, 3, 3)]
            r = [Fighter(10, Team.RED, "B", 2.0, cfg.power.max_hp, 3, 3)]
            res = resolve_fight(b, r, FightContext(tick=20, engager=Team.BLUE, minion_aggro=aggro), cfg,
                                random.Random(seed))
            tot += res.hp[0]
        return tot / n
    assert blue_hp(1.0) < blue_hp(0.0) - 0.1


def test_poke_chips_without_a_fight(game):
    from dataclasses import replace
    s = _setup_mid_duel(game)
    b, r = s.units[2], s.units[7]
    b.champ = replace(b.champ, poke=5)
    r.champ = replace(r.champ, poke=1)
    hits = 0
    for seed in range(50):
        b.hp = r.hp = game.cfg.power.max_hp
        game._poke(s, Field.MID_M, {Team.BLUE: [b], Team.RED: [r]}, random.Random(seed))
        assert b.hp == game.cfg.power.max_hp          # no poke stat, no poke damage
        assert r.hp >= game.cfg.stance.poke_floor
        hits += r.hp < game.cfg.power.max_hp
    assert hits > 40


def test_no_fight_without_aggressor_unless_someone_presses(game):
    """Raphi: if both sides play it safe/careful there is no fight at all (only poke)."""
    for st in ((CAREFUL, CAREFUL), (SAFE, CAREFUL), (CAREFUL, SAFE)):
        for seed in range(40):
            s = _setup_mid_duel(game)
            _duel(game, s, st[0], st[1], seed)
            assert not s.units[2].fought and not s.units[7].fought


def test_engage_direction_front_side_behind(game):
    """Raphi 2026-12-18: aggressors from behind (closer to the defender's base) cut the defender off, from the
    jungle into a lane field is a side engage, from further up the lane is a front engage."""
    from lolgame.mapgraph import BASE, lane_field
    s = game.initial_state()
    d = s.units[7]                                   # red mid
    f = lane_field(Lane.MID, 0)                      # mid lane middle field
    a = s.units[2]
    d.field = a.field = f
    a.start_field = lane_field(Lane.MID, 1)          # red side of mid: closer to red's base -> behind red
    assert game.engage_direction(f, d, [a]) == "behind"
    a.start_field = lane_field(Lane.MID, -1)         # blue side: in front of red
    assert game.engage_direction(f, d, [a]) == "front"
    side = next(n for n in game.cost[f] if n not in game._lane_field_set
                and game.pdist[n][BASE[d.team]] >= game.pdist[f][BASE[d.team]])
    a.start_field = side
    assert game.engage_direction(f, d, [a]) == "side"


def test_cut_off_defender_is_caught_more_often(game):
    from lolgame.mapgraph import lane_field
    def escapes(origin, n=300):
        ok = caught = 0
        for seed in range(n):
            s = _setup_mid_duel(game)
            s.units[2].flash_ready = s.units[7].flash_ready = 10 ** 6
            s.units[2].xp_earned = s.units[7].xp_earned = 6000
            s.units[2].field = s.units[2].start_field = origin   # walks into Mid Mitte from there this tick
            _duel(game, s, ALL_IN, CAREFUL, seed)
            ok += s.units[7].disengaged
            caught += s.units[7].fought
        return ok / max(1, ok + caught)
    assert escapes(lane_field(Lane.MID, -1)) > escapes(lane_field(Lane.MID, 1)) + 0.15
