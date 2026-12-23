import math
import random

import pytest

from lolgame import FarmCmd, Field, Game, Lane, MoveCmd, Phase, Team, load_config
from lolgame import rules
from lolgame.agents import HeuristicAgent, RandomAgent
from lolgame.lanes import LaneInput, resolve_lane
from lolgame.mapgraph import DIST, EDGES, NEIGHBORS
from lolgame.replay import play_match


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture()
def game(cfg):
    return Game(cfg)


# ---------------------------------------------------------------- map
def test_map_size_and_connectivity():
    assert len(Field) == 39                       # v7: scuttle crabs live in the pit fields
    assert len(EDGES) == 64
    assert len(set(frozenset(e) for e in EDGES)) == 64
    assert all(len(DIST[f]) == 39 for f in Field)


def _mirror(f):
    from lolgame.mapgraph import _mirror_name
    return Field[_mirror_name(f.name)]


def test_map_is_point_symmetric(game):
    from lolgame.mapgraph import MAP_SIZE, POS
    for f in Field:
        x, y = POS[f]
        assert POS[_mirror(f)] == (MAP_SIZE - x, MAP_SIZE - y)
    for a in Field:
        for b in Field:
            assert game.pdist[a][b] == game.pdist[_mirror(a)][_mirror(b)]


def test_map_key_distances(game):
    from lolgame.mapgraph import TOWER_FIELD
    d = game.pdist
    # a square map: both diagonals equally long (Raphi, v6 + v7; pit detour keeps it after the pit/crab merge)
    assert d[Field.BASE_B][Field.BASE_R] == d[Field.TOP_M][Field.BOT_M]
    # mid is shorter than the side lanes
    assert d[Field.MID_B1][Field.MID_R1] < d[Field.TOP_B1][Field.TOP_R1]
    assert d[Field.BASE_B][Field.MID_M] < d[Field.BASE_B][Field.TOP_M]
    # bot prio: the bot lane is close to drake, the top lane far
    assert d[Field.BOT_M][Field.DRAKE] <= game.cfg.movement.points < d[Field.TOP_M][Field.DRAKE]
    assert Field.GROMP_B in NEIGHBORS[Field.TOP_B1] and Field.KRUGS_B in NEIGHBORS[Field.BOT_B2]
    assert Field.MID_B3 in NEIGHBORS[Field.TOP_B3]                 # inhibitor ring along the base wall
    assert Field.BARON in NEIGHBORS[Field.PIXEL_TOP] and Field.MID_M in NEIGHBORS[Field.PIXEL_TOP]
    assert TOWER_FIELD[(Lane.TOP, Team.BLUE, 1)] == Field.TOP_B1
    assert TOWER_FIELD[(Lane.BOT, Team.RED, 3)] == Field.BOT_R3


def test_movement_points_and_boots(game):
    s = game.initial_state()
    u = s.units[2]                                                  # mid laner in the base
    mc = game.cfg.movement
    assert game.budget(u) == mc.points + mc.homeguard_points
    u.field = Field.MID_B1
    assert game.budget(u) == mc.points
    u.spent = mc.boots_spent
    assert game.budget(u) == mc.points + mc.boots_points
    reach = game.reachable(s, u.team, Field.MID_B1, mc.points)
    assert all(game.pdist[Field.MID_B1][f] <= mc.points for f in reach)
    assert Field.MID_R1 in reach                                    # mid T1 to T1 in one tick
    assert Field.TOP_R1 not in game.reachable(s, u.team, Field.TOP_B1, mc.points)   # top needs two


# ---------------------------------------------------------------- formulas
def test_escape_prob_matches_rules_doc(cfg):
    # DIS 2 vs ENG 5, no tower, forward, not seen: sigma(-0.5 - 1.2) ~ 15 %
    assert rules.escape_prob(2, 5, False, False, False, cfg) == pytest.approx(rules.sigmoid(-1.7))
    assert rules.escape_prob(5, 3, True, True, True, cfg) > 0.95


def test_gold_mult_pivot(cfg):
    import dataclasses
    cfg = dataclasses.replace(cfg, power=dataclasses.replace(cfg.power, ga_pivot=0))   # classic GA curve (pre GA-neutral)
    assert rules.gold_mult(3000, 5, cfg) == pytest.approx(1.0)
    assert rules.gold_mult(6000, 5, cfg) > rules.gold_mult(6000, 1, cfg) > 1.0


def test_minion_k_fades(cfg):
    k0 = cfg.fight.minion_k0
    fade = cfg.fight.minion_fade
    assert rules.minion_k(0, cfg) == pytest.approx(k0)
    assert rules.minion_k(fade // 2, cfg) == pytest.approx(k0 / 2)
    assert rules.minion_k(fade + 5, cfg) == 0.0


def test_config_seconds_become_ticks(cfg):
    assert cfg.time.tick_seconds == 15
    assert cfg.flash.cooldown == 20                                 # 300 s
    assert cfg.objectives.baron.first_spawn == 80                   # 20:00
    assert cfg.gold.passive_per_tick == pytest.approx(30)           # 120 per minute


# ---------------------------------------------------------------- lanes
def test_lane_steady_state(cfg):
    res = resolve_lane(LaneInput(pos=0, blue=6, red=6, blue_clear=0, red_clear=0, blue_new=6, red_new=6), cfg)
    dead = math.ceil(12 * cfg.lanes.trade_rate - 1e-9)     # no champions: only the minion trade
    assert (res.pos, res.blue, res.red) == (0, 12 - dead, 12 - dead)
    assert res.red_dead == dead and res.blue_dead == dead


def test_lane_push_moves_front(cfg):
    # blue pusher kills 10 of 12 red minions, the last 2 die in the minion trade; red fights with 2 + half of
    # the 10 cleared ones -> ceil(7 * 0.25) = 2 blue minions die
    res = resolve_lane(LaneInput(pos=0, blue=6, red=6, blue_clear=10, red_clear=0, blue_new=6, red_new=6), cfg)
    assert res.red_dead == 12 and res.blue_dead == 2
    assert res.blue == 10 and res.red == 0 and res.pos == 1


def test_fully_cleared_wave_still_hurts(cfg):
    # 12 vs 12, blue champions (capacity 20) clear all 12 red minions in 60 % of the tick: the red wave fights on
    # average half of that time -> 3.6 effective minions -> ceil(0.9) = 1 blue minion dies
    res = resolve_lane(LaneInput(pos=0, blue=12, red=12, blue_clear=20, red_clear=0), cfg)
    assert res.red_dead == 12 and res.blue_dead == 1


MID = (6, 4, 4, 4, 4, 4, 4, 6)


def test_unopposed_wave_walks_with_the_rest_of_the_tick(cfg):
    # fast clear (12 of capacity 24 = half the tick): the blue wave walks with half of 9 points -> one mid edge (4)
    res = resolve_lane(LaneInput(pos=0, blue=12, red=12, blue_clear=24, red_clear=0, costs=MID, points=9,
                                 red_def=(False, True, True)), cfg)
    assert res.red == 0 and res.pos == 1 and res.prog == pytest.approx(0.5)
    # late clear (whole tick): no walking this tick, nothing carried
    res = resolve_lane(LaneInput(pos=0, blue=12, red=12, blue_clear=12, red_clear=0, costs=MID, points=9,
                                 red_def=(False, True, True)), cfg)
    assert res.pos == 0 and res.prog == 0.0


def test_walking_wave_carries_progress_and_stops_at_tower_and_enemy_wave(cfg):
    # nobody opposes blue: 9 points + 3 carried = 12 -> three mid edges, but the red T2 at +2 stops it there
    res = resolve_lane(LaneInput(pos=0, blue=5, red=0, blue_clear=0, red_clear=0, costs=MID, points=9, prog=3,
                                 red_def=(False, True, True)), cfg)
    assert res.pos == 2 and res.prog == 0.0
    # a red wave in transit at +1 stops the blue front there
    res = resolve_lane(LaneInput(pos=0, blue=5, red=0, blue_clear=0, red_clear=0, costs=MID, points=9,
                                 red_def=(False, False, True), blue_block=1), cfg)
    assert res.pos == 1
    # red's carried progress (negative) is not blue's
    res = resolve_lane(LaneInput(pos=0, blue=5, red=0, blue_clear=0, red_clear=0, costs=MID, points=3, prog=-5,
                                 red_def=(False, True, True)), cfg)
    assert res.pos == 0 and res.prog == pytest.approx(3)


def test_front_cannot_pass_living_tower(cfg):
    res = resolve_lane(LaneInput(pos=1, blue=20, red=0, blue_clear=0, red_clear=0, blue_new=6, red_new=6), cfg)
    assert res.pos == 1
    assert res.crash_on == Team.RED and res.at_tower > 0
    assert res.blue_dead_by_tower == round(cfg.lanes.tower_kills)
    assert res.crash_damage == pytest.approx(cfg.lanes.minion_structure_dmg * res.at_tower)


def test_front_moves_past_dead_towers(cfg):
    res = resolve_lane(LaneInput(pos=1, blue=20, red=0, blue_clear=0, red_clear=0, blue_new=6, red_new=6,
                                 red_def=(False, True, True)), cfg)
    assert res.pos == 2                                         # T1 down: on to the T2 field
    res = resolve_lane(LaneInput(pos=2, blue=20, red=0, blue_clear=0, red_clear=0, blue_new=6, red_new=6,
                                 red_def=(False, True, True)), cfg)
    assert res.pos == 2 and res.crash_on == Team.RED            # T2 stops it
    res = resolve_lane(LaneInput(pos=3, blue=20, red=0, blue_clear=0, red_clear=0, blue_new=6, red_new=6,
                                 red_def=(False, False, False)), cfg)
    assert res.pos == 4                                         # T3 and inhibitor down: into the base


def test_six_minions_partly_survive_the_tower(cfg):
    res = resolve_lane(LaneInput(pos=1, blue=0, red=0, blue_clear=0, red_clear=0, blue_new=6), cfg)
    assert res.at_tower == 6 and res.blue == 6 - round(cfg.lanes.tower_kills)


def test_fortification_protects_early_t1(game):
    s = game.initial_state()
    game._damage_structure(s, "outer", Lane.TOP, Team.RED, 1.0, "test")
    assert s.structures.outer_hp[Team.RED][Lane.TOP] == pytest.approx(
        game.cfg.structures.outer_hp - game.cfg.structures.fortify_factor)


def test_fortification_only_top_and_mid(game):
    s = game.initial_state()
    game._damage_structure(s, "outer", Lane.BOT, Team.RED, 1.0, "test")
    assert s.structures.outer_hp[Team.RED][Lane.BOT] == pytest.approx(game.cfg.structures.outer_hp - 1.0)
    game._damage_structure(s, "outer", Lane.MID, Team.RED, 1.0, "test")
    assert s.structures.outer_hp[Team.RED][Lane.MID] == pytest.approx(
        game.cfg.structures.outer_hp - game.cfg.structures.fortify_factor)


def test_champion_structure_damage_grows_with_power_and_bulwark_caps_groups(game, cfg):
    s = game.initial_state()
    u = s.units[0]
    early = game.champ_structure_damage([u], [u])
    u.spent, u.xp_earned = 7400, 10 ** 6                      # ~14:00 power, max level
    mid = game.champ_structure_damage([u], [u])
    assert mid > 4 * early                                   # level-1 champions barely scratch a tower
    team = s.team_units(Team.BLUE)
    for x in team:
        x.spent, x.xp_earned = u.spent, u.xp_earned
    group = game.champ_structure_damage(team, team)
    alone = sum(game.champ_structure_damage([x], [x]) for x in team)
    assert group == pytest.approx(alone / (1 + 4 * cfg.structures.bulwark))   # 5 hitters: Bulwark -24 % each


def test_champion_tower_damage_scales_with_minion_cover(game, cfg):
    """2 minions tank the tower for half a tick -> a hitting champion deals half damage."""
    s = game.initial_state()
    rng = random.Random(0)
    while s.phase != Phase.FARM:
        game.apply(s, _all_stay(game, s), rng)
    s.tick = cfg.structures.fortify_until                       # after fortification
    ls = s.lanes[Lane.TOP]
    ls.active, ls.pos, ls.blue, ls.red, ls.transit = True, 1, 2, 0, [[], []]   # red wave not there yet
    u = s.units[0]
    u.field = Field.TOP_R1
    enemy = s.units[5]
    enemy.field = Field.TOP_R1                      # an enemy in the field does not forbid hitting
    assert FarmCmd.HIT_STRUCTURE in game.legal_actions(s, u.uid)
    cmds = _all_stay(game, s)
    cmds[u.uid] = FarmCmd.HIT_STRUCTURE
    hp0 = s.structures.outer_hp[Team.RED][Lane.TOP]
    game.apply(s, cmds, rng)
    lost = hp0 - s.structures.outer_hp[Team.RED][Lane.TOP]
    lc = cfg.lanes
    cover = 2 / lc.cover_full
    share = cover + (1 - cover) * cfg.structures.tank_hit_factor   # uncovered part of the tick at reduced damage
    assert lost == pytest.approx(game.champ_structure_damage([u], [u]) * share + lc.minion_structure_dmg * 2)


# ---------------------------------------------------------------- engine
def _all_stay(game, s):
    out = {}
    for uid in game.deciding_units(s):
        if s.phase == Phase.MOVE:
            out[uid] = MoveCmd(s.units[uid].field)
        else:
            out[uid] = FarmCmd.NO_FARM
    return out


def test_initial_state(game, cfg):
    s = game.initial_state()
    assert s.tick == 0 and s.phase == Phase.MOVE
    assert all(u.field == (Field.BASE_B if u.team == Team.BLUE else Field.BASE_R) for u in s.units)
    assert all(u.spent == cfg.gold.start_spent for u in s.units)


def _farm_one_tick(game, cfg, uid, field, lane):
    s = game.initial_state()
    rng = random.Random(0)
    u = s.units[uid]
    while s.tick < 6:                                   # waves have spawned, everyone stays in base
        game.apply(s, _all_stay(game, s), rng)
    u.field = u.start_field = field
    ls = s.lanes[lane]
    assert ls.active
    # steady state at the middle: 12 minions per side, nothing walking
    ls.pos, ls.blue, ls.red, ls.transit = 0, 12, 12, [[], []]
    ls.bgold = ls.rgold = 12 * cfg.lanes.minion_gold
    xp0, unspent0 = u.xp_earned, u.unspent
    game.apply(s, _all_stay(game, s), rng)            # move phase, no contact
    assert s.phase == Phase.FARM
    u.stance = 2                                       # bold: every last hit (v7)
    cmds = _all_stay(game, s)
    cmds[uid] = FarmCmd.FARM
    game.apply(s, cmds, rng)
    return u.xp_earned - xp0, u.unspent - unspent0 - cfg.gold.passive_per_tick


def test_offrole_solo_farmer_gets_the_dying_minions(game, cfg):
    # Vi (jungle) farms top: no lane bonus; the minion trade kills round(12 * rate) red minions
    xp, gold = _farm_one_tick(game, cfg, 1, Field.TOP_M, Lane.TOP)
    k = int(round(cfg.lanes.farm_kills))           # last-hitting chips the wave, then the minion trade
    dead = k + math.ceil((12 - k) * cfg.lanes.trade_rate - 1e-9)
    assert xp == pytest.approx(dead * cfg.lanes.minion_xp) and gold == pytest.approx(dead * cfg.lanes.minion_gold)


def test_laner_in_own_lane_gets_bonus(game, cfg):
    xp, gold = _farm_one_tick(game, cfg, 0, Field.TOP_M, Lane.TOP)
    m = 1 + cfg.roles.lane_bonus
    k = int(round(cfg.lanes.farm_kills))           # last-hitting chips the wave, then the minion trade
    dead = k + math.ceil((12 - k) * cfg.lanes.trade_rate - 1e-9)
    assert xp == pytest.approx(dead * cfg.lanes.minion_xp * m) and gold == pytest.approx(dead * cfg.lanes.minion_gold * m)


def test_config_needs_one_champion_per_role(cfg):
    import yaml
    from lolgame.config import DEFAULT_CONFIG_PATH, config_from_dict
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    d["teams"]["blue"][0]["role"] = "mid"
    with pytest.raises(ValueError):
        config_from_dict(d)


def test_illegal_command_rejected(game):
    s = game.initial_state()
    cmds = _all_stay(game, s)
    cmds[0] = MoveCmd(Field.BASE_R)
    with pytest.raises(ValueError):
        game.apply(s, cmds, random.Random(0))


def test_vision_hides_enemies(game):
    s = game.initial_state()
    seen = game.vision(s, Team.BLUE)
    assert Field.BASE_B in seen and Field.TOP_B1 in seen
    assert Field.BASE_R not in seen and Field.GROMP_R not in seen


@pytest.mark.parametrize("seed", range(5))
def test_random_games_terminate(game, seed):
    s, _ = play_match(game, RandomAgent(), RandomAgent(), seed=seed, record=False)
    assert s.terminal
    assert s.returns[0] == pytest.approx(-s.returns[1])


def test_same_seed_same_game(game):
    a, ra = play_match(game, HeuristicAgent(), RandomAgent(), seed=7)
    b, rb = play_match(game, HeuristicAgent(), RandomAgent(), seed=7)
    assert ra == rb


# ---------------------------------------------------------------- movement restrictions (v3.4)
def test_cannot_enter_enemy_base_through_jungle(game):
    s = game.initial_state()
    assert not game.can_enter(s, Team.BLUE, Field.WOLVES_R, Field.BASE_R)
    assert not game.can_enter(s, Team.BLUE, Field.TOP_R3, Field.BASE_R)
    st = s.structures
    st.outer_hp[Team.RED][Lane.TOP] = st.inner_hp[Team.RED][Lane.TOP] = 0
    assert not game.can_enter(s, Team.BLUE, Field.TOP_R3, Field.BASE_R)   # T3 still stands
    st.base_hp[Team.RED][Lane.TOP] = 0
    assert game.can_enter(s, Team.BLUE, Field.TOP_R3, Field.BASE_R)
    assert not game.can_enter(s, Team.BLUE, Field.MID_R3, Field.BASE_R)   # mid towers still up


def test_enemy_tower_field_is_open_but_the_tower_shoots(game):
    s = game.initial_state()
    assert game.can_enter(s, Team.BLUE, Field.BOT_M, Field.BOT_R1)
    u = s.units[3]
    u.field, u.hp = Field.BOT_R1, game.cfg.power.max_hp
    game._tower_aggro(s, {})
    assert u.hp == pytest.approx(game.cfg.power.max_hp * (1 - 0.9))     # level 1: 90 % of max HP per tick (Raphi)
    u.hp = game.cfg.power.max_hp
    game._tower_aggro(s, {(Field.BOT_R1, Team.BLUE): 1.0})               # full minion cover
    assert u.hp == game.cfg.power.max_hp


def test_tower_stack_order(game):
    s = game.initial_state()
    st = s.structures
    assert st.tower_at(Team.RED, Lane.MID, 1) == "outer" and st.exposed(Team.RED, Lane.MID, 1)
    assert not st.exposed(Team.RED, Lane.MID, 2)                 # T2 invulnerable while T1 stands
    st.outer_hp[Team.RED][Lane.MID] = 0
    assert st.exposed(Team.RED, Lane.MID, 2) and st.tower_at(Team.RED, Lane.MID, 2) == "inner"
    st.inner_hp[Team.RED][Lane.MID] = 0
    assert st.tower_at(Team.RED, Lane.MID, 3) == "base"
    assert st.base_target(Team.RED) is None                      # nexus towers invulnerable
    st.base_hp[Team.RED][Lane.MID] = 0
    assert st.tower_at(Team.RED, Lane.MID, 3) == "inhib" and not st.shoots(Team.RED, Lane.MID, 3)
    game._damage_structure(s, "inhib", Lane.MID, Team.RED, 10, "test")
    assert st.inhib_respawn_tick[Team.RED][Lane.MID] > 0 and st.base_target(Team.RED) == "ntower"
    st.nexus_tower_hp[Team.RED] = [0.0, 0.0]
    assert st.base_target(Team.RED) == "nexus"


def test_regen_schedule(game, cfg):
    # +1 HP per 60 s until 5:00, per 90 s until 10:00, per 150 s until 15:00, then none (15 s ticks)
    assert rules.regen_interval(0, cfg) == 4
    assert rules.regen_interval(30, cfg) == 6
    assert rules.regen_interval(50, cfg) == 10
    assert rules.regen_interval(80, cfg) == 0


def test_regen_heals_outside_base(game):
    import dataclasses
    game.cfg = dataclasses.replace(game.cfg, comp=dataclasses.replace(game.cfg.comp, sus_regen=0.0))
    s = game.initial_state()
    rng = random.Random(0)
    u = s.units[0]
    u.field = Field.TOP_B1
    u.hp = 1
    while s.tick < 4:
        game.apply(s, _all_stay(game, s), rng)
    assert u.hp == pytest.approx(2.0)          # +1/4 at the start of ticks 1-4


def test_wave_schedule_and_cannons(game, cfg):
    ws = game.waves
    assert ws[0].second == cfg.lanes.first_wave_sec and ws[1].second - ws[0].second == 30
    assert [w.cannon for w in ws[:6]] == [False, False, True, False, False, True]   # every 3rd wave
    assert ws[2].units == 6 + cfg.lanes.cannon_weight and ws[2].gold > ws[0].gold + 2 * cfg.lanes.minion_gold
    late = [w for w in ws if w.second >= 1800]
    assert all(w.cannon for w in late) and late[1].second - late[0].second == 20


def test_waves_walk_to_the_front(game):
    s = game.initial_state()
    ls = s.lanes[Lane.TOP]
    ls.active, ls.pos, ls.blue, ls.red = True, 1, 0, 0     # blue front at the red T1
    s.tick = int(game.waves[0].second // game.cfg.time.tick_seconds)
    arrived = {Team.BLUE: None, Team.RED: None}
    for k in range(10):
        arrive = game._walk_waves(s, Lane.TOP)
        for t in Team:
            if arrive[t][0] and arrived[t] is None:
                arrived[t] = k
                assert arrive[t][0] == game.waves[0].units
        s.tick += 100                                         # no further spawns
    # red walks from its base to its own T1, blue across the whole lane: red arrives first
    assert arrived[Team.RED] is not None and arrived[Team.BLUE] is not None
    assert arrived[Team.RED] < arrived[Team.BLUE]


def test_buy_in_500_steps(game):
    s = game.initial_state()
    rng = random.Random(0)
    u = s.units[0]
    u.unspent = 1240.0
    spent = u.spent
    game.apply(s, _all_stay(game, s), rng)
    while s.phase != 0:
        game.apply(s, _all_stay(game, s), rng)
    assert u.spent - spent == 1000 and 240 <= u.unspent < 500 + 240


def test_teleport_targets_and_cooldown(game, cfg):
    s = game.initial_state()
    top = s.units[0]                                    # K'Sante, top -> has TP by default
    assert top.champ.tp and not s.units[1].champ.tp
    targets = game.tp_targets(s, top)
    assert Field.TOP_B1 in targets and Field.BOT_B1 in targets
    assert all(game.pdist[top.field][f] > game.budget(top) for f in targets)        # walkable ones left out
    top.field = Field.TOP_M
    targets = game.tp_targets(s, top)
    assert Field.BOT_B1 in targets and Field.TOP_B1 not in targets
    rng = random.Random(0)
    cmds = _all_stay(game, s)
    cmds[0] = MoveCmd(Field.BOT_B1, tp=True)
    game.apply(s, cmds, rng)
    assert top.field == Field.BOT_B1 and top.tp_ready == cfg.teleport.cooldown
    assert game.tp_targets(s, top) == []


def test_level_and_ult_spike(cfg):
    assert rules.level(0, cfg) == 1
    six = cfg.levels.lol_xp[4] * cfg.levels.xp_scale
    assert rules.level(six, cfg) == 6 and rules.level(six - 1, cfg) == 5
    assert rules.ult_mult(6, cfg) == pytest.approx(1 + cfg.levels.ult_bonus[0])
    assert rules.ult_mult(5, cfg) == 1.0


def test_farming_chips_the_wave_and_pushes_slowly(game):
    """Last-hitting kills a little extra (Raphi): one side farming, the other not, moves the front."""
    from lolgame.lanes import LaneInput, resolve_lane
    cfg = game.cfg
    k = int(round(cfg.lanes.farm_kills))
    assert k >= 1
    b = r = 0
    pos, reached = 0, False
    for i in range(24):
        new = 6 if i % 2 == 0 else 0
        res = resolve_lane(LaneInput(pos=pos, blue=b, red=r, blue_clear=k, red_clear=0, blue_new=new, red_new=new), cfg)
        b, r, pos = res.blue, res.red, res.pos
        reached |= pos >= 1 and i >= 10
    assert reached                                    # blue's farming slowly pushed the wave (front oscillates)


def test_time_limit_payoff_rewards_every_structure_and_stays_below_a_win():
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    g = Game(load_config())
    s = g.initial_state()
    assert g.time_limit_payoff(s) == 0.0
    st = s.structures
    prev = 0.0
    # destroy red's structures one group after another: payoff must grow at every step
    for group in (st.outer_hp, st.inner_hp, st.base_hp, st.inhib_hp, st.nexus_tower_hp):
        for i in range(len(group[Team.RED])):
            group[Team.RED][i] = 0.0
            p = g.time_limit_payoff(s)
            assert p > prev
            prev = p
    for u in s.team_units(Team.BLUE):
        u.earned += 100_000
    s.teams[0].soul = True
    assert g.time_limit_payoff(s) < 0.85


def test_tower_aggro_falls_with_level_but_stays_high(game):
    u = game.initial_state().units[3]
    xp = {lv: next(x for x in range(0, 40000, 10) if rules.level(x, game.cfg) >= lv) for lv in (1, 6, 11, 16, 18)}
    frac = {}
    for lv, x in xp.items():
        u.xp_earned = x
        frac[lv] = game.tower_aggro_hit(u) / game.cfg.power.max_hp
    assert frac[1] == pytest.approx(0.9) and frac[6] == pytest.approx(0.5)
    assert frac[11] == pytest.approx(0.4) and frac[16] == pytest.approx(0.3) and frac[18] == pytest.approx(0.3)


def test_contested_camp_smite_battle(game):
    """Both junglers farm the same camp: the team with progress keeps clearing, the enemy Smite steals sometimes."""
    import random as _r
    from lolgame import FarmCmd
    from lolgame.mapgraph import CAMP_KIND, CAMPS
    q = next(f for f in CAMPS if CAMP_KIND[f] == "gromp")
    steals = 0
    for seed in range(60):
        s = game.initial_state()
        s.tick = 40
        s.camps[q] = 0
        blue_j = next(u for u in s.units if u.team == Team.BLUE and u.champ.smite)
        red_j = next(u for u in s.units if u.team == Team.RED and u.champ.smite)
        blue_j.field = red_j.field = q
        blue_j.xp_earned = red_j.xp_earned = 5000                      # fast clear: one tick
        s.camp_progress[q] = [int(Team.BLUE), 0]
        s.phase = Phase.FARM
        cmds = {uid: FarmCmd.NO_FARM for uid in game.deciding_units(s)}
        cmds[blue_j.uid] = cmds[red_j.uid] = FarmCmd.FARM
        g0 = (blue_j.earned, red_j.earned)
        game._apply_farm(s, cmds, _r.Random(seed))
        assert s.camps[q] > s.tick                                     # the camp was taken
        stole = red_j.earned > g0[1] + 100
        assert stole != (blue_j.earned > g0[0] + 100)                   # exactly one jungler got it
        steals += stole
    assert 15 <= steals <= 45                                          # smite duel 50 %


def test_baron_buff_is_time_scaled_flat_fight_gold():
    from lolgame import Game, load_config
    from lolgame.mapgraph import Team
    g = Game(load_config())
    bc = g.cfg.objectives.baron
    assert g.baron_buff_gold(bc.buff_gold_from) == bc.buff_gold_min
    assert g.baron_buff_gold(bc.buff_gold_full + 50) == bc.buff_gold_max
    s = g.initial_state()
    u = s.units[0]
    assert g.fight_spent(s, u) == u.spent
    s.teams[Team.BLUE].baron_until, s.teams[Team.BLUE].baron_gold = s.tick + 5, 1000.0
    assert g.fight_spent(s, u) == u.spent + 1000.0


def test_draft_champ_rand_keeps_roles_and_bounds():
    import random as _r
    from lolgame.config import load_config
    from lolgame.engine import Game, RANDOM_STATS
    g = Game(load_config())
    base = g.draft_random(_r.Random(3))
    t = g.draft_random(_r.Random(3), champ_rand=1.0)
    assert [c.role for c in t.blue] == [c.role for c in base.blue]
    for c in t.blue + t.red:
        assert c.name.endswith("*") and c.tp == (c.role == "top")
        assert all(1 <= getattr(c, k) <= 5 for k in RANDOM_STATS)
    assert g.draft_random(_r.Random(3), champ_rand=0.0) == base


def _comp_cfg(**kw):
    import yaml
    from lolgame.config import DEFAULT_CONFIG_PATH, config_from_dict
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    d["comp"].update(dict(mix_max=0.10, cc_k=0.45, cc_escape=1.5), **kw)
    d["power"]["ga_pivot"] = 0          # these tests were calibrated on the classic GA curve
    return config_from_dict(d)


def test_full_ad_team_gets_mix_malus_late_not_early():
    import dataclasses
    from lolgame.engine import Game
    from lolgame.mapgraph import Team
    cfg = _comp_cfg()
    g = Game(cfg)
    s = g.initial_state()
    for u in s.units:
        if u.team == Team.BLUE:
            u.champ = dataclasses.replace(u.champ, ap=0.0)
    s.tick = 0
    assert g.mix_mult(s, Team.BLUE) == 1.0
    s.tick = cfg.comp.mix_full
    assert abs(g.mix_mult(s, Team.BLUE) - 0.90) < 1e-9
    assert g.mix_mult(s, Team.RED) == 1.0      # red config comp is mixed


def test_cc_load_follows_threat_and_costs_vulnerable_more():
    from lolgame.fight import Fighter, cc_effect, cc_loads
    from lolgame.mapgraph import Team
    cfg = _comp_cfg()
    tg = [Fighter(uid=i, team=Team.BLUE, name=str(i), power=1.0, hp=3.0, dis=3, eng=3) for i in range(2)]
    cs = [Fighter(uid=10 + i, team=Team.RED, name="r", power=1.0, hp=3.0, dis=3, eng=3, cc=5) for i in range(2)]
    noise = {0: 1.0, 1: 1.0}
    even = cc_loads(tg, {0: 1.0, 1: 1.0}, cs, 1.0, noise, cfg)
    focus = cc_loads(tg, {0: 3.0, 1: 1.0}, cs, 1.0, noise, cfg)
    spread = cc_loads(tg, {0: 3.0, 1: 1.0}, cs, 0.0, noise, cfg)
    assert abs(even[0] - 1.0) < 1e-9 and focus[0] > focus[1] and abs(spread[0] - spread[1]) < 1e-9
    assert cc_loads(tg, {0: 1.0, 1: 1.0}, [Fighter(uid=9, team=Team.RED, name="x", power=1, hp=3, dis=3, eng=3, cc=1)],
                    1.0, noise, cfg)[0] == 0.0
    assert 0 < cc_effect(1.0, cfg) < 1.0


def test_minion_vision_when_enabled():
    import yaml
    from lolgame.config import DEFAULT_CONFIG_PATH, config_from_dict
    from lolgame.engine import Game
    from lolgame.mapgraph import Lane, Team, lane_field
    d = yaml.safe_load(open(DEFAULT_CONFIG_PATH, encoding="utf-8"))
    d["vision"]["minions"] = True
    g = Game(config_from_dict(d))
    s = g.initial_state()
    ls = s.lanes[Lane.MID]
    ls.active, ls.pos, ls.blue, ls.red = True, 0, 3, 0
    f = lane_field(Lane.MID, 0)
    assert f in g.vision(s, Team.BLUE) and f not in g.vision(s, Team.RED)


def test_triangle_score_is_cyclic_and_antisymmetric():
    from lolgame.fight import Fighter, triangle_score
    from lolgame.mapgraph import Team
    def f(m, r, s):
        return Fighter(uid=0, team=Team.BLUE, name="x", power=1.0, hp=1.0, dis=3, eng=3, mob=m, rng_=r, stat=s)
    mob, rng, stat = f(5, 1, 1), f(1, 5, 1), f(1, 1, 5)
    assert triangle_score(mob, rng) > 0 and triangle_score(rng, stat) > 0 and triangle_score(stat, mob) > 0
    assert abs(triangle_score(mob, rng) + triangle_score(rng, mob)) < 1e-12
    assert triangle_score(mob, mob) == 0


def test_comp2_switches_off_keep_fight_unchanged():
    """burst/range/ench values do nothing while their coefficients are 0 (revert switch)."""
    import random
    from lolgame.fight import FightContext, Fighter, resolve_fight
    from lolgame.mapgraph import Team
    import dataclasses
    cfg = load_config()
    cfg = dataclasses.replace(cfg, comp=dataclasses.replace(cfg.comp, burst_k=0.0, shred_k=0.0, tri_k=0.0,
                                                            ench_dmg=0.0, ench_def=0.0))   # switches off
    def team(t, uid0, **kw):
        return [Fighter(uid=uid0 + i, team=t, name="x", power=2.0, hp=3.0, dis=3, eng=3, **kw) for i in range(3)]
    a = resolve_fight(team(Team.BLUE, 0), team(Team.RED, 10), FightContext(tick=60), cfg, random.Random(5))
    b = resolve_fight(team(Team.BLUE, 0, burst=5, rng_=5, ench=5), team(Team.RED, 10, burst=1, mob=5),
                      FightContext(tick=60), cfg, random.Random(5))
    assert a.hp == b.hp and a.winner == b.winner



def _sus_match(cfg, sus):
    import dataclasses
    from lolgame.agents import HeuristicAgent
    from lolgame.engine import Game
    from lolgame.replay import play_match
    teams = dataclasses.replace(cfg.teams, blue=tuple(dataclasses.replace(c, sus=sus) for c in cfg.teams.blue),
                                red=tuple(dataclasses.replace(c, poke=5) for c in cfg.teams.red))
    s, _ = play_match(Game(cfg), HeuristicAgent(), HeuristicAgent(), seed=11, record=False, teams=teams)
    return s.tick, [round(u.hp, 9) for u in s.units], list(s.returns)


def test_sus_switches_off_keep_game_unchanged():
    """sus values do nothing while comp.sus_regen / comp.sus_poke are 0 (revert switch)."""
    import dataclasses
    cfg = load_config()
    cfg = dataclasses.replace(cfg, comp=dataclasses.replace(cfg.comp, sus_regen=0.0, sus_poke=0.0))
    assert _sus_match(cfg, 1) == _sus_match(cfg, 5)


def test_sus_on_changes_game():
    import dataclasses
    cfg = load_config()
    cfg = dataclasses.replace(cfg, comp=dataclasses.replace(cfg.comp, sus_regen=0.075, sus_poke=1.0))
    assert _sus_match(cfg, 1) != _sus_match(cfg, 5)


def test_sus_regen_only_after_tick_without_damage(game):
    import dataclasses
    from lolgame.mapgraph import Field
    game.cfg = dataclasses.replace(game.cfg, comp=dataclasses.replace(game.cfg.comp, sus_regen=0.4))
    s = game.initial_state()
    u = s.units[0]
    u.champ = dataclasses.replace(u.champ, sus=5)
    u.field, u.hp, s.tick = Field.TOP_B1, 1.0, 200         # past the early regen window
    u.hit_tick = 199
    game._start_tick(s)
    assert u.hp == pytest.approx(1.0)                      # damaged last tick: no regen
    u.hit_tick = 150
    game._start_tick(s)
    assert u.hp == pytest.approx(1.4)
