import random

import pytest

from lolgame import Team, load_config
from lolgame.fight import FightContext, Fighter, resolve_fight

B, R = Team.BLUE, Team.RED


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _f(uid, team, power=3.0, hp=3.0):
    return Fighter(uid=uid, team=team, name=f"u{uid}", power=power, hp=hp, dis=3, eng=3)


def _death_rate(cfg, nb, nr, ctx, n=3000, red_power=3.0):
    rng = random.Random(1)
    dead = 0
    for _ in range(n):
        res = resolve_fight([_f(i, B) for i in range(nb)], [_f(100 + i, R, red_power) for i in range(nr)],
                            ctx, cfg, rng)
        dead += res.hp[100] == 0
    return dead / n


def test_result_is_consistent(cfg):
    res = resolve_fight([_f(0, B), _f(1, B)], [_f(100, R)], FightContext(tick=10), cfg, random.Random(0))
    assert set(res.hp) == {0, 1, 100}
    assert all(0 <= hp <= 3 for hp in res.hp.values())
    assert set(res.dead) == {uid for uid, hp in res.hp.items() if hp == 0}
    assert not set(res.dead) & set(res.escaped)


def test_numbers_matter(cfg):
    ctx = FightContext(tick=20, engager=B)
    assert _death_rate(cfg, 2, 1, ctx) > _death_rate(cfg, 1, 1, ctx) + 0.15


def test_tower_protects_defender(cfg):
    open_field = _death_rate(cfg, 1, 1, FightContext(tick=20, engager=B))
    tower = _death_rate(cfg, 1, 1, FightContext(tick=20, engager=B, tower=R))
    assert tower < open_field - 0.02


def test_power_matters(cfg):
    ctx = FightContext(tick=20)
    assert _death_rate(cfg, 1, 1, ctx, red_power=2.0) > _death_rate(cfg, 1, 1, ctx, red_power=4.0) + 0.1


def test_kill_rewards_first_blood_and_league_kill_xp():
    from lolgame.engine import ALL_IN
    from lolgame import rules
    from tests.test_zone import _combat, _setup_mid_duel
    from lolgame import Game
    from dataclasses import replace
    cfg = load_config()
    game = Game(replace(cfg, fight=replace(cfg.fight, level_dmg_exp=0.0)))   # full damage at level 1
    fc = game.cfg.fight
    for seed in range(400):
        s = _setup_mid_duel(game)
        before = {u.uid: (u.unspent, u.xp_earned) for u in s.units}
        _combat(game, s, ALL_IN, ALL_IN, seed)
        if s.units[7].deaths and s.units[2].alive:
            ori = s.units[2]
            assert ori.kills == 1 and s.first_blood
            assert ori.unspent - before[2][0] == pytest.approx(fc.kill_gold + fc.first_blood_bonus)   # 300 + 100
            # solo kill of a level-1 victim by a level-1 killer: League 42 XP, scaled to XP gold
            assert ori.xp_earned - before[2][1] == pytest.approx(42 * game.cfg.levels.xp_scale, rel=1e-6)
            return
    pytest.fail("no kill in 400 fights")


def test_kill_xp_and_gold_follow_league():
    from lolgame import rules
    cfg = load_config()
    sc = cfg.levels.xp_scale
    assert rules.kill_xp(1, 1, False, cfg) == pytest.approx(42 * sc)
    assert rules.kill_xp(18, 18, False, cfg) == pytest.approx(990 * sc)
    assert rules.kill_xp(18, 18, True, cfg) == pytest.approx(891 * sc)
    base9 = rules.kill_xp(9, 9, False, cfg)
    assert rules.kill_xp(9, 8, False, cfg) == pytest.approx(base9)            # 1 level: no change
    assert rules.kill_xp(9, 6, False, cfg) == pytest.approx(base9 * 1.4)      # victim 3 higher: +40 %
    assert rules.kill_xp(5, 12, False, cfg) == pytest.approx(rules.kill_xp(5, 5, False, cfg) * 0.4)  # capped -60 %
    assert rules.kill_gold_base(1, cfg) == rules.kill_gold_base(6, cfg) == 300
    assert rules.kill_gold_base(18, cfg) == 420
    assert rules.xp_bonus(2, cfg) == rules.xp_bonus(5, cfg) == pytest.approx(1.3)   # shared pool always 130 %


def test_level_up_is_worth_a_thousand_gold():
    from lolgame import rules
    from lolgame.config import Champion
    cfg = load_config()
    assert rules.level_gold(1, cfg) == 5000 and rules.level_gold(3, cfg) == 8000 and rules.level_gold(9, cfg) == 14000
    c = Champion(name="X", tf=3, du=3, ga=3, wc=3, eng=3, dis=3, role="mid")
    # one level-up without ult = 1000 more spent gold
    assert rules.unit_power(c, "tf", 5000, 3, 1.0, cfg, 8) == pytest.approx(rules.unit_power(c, "tf", 6000, 3, 1.0, cfg, 7))
    # ult levels add their small multiplier on top
    assert rules.unit_power(c, "tf", 5000, 3, 1.0, cfg, 6) > rules.unit_power(c, "tf", 6000, 3, 1.0, cfg, 5)
    # lethality keeps using the low-level table only (late fights do not get deadlier through levels)
    assert rules.lethality([18, 18], cfg) == pytest.approx(1.0)