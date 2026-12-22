"""v7: Flash is automatic and only used when it changes whether the defender gets away."""
import random

from lolgame import Game, load_config
from lolgame.engine import ALL_IN, BOLD, CAREFUL, SAFE
from tests.test_zone import _duel, _setup_mid_duel


def _game():
    return Game(load_config())


def test_flash_not_used_without_a_chase():
    game = _game()
    for seed in range(20):
        s = _setup_mid_duel(game)
        _duel(game, s, SAFE, SAFE, seed)            # no fight possible
        assert s.units[2].flash_ready == 0 and s.units[7].flash_ready == 0


def test_flash_is_never_used_inside_a_mutual_fight():
    game = _game()
    for seed in range(20):
        s = _setup_mid_duel(game)
        _duel(game, s, ALL_IN, BOLD, seed)          # bold defender takes the fight, no escape roll
        assert s.units[7].flash_ready == 0


def _rates(att_flash: bool, def_flash: bool, n=400):
    game = _game()
    ok, used = 0, 0
    for seed in range(n):
        s = _setup_mid_duel(game)
        s.units[2].xp_earned = s.units[7].xp_earned = 6000               # mid game: no level-1 escape bonus
        if not att_flash:
            s.units[2].flash_ready = 10 ** 6
        if not def_flash:
            s.units[7].flash_ready = 10 ** 6
        _duel(game, s, ALL_IN, CAREFUL, seed)          # careful: escape not saturated, Flash matters
        ok += s.units[7].disengaged
        used += (def_flash and s.units[7].flash_ready not in (0, 10 ** 6))
    return ok / n, used / n


def test_auto_flash_shifts_escape_both_ways():
    none, _ = _rates(False, False)
    dfl, used = _rates(False, True)
    afl, _ = _rates(True, False)
    both, _ = _rates(True, True)
    assert dfl >= none and afl <= none
    assert dfl - afl > 0.02
    assert abs(both - none) < 0.06
    assert 0 < used < 0.6                          # only spent in the rolls where it matters


def test_escape_roll_cases():
    """Unit check of the decision table with a fixed roll."""
    game = _game()
    s = _setup_mid_duel(game)
    d = s.units[7]

    class R:
        def __init__(self, r):
            self.r = r

        def random(self):
            return self.r
    cfg = game.cfg
    per = cfg.time.tick_seconds / cfg.escape.per_seconds
    from lolgame import rules
    p = lambda x: rules.escape_prob(d.champ.dis, 3, False, not game.is_forward(s, d), True, cfg, x) ** per  # noqa: E731
    lo, mid, hi = p(-cfg.flash.engage_bonus), p(0.0), p(cfg.flash.escape_bonus)
    roll = lambda r, af: game._escape_roll(s, d, 3, False, True, 0.0, af, R(r))  # noqa: E731
    assert roll(lo / 2, True) == (True, False, False)
    assert roll((lo + mid) / 2, True) == (True, True, True)          # both flash, defender wins
    assert roll((lo + mid) / 2, False) == (True, False, False)
    assert roll((mid + hi) / 2, False) == (True, True, False)        # defender flash saves it
    assert roll((mid + hi) / 2, True) == (False, True, True)
    assert roll((hi + 1) / 2, True) == (False, False, False)
    d.flash_ready = s.tick + 5
    assert roll((lo + mid) / 2, True) == (False, False, True)        # aggressor flash catches


def test_escape_shift_formula():
    from lolgame import rules
    cfg = load_config()
    base = rules.escape_prob(3, 3, False, False, False, cfg)
    assert rules.escape_prob(3, 3, False, False, False, cfg, shift=cfg.flash.escape_bonus) > base + 0.15
    assert rules.escape_prob(3, 3, False, False, False, cfg, shift=-cfg.flash.engage_bonus) < base - 0.15
