"""Pure formulas: power, fight/escape/trade/zone probabilities.

Kept free of state mutation so they can be unit-tested against the numbers in docs/rules.html
and swapped out (e.g. for the planned round-based fight model).
"""

from __future__ import annotations

import math
from .config import Champion, Config


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def gold_mult(spent: float, ga: int, cfg: Config) -> float:
    # GA is a style value (Raphi 2026-12-21): it tilts the curve around ga_pivot (weaker before, stronger after)
    g = max(spent, 1.0)
    return (g / cfg.power.gold_pivot) ** cfg.power.gold_exponent \
        * (g / (cfg.power.ga_pivot or cfg.power.gold_pivot)) ** (cfg.power.ga_slope * (ga - 3))


def hp_factor(hp: float, cfg: Config) -> float:
    """Power factor of a (continuous) HP value: linear through hp_factor at 1, 2, 3 HP, down to 0."""
    f = cfg.power.hp_factor
    if hp <= 0:
        return 0.0
    if hp >= len(f):
        return f[-1]
    if hp < 1:
        lo = 2 * f[0] - f[1]            # extend the first segment towards 0 HP
        return lo + (f[0] - lo) * hp
    i = int(hp)
    return f[i - 1] + (f[i] - f[i - 1]) * (hp - i)


def team_bonus(drakes: int, soul: bool, cfg: Config) -> float:
    return 1.0 + cfg.power.drake_stack_bonus * drakes + (cfg.power.soul_bonus if soul else 0.0)


def level(xp_earned: float, cfg: Config) -> int:
    """Champion level 1..18 from the XP gold earned so far (League's XP table, scaled)."""
    lv = 1
    for need in cfg.levels.lol_xp:
        if xp_earned >= need * cfg.levels.xp_scale:
            lv += 1
        else:
            break
    return lv


def ult_mult(lv: int, cfg: Config) -> float:
    """Power spike from ult ranks (levels 6/11/16)."""
    return 1.0 + sum(b for need, b in zip(cfg.levels.ult_levels, cfg.levels.ult_bonus) if lv >= need)


def level_factor(lv: int, cfg: Config) -> float:
    """Power factor of low levels (v6): level_factor[lv - 1], 1.0 beyond the table."""
    t = cfg.levels.level_factor
    return t[lv - 1] if lv <= len(t) else 1.0


def level_gold(lv: int, cfg: Config) -> float:
    """Spent-gold value of a champion's level (Raphi 2026-12-17): base stats at level 1 plus level_gold_step per
    level-up (stats + skill point). Replaces the old XP gold; ult ranks stay small multipliers (ult_mult)."""
    lc = cfg.levels
    ups = max(1, lv) - 1
    early = lc.level_gold_early[:ups]                 # levels 2, 3: a new ability each
    return lc.level_gold_base + sum(early) + lc.level_gold_step * (ups - len(early))


def power_gold(spent: float, lv: int, cfg: Config) -> float:
    """Gold that makes a champion strong: items bought + the value of its level."""
    return spent + level_gold(lv, cfg)


def tower_frac(lv: float, cfg: Config) -> float:
    """Share of max HP a tower deals per tick to an uncovered champion of level lv (interpolated table)."""
    sc = cfg.structures
    lvs, fr = sc.aggro_levels, sc.aggro_frac
    if lv <= lvs[0]:
        return fr[0]
    if lv >= lvs[-1]:
        return fr[-1]
    i = next(i for i in range(1, len(lvs)) if lv <= lvs[i])
    return fr[i - 1] + (fr[i] - fr[i - 1]) * (lv - lvs[i - 1]) / (lvs[i] - lvs[i - 1])


def tower_fight_hp(levels: list[int] | None, cfg: Config) -> float:
    """HP one tower takes off the attackers over a whole fight: the tower-aggro share of max HP at their mean level."""
    lv = sum(levels) / len(levels) if levels else cfg.fight.struct_ref_level
    return tower_frac(lv, cfg) * cfg.power.max_hp


def kill_xp(victim_lv: int, receiver_lv: int, shared: bool, cfg: Config) -> float:
    """League kill XP (scaled to our XP gold) of one receiver before splitting: by victim level, linear between
    level 1 and 18, times +/- kill_xp_level_step per full level of difference beyond the first."""
    fc = cfg.fight
    lo, hi = fc.kill_xp_shared if shared else fc.kill_xp_solo
    base = lo + (hi - lo) * (min(18, victim_lv) - 1) / 17
    d = victim_lv - receiver_lv
    mult = 1.0 + fc.kill_xp_level_step * (1 if d > 0 else -1) * max(0, abs(d) - 1)
    return base * min(fc.kill_xp_max, max(fc.kill_xp_min, mult)) * cfg.levels.xp_scale


def kill_gold_base(victim_lv: int, cfg: Config) -> float:
    fc = cfg.fight
    return fc.kill_gold + fc.kill_gold_per_level * max(0, victim_lv - fc.kill_gold_from_level)


def lethality(levels: list[int], cfg: Config) -> float:
    """Fight damage scale from the fighters' levels: mean level factor ** level_dmg_exp (low levels
    deal little damage relative to HP, so minute-1 fights rarely kill)."""
    if not levels:
        return 1.0
    m = sum(level_factor(lv, cfg) for lv in levels) / len(levels)
    return m ** cfg.fight.level_dmg_exp


def unit_power(champ: Champion, stat: str, spent: float, hp: int, bonus: float, cfg: Config,
               lv: int = 1) -> float:
    value = champ.tf if stat == "tf" else champ.du
    return (value * gold_mult(power_gold(spent, lv, cfg), champ.ga, cfg) * hp_factor(hp, cfg) * bonus
            * ult_mult(lv, cfg))


def minion_k(tick: int, cfg: Config) -> float:
    return cfg.fight.minion_k0 * max(0.0, 1.0 - tick / cfg.fight.minion_fade)


def minion_v(blue: int, red: int, cfg: Config) -> float:
    """Minion advantage from blue's view, (b - r) / minion_ref capped."""
    cap = cfg.fight.minion_v_cap
    return max(-cap, min(cap, (blue - red) / cfg.fight.minion_ref))


def escape_prob(dis: int, max_eng: int, own_tower: bool, back: bool, seen: bool, cfg: Config,
                shift: float = 0.0) -> float:
    e = cfg.escape
    z = (shift + e.base + e.per_dis_minus_eng * (dis - max_eng)
         + (e.own_tower if own_tower else 0.0)
         + (e.back if back else 0.0)
         + (e.seen if seen else 0.0))
    return sigmoid(z)


def fight_chance(blue_level: float, red_level: float, cfg: Config) -> float:
    """Chance per tick that a fight breaks out (v7), bilinear in the sides' stance levels (0..3)."""
    t = cfg.stance.fight_prob
    n = len(t) - 1
    x, y = min(max(blue_level, 0.0), n), min(max(red_level, 0.0), n)
    i, j = min(int(x), n - 1), min(int(y), n - 1)
    fx, fy = x - i, y - j
    return ((1 - fx) * (1 - fy) * t[i][j] + fx * (1 - fy) * t[i + 1][j]
            + (1 - fx) * fy * t[i][j + 1] + fx * fy * t[i + 1][j + 1])


def regen_interval(tick: int, cfg: Config) -> int:
    """Ticks per +1 HP of passive regeneration at this tick (0 = no regeneration)."""
    for limit, every in cfg.power.regen_steps:
        if tick < limit:
            return every
    return 0


def respawn_ticks(tick: int, cfg: Config) -> int:
    for limit, ticks in cfg.fight.respawn_steps:
        if tick < limit:
            return ticks
    return cfg.fight.respawn_steps[-1][1]


def clear_cap(wc: int, cfg: Config) -> int:
    return int(round(cfg.lanes.clear_base + cfg.lanes.clear_per_wc * wc))


def xp_bonus(n: int, cfg: Config) -> float:
    table = cfg.lanes.xp_share_bonus
    return table[min(n, len(table)) - 1] if n > 0 else 0.0
