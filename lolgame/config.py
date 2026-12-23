"""Typed configuration loaded from YAML. Every tunable number lives here.

Time units (rules v6): the rules only know ticks (time.tick_seconds of game time each). In the YAML,
  key_s:   a duration in seconds          -> field `key` in ticks (rounded; nested lists element-wise)
  key_pm:  a rate per minute               -> field `key` per tick
  key_p30: a probability per 30 s          -> field `key` per tick (1 - (1 - p) ** (tick / 30))
Keys ending in _sec stay in seconds (schedules the engine evaluates on the seconds clock).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROLES = ("top", "jungle", "mid", "adc", "support")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


@dataclass(frozen=True)
class TimeCfg:
    tick_seconds: float
    time_cap: int                   # ticks


@dataclass(frozen=True)
class PowerCfg:
    gold_pivot: float
    gold_exponent: float
    ga_slope: float
    max_hp: float
    hp_factor: tuple[float, ...]
    duel_max_side: int
    drake_stack_bonus: float
    regen_steps: tuple[tuple[int, int], ...]      # [tick limit, ticks per +1 HP]
    soul_bonus: float
    ga_pivot: float = 0.0                          # 0 = gold_pivot (GA only a bonus); else GA tilts around this fight gold


@dataclass(frozen=True)
class FightCfg:
    rounds: int
    dmg_per_round: float
    power_exponent: float
    team_noise_sigma: float
    noise_size_ref: float           # team noise x sqrt(noise_size_ref / fighters), at most 1 (1v1 unchanged)
    substeps: int                   # a round runs in this many substeps; only champions still alive deal damage
    noise_size_exp: float           # exponent of that size factor
    burst_size_exp: float           # engage burst bonus x (noise_size_ref / fighters) ^ this, at most 1
    struct_ref_level: float         # fight-lab default attacker level for tower damage
    dur_exp: float
    reach_dive: float
    chase_per_extra: float
    unit_noise_sigma: float
    engage_burst: float
    surprise_burst: float
    corridor_engage: float
    corridor_escape: float
    pit_escape: float
    minion_k0: float
    minion_fade: int
    minion_ref: int                 # minions that count as one wave of advantage
    minion_v_cap: float
    level_dmg_exp: float
    retreat_margin: float
    midfight_escape: float
    teamfight_escape: float
    tower_safe_escape: float
    respawn_steps: tuple[tuple[int, int], ...]
    kill_gold: float                     # base kill gold up to kill_gold_from_level ...
    kill_gold_per_level: float           # ... plus this per victim level above it (League: 300 -> 420)
    kill_gold_from_level: int
    first_blood_bonus: float
    assist_share: float                  # assist pool = this x kill gold paid, at most this x base, split
    assist_early: float                  # assist pool factor at 0:00, rising linearly to 1 at assist_full
    assist_full: int
    kill_xp_solo: tuple[float, float]    # League kill XP for a level-1 and a level-18 victim (killer alone) ...
    kill_xp_shared: tuple[float, float]  # ... and the total pool when shared, linear in between (scaled by xp_scale)
    kill_xp_level_step: float            # +/- per full level of difference beyond the first (victim vs receiver)
    kill_xp_min: float                   # lower bound of that factor (League: -60 %)
    kill_xp_max: float                   # upper bound (assumption)


@dataclass(frozen=True)
class CompCfg:
    """Team composition (Raphi 2026-12-21): AD/AP mix and crowd control."""
    mix_free: float          # no malus while |AP share - 0.5| <= this
    mix_max: float           # damage malus of a full AD / full AP team
    mix_from: int            # malus ramps in from this tick (enemies buy resistances) ...
    mix_full: int            # ... to full here
    cc_k: float              # damage malus of a ccv-5 champion per unit of CC effect
    cc_sat: float            # CC effect saturates at this load (cc_effect = sat * (1 - e^(-load/sat)))
    cc_alpha: float          # mean CC focus on threats (0 = spread evenly, 1 = by damage share)
    cc_alpha_reach: float    # + this per point of the CC side's mean reach above 3
    cc_alpha_sigma: float    # per fight and side
    cc_load_sigma: float     # lognormal noise per unit: who actually gets hit
    cc_escape: float         # escape logit per unit of CC load (1 - e^-L) above the reference load
    cc_escape_ref: float     # load of an average champion (cc 3) on one defender: neutral
    ench_dmg: float = 0.0    # ally damage bonus per unit of enchant effect
    ench_def: float = 0.0    # ally damage-taken reduction (taken / (1 + this * effect))
    ench_alpha: float = 0.75 # enchant focus on the strongest ally (0 = even)
    ench_sat: float = 2.0    # enchant effect saturates at this load
    burst_k: float = 0.0     # round weight per (burst-3)/2: round 1 x(1+k), round 3 x(1-k), round 2 unchanged
    shred_k: float = 0.0     # durability exponent x (1 + shred_k * (team burst-3)/2): DPS ignores durability more
    tri_k: float = 0.0       # mobility > range > stat-check > mobility: damage x (1 + tri_k * matchup score)
    sus_regen: float = 0.0   # HP per tick at sus 5 (x (sus-1)/4) outside the base, only in ticks without damage taken
    sus_curve: float = 1.0   # regen x ((sus-1)/4) ^ this: > 1 keeps low sus negligible, only real sustain champs heal
    sus_poke: float = 0.0    # poke taken / (1 + sus_poke * (sus-1)/4): sustain heals through chip damage


@dataclass(frozen=True)
class EscapeCfg:
    base: float
    per_dis_minus_eng: float
    own_tower: float
    back: float
    seen: float
    stay_in_field: bool
    farm_factor: float
    per_seconds: float              # escape probabilities hold for this long; per tick p ** (tick / per_seconds)
    # direction of the engage (Raphi, 2026-12-18): from where the aggressors walked in
    front: tuple[float, ...] = (1.0, 0.2)   # all came from in front (away from the defender's base), per stance 0/1
    side: float = 0.5                       # into a lane field out of jungle/river (not from behind): minus this
    cut_off: float = 1.5                    # someone came from behind (closer to the defender's base): minus this
    low_level: tuple[float, ...] = (0.8, 0.0)  # by the mean level of everybody in the field (L1, L2, ...), plus


@dataclass(frozen=True)
class MovementCfg:
    unit: float                     # map units per movement point
    detour_lane: float
    detour_jungle: float
    detour_pit: float
    points: float                   # movement points per tick (rounded when used)
    boots_points: float
    boots_spent: float
    homeguard_points: float
    collapse_points: int            # a hovering unit collapses into fights at most this many points away


@dataclass(frozen=True)
class StanceCfg:
    eng_shift: float
    fight_prob: tuple                 # [blue level][red level], chance per tick
    aggressor_gap: float
    mutual_min: float
    escape_bonus: tuple               # pre-fight escape logit bonus for safe / careful defenders
    escape_hp: float
    aggressor_escape: float
    fight_dealt: tuple                # damage dealt in a fight by stance (Raphi 12-18: all-in overextends) ...
    fight_taken: tuple                # ... and damage taken
    minion_aggro: float
    lasthit: tuple                    # farm share by stance
    push_min: int
    push_fatigue: float
    poke_dmg: float                   # HP per tick at poke 5
    poke_floor: float


@dataclass(frozen=True)
class LurkCfg:
    escape_malus: float
    dmg_bonus: float


@dataclass(frozen=True)
class FlashCfg:
    cooldown: int
    engage_bonus: float
    escape_bonus: float


@dataclass(frozen=True)
class LanesCfg:
    first_wave_sec: float
    wave_interval_sec: tuple[tuple[float, float], ...]    # [until second, seconds between waves]
    wave_normals_sec: tuple[tuple[float, int], ...]       # [until second, normal minions per wave]
    cannon_every_sec: tuple[tuple[float, int], ...]       # [until second, every n-th wave has a cannon]
    cannon_replaces_from_sec: float                       # from then a cannon replaces one normal minion
    cannon_weight: int
    cannon_gold: tuple[float, float]                      # at 0:00 and at cannon_gold_full_sec
    cannon_gold_full_sec: float
    super_wave_size: int
    minion_gold: float
    minion_xp: float
    trade_rate: float
    baron_trade_rate: float
    clear_base: float
    clear_per_wc: float
    clear_trade_share: float            # share of the champion-cleared minions that still trade this tick
    fought_clear_factor: float          # clear of a unit that fought in the same tick
    farm_kills: float
    tower_kills: float
    under_tower_farm: float
    front_shift: int
    minion_structure_dmg: float
    cover_full: float
    xp_share_bonus: tuple[float, ...]


@dataclass(frozen=True)
class GoldCfg:
    start_spent: float
    passive_per_tick: float
    buy_step: float


@dataclass(frozen=True)
class RolesCfg:
    lane_phase_ticks: int
    lane_bonus: float


@dataclass(frozen=True)
class CampCfg:
    gold: float
    xp: float
    first_spawn: int
    respawn: int
    clear: int                      # FARM ticks needed below fast_clear_level
    cs: float = 4.0                 # creep score per clear (display only; assumption: 4 per camp)


@dataclass(frozen=True)
class JungleCfg:
    non_smite_factor: float
    fast_clear_level: int
    buff: int                       # red / blue buff duration in ticks
    red_dmg: float
    red_small_fight: int
    red_escape: float
    blue_power: float
    camps: dict[str, CampCfg]       # gromp, bluebuff, wolves, raptors, redbuff, krugs


@dataclass(frozen=True)
class StructuresCfg:
    outer_hp: float
    outer_gold: float               # paid as plates in proportion to damage (v6)
    outer_global: float             # team gold when it falls, split among the living players
    inner_hp: float
    inner_gold: float
    inner_global: float
    base_tower_hp: float
    base_tower_gold: float
    base_tower_global: float
    first_tower_gold: float
    inhib_hp: float
    inhib_gold: float
    inhib_respawn: int
    nexus_tower_hp: float
    nexus_tower_gold: float
    nexus_tower_respawn: int
    nexus_hp: float
    hit_damage: float
    hit_power_ref: float
    hit_power_exp: float
    tank_hit_factor: float
    bulwark: float
    fortify_until: int
    fortify_factor: float
    fortify_lanes: tuple[str, ...]
    aggro_levels: tuple[int, ...]       # champion levels of the tower-aggro table ...
    aggro_frac: tuple[float, ...]       # ... share of max HP a tower deals per tick to an uncovered champion
    base_aggro_factor: float            # nexus towers in the base relative to that


@dataclass(frozen=True)
class DrakeCfg:
    first_spawn: int
    respawn: int
    hp_base: float
    hp_per_level: float
    attacker_dmg: float
    gold_per_present: float
    soul_at: int
    elder_delay: int
    elder_hp_base: float
    elder_hp_per_level: float
    elder_attacker_dmg: float
    elder_buff: int
    elder_dmg_mult: float


@dataclass(frozen=True)
class BaronCfg:
    first_spawn: int
    respawn: int
    hp_five_hits: float             # HP = this x what five average champions deal per tick
    attacker_dmg: float
    gold_per_alive: float
    kill_gold: float
    buff: int
    buff_gold_min: float
    buff_gold_max: float
    buff_gold_from: int
    buff_gold_full: int
    structure_mult: int


@dataclass(frozen=True)
class PitCfg:
    grubs_spawn: int
    grubs_respawn: int
    grubs_last_spawn: int
    grubs_count: int
    grubs_hp_base: float
    grubs_hp_per_level: float
    grubs_attacker_dmg: float
    grub_structure_bonus: float
    herald_spawn: int
    herald_hp_base: float
    herald_hp_per_level: float
    herald_attacker_dmg: float
    herald_damage: float


@dataclass(frozen=True)
class ScuttleCfg:
    first_spawn: int
    respawn: int
    gold: float
    xp: float
    vision: int


@dataclass(frozen=True)
class BountyCfg:
    streak_gold: float
    streak_cap: float
    death_streak_drop: float
    kill_gold_min: float
    objective_threshold: float      # team GOLD deficit (no XP) that activates objective bounties
    objective_rate: float           # bounty = base of the objective + this share of the gold deficit ...
    objective_cap: float            # ... capped per objective, split among the whole team
    objective_start: int            # ticks: not before this game time
    objective_sustain: int          # ticks: the deficit must have lasted this long
    objective_base: dict[str, float]  # per objective kind (drake, elder, herald, baron, outer, inner, base, ntower)


@dataclass(frozen=True)
class ObjectivesCfg:
    hit_rate: float                 # objective HP per tick per hitter at reference power ...
    hit_power_ref: float            # ... x (gold power / hit_power_ref) ^ hit_power_exp
    hit_power_exp: float
    steal_prob: float
    smite_duel: float
    drake: DrakeCfg
    baron: BaronCfg
    pit: PitCfg
    scuttle: ScuttleCfg


@dataclass(frozen=True)
class VisionCfg:
    ward_start: int
    ward_max: int
    ward_regen: int
    ward_duration: int
    sweep_start: int
    sweep_max: int
    sweep_regen: int
    minions: bool = False           # own minions (front and waves walking there) see their field (Raphi 2026-12-21)


@dataclass(frozen=True)
class PayoffCfg:
    struct_max: float               # time limit: payoff share for destroying every enemy structure but the nexus
    struct_weights: dict            # outer / inner / base / inhib / nexus_tower -> weight per structure
    gold_max: float                 # time limit: payoff share of the gold lead (tanh)
    gold_scale: float
    soul: float
    baron: float


@dataclass(frozen=True)
class Champion:
    name: str
    tf: float
    du: float
    ga: float
    wc: float
    eng: float
    dis: float
    role: str
    tp: bool | None = None      # summoner Teleport; None = default (top laner)
    dur: float = 3                # durability
    reach: float = 3              # backline access
    var: float = 3                # fight randomness
    poke: float = 3               # chip damage in trades / standoffs
    ap: float = 0.5             # share of magic damage (0 = full AD); the team mix is what counts (comp.mix_*)
    cc: float = 3                 # crowd control brought into fights (lockdown, catches)
    burst: float = 3            # 5 = damage front-loaded into round 1 (Zed), 1 = ramping DPS that shreds tanks (Vayne)
    range: float = 3            # attack range: 1 melee, 5 artillery (Xerath); part of the mobility/range/stat triangle
    ench: float = 1             # enchanter power: buffs allies in the same fight (shields, heals, speed); 1 = none
    sus: float = 1              # self-sustain (Vladimir, Aatrox, Soraka's own heals): regen out of fights, shrugs off poke; 1 = none
    ccv: float = 3                # how much its own fighting suffers when crowd-controlled (Yi/Samira 5, tanks 1)

    def __post_init__(self) -> None:
        if self.tp is None:
            object.__setattr__(self, "tp", self.role == "top")
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: unknown role {self.role!r}")

    @property
    def smite(self) -> bool:
        return self.role == "jungle"


@dataclass(frozen=True)
class TeleportCfg:
    cooldown: int
    unleashed: int                  # tick from which TP may target minions and wards
    unleashed_cooldown: int


@dataclass(frozen=True)
class LevelsCfg:
    lol_xp: tuple[float, ...]
    xp_scale: float
    ult_levels: tuple[int, ...]
    ult_bonus: tuple[float, ...]
    level_factor: tuple[float, ...]     # power factor at levels 1, 2, ... (1.0 beyond the list)
    level_gold_base: float              # spent-gold value of a level-1 champion (base stats) ...
    level_gold_step: float              # ... plus this per level-up (stats + skill point) ...
    level_gold_early: tuple[float, ...]  # ... except levels 2, 3, ... (new abilities unlocked)


@dataclass(frozen=True)
class TeamsCfg:
    blue: tuple[Champion, ...]
    red: tuple[Champion, ...]


@dataclass(frozen=True)
class Config:
    time: TimeCfg
    power: PowerCfg
    fight: FightCfg
    escape: EscapeCfg
    comp: CompCfg
    movement: MovementCfg
    stance: StanceCfg
    lurk: LurkCfg
    flash: FlashCfg
    teleport: TeleportCfg
    levels: LevelsCfg
    lanes: LanesCfg
    gold: GoldCfg
    roles: RolesCfg
    jungle: JungleCfg
    structures: StructuresCfg
    objectives: ObjectivesCfg
    bounty: BountyCfg
    vision: VisionCfg
    payoff: PayoffCfg
    teams: TeamsCfg


def _tuplify(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_tuplify(x) for x in v)
    return v


def _convert(v: Any, f) -> Any:
    if isinstance(v, (list, tuple)):
        return [_convert(x, f) for x in v]
    return f(v)


def _units(data: dict[str, Any], tick_s: float) -> dict[str, Any]:
    """Apply the time-unit suffixes (see module doc)."""
    out: dict[str, Any] = {}
    for k, v in data.items():
        if k.endswith("_s"):
            out[k[:-2]] = _convert(v, lambda x: int(round(x / tick_s)))
        elif k.endswith("_pm"):
            out[k[:-3]] = _convert(v, lambda x: x * tick_s / 60.0)
        elif k.endswith("_p30"):
            out[k[:-4]] = _convert(v, lambda x: 1.0 - (1.0 - x) ** (tick_s / 30.0))
        else:
            out[k] = v
    return out


_TICK_S = 30.0      # set by config_from_dict before the sections are built


def _section(cls: type, data: dict[str, Any]) -> Any:
    # Unknown or missing keys raise TypeError, which catches typos in the YAML.
    return cls(**{k: _tuplify(v) for k, v in _units(data, _TICK_S).items()})


def config_from_dict(d: dict[str, Any]) -> Config:
    global _TICK_S
    _TICK_S = float(d["time"]["tick_seconds"])
    teams = d["teams"]
    if len(teams["blue"]) != 5 or len(teams["red"]) != 5:
        raise ValueError("each team needs exactly 5 champions")
    for side in ("blue", "red"):
        if sorted(c["role"] for c in teams[side]) != sorted(ROLES):
            raise ValueError(f"{side}: needs exactly one champion per role")
    return Config(
        time=_section(TimeCfg, d["time"]),
        power=_section(PowerCfg, d["power"]),
        fight=_section(FightCfg, d["fight"]),
        escape=_section(EscapeCfg, d["escape"]),
        comp=_section(CompCfg, d["comp"]),
        movement=_section(MovementCfg, d["movement"]),
        stance=_section(StanceCfg, d["stance"]),
        lurk=_section(LurkCfg, d["lurk"]),
        flash=_section(FlashCfg, d["flash"]),
        teleport=_section(TeleportCfg, d["teleport"]),
        levels=_section(LevelsCfg, d["levels"]),
        lanes=_section(LanesCfg, d["lanes"]),
        gold=_section(GoldCfg, d["gold"]),
        roles=_section(RolesCfg, d["roles"]),
        jungle=dataclasses.replace(
            _section(JungleCfg, {**{k: v for k, v in d["jungle"].items() if k != "camps"}, "camps": {}}),
            camps={k: _section(CampCfg, v) for k, v in d["jungle"]["camps"].items()}),
        structures=_section(StructuresCfg, d["structures"]),
        objectives=ObjectivesCfg(
            hit_rate=_units({k: v for k, v in d["objectives"].items() if k.startswith("hit_rate")},
                            _TICK_S)["hit_rate"],
            hit_power_ref=d["objectives"]["hit_power_ref"],
            hit_power_exp=d["objectives"]["hit_power_exp"],
            steal_prob=d["objectives"]["steal_prob"],
            smite_duel=d["objectives"]["smite_duel"],
            drake=_section(DrakeCfg, d["objectives"]["drake"]),
            baron=_section(BaronCfg, d["objectives"]["baron"]),
            pit=_section(PitCfg, d["objectives"]["pit"]),
            scuttle=_section(ScuttleCfg, d["objectives"]["scuttle"]),
        ),
        bounty=_section(BountyCfg, d["bounty"]),
        vision=_section(VisionCfg, d["vision"]),
        payoff=_section(PayoffCfg, d["payoff"]),
        teams=TeamsCfg(
            blue=tuple(Champion(**c) for c in teams["blue"]),
            red=tuple(Champion(**c) for c in teams["red"]),
        ),
    )


def load_config(path: str | Path | None = None) -> Config:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
