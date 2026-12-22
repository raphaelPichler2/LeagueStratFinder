"""The 41-field map (rules v6): fields at real Summoner's Rift coordinates, red = point mirror of blue.

Edges carry a length in map units; the engine turns them into movement-point costs with the numbers in
`movement` (config) and lets every unit walk up to its point budget per tick (see `point_costs`).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from enum import IntEnum


class Team(IntEnum):
    BLUE = 0
    RED = 1

    @property
    def other(self) -> "Team":
        return Team(1 - self)

    @property
    def sign(self) -> int:
        """+1 for blue, -1 for red. Lane positions are positive towards red."""
        return 1 if self == Team.BLUE else -1


class Field(IntEnum):
    BASE_B = 0
    BASE_R = 1
    # lanes: <LANE>_<team><depth> = tower field (depth 1 = T1, 2 = T2, 3 = T3 + inhibitor), <LANE>_M = middle
    TOP_B3 = 2
    TOP_B2 = 3
    TOP_B1 = 4
    TOP_M = 5
    TOP_R1 = 6
    TOP_R2 = 7
    TOP_R3 = 8
    MID_B3 = 9
    MID_B2 = 10
    MID_B1 = 11
    MID_M = 12
    MID_R1 = 13
    MID_R2 = 14
    MID_R3 = 15
    BOT_B3 = 16
    BOT_B2 = 17
    BOT_B1 = 18
    BOT_M = 19
    BOT_R1 = 20
    BOT_R2 = 21
    BOT_R3 = 22
    # jungle camps, blue: top side (Gromp, Blue, Wolves) and bot side (Raptors, Red, Krugs); red mirrored
    GROMP_B = 23
    BLUEBUFF_B = 24
    WOLVES_B = 25
    RAPTORS_B = 26
    REDBUFF_B = 27
    KRUGS_B = 28
    GROMP_R = 29
    BLUEBUFF_R = 30
    WOLVES_R = 31
    RAPTORS_R = 32
    REDBUFF_R = 33
    KRUGS_R = 34
    # river (v7: the scuttle crab lives in the pit field, Raphi)
    PIXEL_TOP = 35        # river entrance next to mid, top side
    PIXEL_BOT = 36
    BARON = 37            # Baron pit + top scuttle crab
    DRAKE = 38            # Drake pit + bot scuttle crab


class Lane(IntEnum):
    TOP = 0
    MID = 1
    BOT = 2


LANE_DEPTH = 4          # lane positions -4 (blue base) ... +4 (red base); |pos| 1..3 = tower fields

ROLE_LANE: dict[str, Lane] = {"top": Lane.TOP, "mid": Lane.MID, "adc": Lane.BOT, "support": Lane.BOT}

MAP_SIZE = 14800        # Summoner's Rift is ~14800 units wide; blue base bottom left

# Blue half + neutral fields (top side); everything else is the point mirror (x, y) -> (SIZE - x, SIZE - y).
_BLUE_POS: dict[str, tuple[int, int]] = {
    "BASE_B": (1550, 1650),
    "TOP_B3": (1170, 4290), "TOP_B2": (1510, 6700), "TOP_B1": (980, 10440),
    "MID_B3": (3650, 3700), "MID_B2": (5050, 4810), "MID_B1": (5850, 6400),
    "BOT_B3": (4280, 1250), "BOT_B2": (6920, 1480), "BOT_B1": (10500, 1030),
    "GROMP_B": (2110, 8450), "BLUEBUFF_B": (3870, 7900), "WOLVES_B": (3780, 6440),
    "RAPTORS_B": (6940, 5450), "REDBUFF_B": (7860, 4100), "KRUGS_B": (8400, 2700),
    "TOP_M": (2300, 12500), "BARON": (4400, 9600), "PIXEL_TOP": (6300, 8500),   # pit + crab: at the crab (river centre)
}

# Blue-side edges; each is mirrored to the red side.
_BLUE_EDGES: list[tuple[str, str]] = [
    # lanes
    ("BASE_B", "TOP_B3"), ("TOP_B3", "TOP_B2"), ("TOP_B2", "TOP_B1"), ("TOP_B1", "TOP_M"),
    ("BASE_B", "MID_B3"), ("MID_B3", "MID_B2"), ("MID_B2", "MID_B1"), ("MID_B1", "MID_M"),
    ("BASE_B", "BOT_B3"), ("BOT_B3", "BOT_B2"), ("BOT_B2", "BOT_B1"), ("BOT_B1", "BOT_M"),
    # inner base ring: inhibitor turrets connected along the base wall
    ("TOP_B3", "MID_B3"), ("MID_B3", "BOT_B3"),
    # top-side quadrant: Gromp - Blue - Wolves
    ("TOP_B2", "GROMP_B"), ("TOP_B1", "GROMP_B"), ("GROMP_B", "BLUEBUFF_B"), ("BLUEBUFF_B", "WOLVES_B"),
    ("WOLVES_B", "MID_B2"), ("WOLVES_B", "MID_B1"), ("BLUEBUFF_B", "BARON"),
    # bot-side quadrant: Raptors - Red - Krugs
    ("MID_B1", "RAPTORS_B"), ("MID_B2", "RAPTORS_B"), ("RAPTORS_B", "REDBUFF_B"), ("REDBUFF_B", "KRUGS_B"),
    ("KRUGS_B", "BOT_B2"), ("KRUGS_B", "BOT_B1"), ("RAPTORS_B", "PIXEL_BOT"), ("REDBUFF_B", "DRAKE"),
    # river, top half (the mirror gives the bot half)
    ("TOP_M", "BARON"), ("BARON", "PIXEL_TOP"), ("PIXEL_TOP", "MID_M"),
]

_SWAP = {"B": "R", "R": "B", "TOP": "BOT", "BOT": "TOP", "BARON": "DRAKE", "DRAKE": "BARON"}


def _mirror_name(n: str) -> str:
    out = []
    for tok in n.split("_"):
        if tok[0] in "BR" and tok[1:].isdigit():          # tower depth tokens: B3 <-> R3
            tok = _SWAP[tok[0]] + tok[1:]
        out.append(_SWAP.get(tok, tok))
    return "_".join(out)


def _build_pos() -> dict[Field, tuple[int, int]]:
    pos: dict[Field, tuple[int, int]] = {}
    for n, (x, y) in _BLUE_POS.items():
        pos[Field[n]] = (x, y)
        pos[Field[_mirror_name(n)]] = (MAP_SIZE - x, MAP_SIZE - y)
    pos[Field.MID_M] = (MAP_SIZE // 2, MAP_SIZE // 2)
    assert set(pos) == set(Field), set(Field) - set(pos)
    return pos


POS: dict[Field, tuple[int, int]] = _build_pos()

EDGES: tuple[tuple[Field, Field], ...] = tuple(sorted({
    tuple(sorted((Field[u], Field[v])))
    for a, b in _BLUE_EDGES for u, v in ((a, b), (_mirror_name(a), _mirror_name(b)))
}))

# ------------------------------------------------------------------ field groups
CAMP_KIND: dict[Field, str] = {}
CAMP_OWNER: dict[Field, Team] = {}
for _t, _s in ((Team.BLUE, "B"), (Team.RED, "R")):
    for _k in ("gromp", "bluebuff", "wolves", "raptors", "redbuff", "krugs"):
        CAMP_KIND[Field[f"{_k.upper()}_{_s}"]] = _k
        CAMP_OWNER[Field[f"{_k.upper()}_{_s}"]] = _t
CAMPS: tuple[Field, ...] = tuple(CAMP_KIND)
JUNGLE_FIELDS = frozenset(CAMPS)
SCUTTLE_FIELDS: tuple[Field, ...] = (Field.BARON, Field.DRAKE)     # v7: crab and pit share the field

BASE: dict[Team, Field] = {Team.BLUE: Field.BASE_B, Team.RED: Field.BASE_R}

# Lane fields indexed by front position + LANE_DEPTH.
LANE_FIELDS: dict[Lane, tuple[Field, ...]] = {
    lane: (Field.BASE_B, Field[f"{lane.name}_B3"], Field[f"{lane.name}_B2"], Field[f"{lane.name}_B1"],
           Field[f"{lane.name}_M"],
           Field[f"{lane.name}_R1"], Field[f"{lane.name}_R2"], Field[f"{lane.name}_R3"], Field.BASE_R)
    for lane in Lane
}

# Tower field per (lane, owner, depth) and the reverse lookup.
TOWER_FIELD: dict[tuple[Lane, Team, int], Field] = {
    (lane, team, d): LANE_FIELDS[lane][LANE_DEPTH - team.sign * d]
    for lane in Lane for team in Team for d in (1, 2, 3)
}
TOWER_FIELD_INFO: dict[Field, tuple[Lane, Team, int]] = {f: k for k, f in TOWER_FIELD.items()}

# terrain (v6): open (lanes, bases, river), corridor (camp fields: walls and choke points), pit (Baron, Drake)
TERRAIN: dict[Field, str] = {f: "corridor" if f in CAMP_KIND else "pit" if f in (Field.BARON, Field.DRAKE)
                             else "open" for f in Field}

# ------------------------------------------------------------------ labels
_LANE_NAME = {Lane.TOP: "Top", Lane.MID: "Mid", Lane.BOT: "Bot"}
_CAMP_NAME = {"gromp": "Gromp", "bluebuff": "Blue Buff", "wolves": "Wolves", "raptors": "Raptors",
              "redbuff": "Red Buff", "krugs": "Krugs"}
FIELD_LABEL: dict[Field, str] = {Field.BASE_B: "Base Blau", Field.BASE_R: "Base Rot"}
SHORT_LABEL: dict[Field, str] = {Field.BASE_B: "Base", Field.BASE_R: "Base"}
for _lane in Lane:
    _n = _LANE_NAME[_lane]
    FIELD_LABEL[Field[f"{_lane.name}_M"]] = f"{_n} Mitte"
    SHORT_LABEL[Field[f"{_lane.name}_M"]] = _n
    for _d in (1, 2, 3):
        FIELD_LABEL[Field[f"{_lane.name}_B{_d}"]] = f"{_n} T{_d} Blau"
        FIELD_LABEL[Field[f"{_lane.name}_R{_d}"]] = f"{_n} T{_d} Rot"
for _f, _k in CAMP_KIND.items():
    FIELD_LABEL[_f] = f"{_CAMP_NAME[_k]} {'Blau' if CAMP_OWNER[_f] == Team.BLUE else 'Rot'}"
    SHORT_LABEL[_f] = _CAMP_NAME[_k].replace(" Buff", "")
FIELD_LABEL.update({
    Field.PIXEL_TOP: "River Mid oben", Field.PIXEL_BOT: "River Mid unten",
    Field.BARON: "Baron", Field.DRAKE: "Drake",
})
SHORT_LABEL.update({Field.PIXEL_TOP: "River",
                    Field.PIXEL_BOT: "River", Field.BARON: "Baron", Field.DRAKE: "Drake"})


# ------------------------------------------------------------------ graph
def _build_neighbors() -> dict[Field, tuple[Field, ...]]:
    nb: dict[Field, set[Field]] = {f: set() for f in Field}
    for a, b in EDGES:
        nb[a].add(b)
        nb[b].add(a)
    return {f: tuple(sorted(s)) for f, s in nb.items()}


NEIGHBORS: dict[Field, tuple[Field, ...]] = _build_neighbors()


def edge_length(a: Field, b: Field) -> float:
    """Straight-line length of an edge in map units."""
    return math.dist(POS[a], POS[b])


def point_costs(unit: float, detour_lane: float, detour_jungle: float,
                detour_pit: float | None = None) -> dict[Field, dict[Field, int]]:
    """Movement-point cost per edge: round(length * detour / unit), at least 1. Edges touching a camp
    field use the jungle detour (walls), other edges into a pit field the pit detour, all others the
    lane/river one."""
    detour_pit = detour_lane if detour_pit is None else detour_pit
    cost: dict[Field, dict[Field, int]] = {f: {} for f in Field}
    for a, b in EDGES:
        if a in JUNGLE_FIELDS or b in JUNGLE_FIELDS:
            detour = detour_jungle
        elif a in SCUTTLE_FIELDS or b in SCUTTLE_FIELDS:
            detour = detour_pit
        else:
            detour = detour_lane
        c = max(1, round(edge_length(a, b) * detour / unit))
        cost[a][b] = cost[b][a] = c
    return cost


def all_pairs_points(cost: dict[Field, dict[Field, int]]) -> dict[Field, dict[Field, int]]:
    """Shortest point distances between all fields (Dijkstra from every field)."""
    out: dict[Field, dict[Field, int]] = {}
    for src in Field:
        d = {src: 0}
        q = [(0, int(src))]
        while q:
            du, u = heapq.heappop(q)
            fu = Field(u)
            if du > d[fu]:
                continue
            for v, w in cost[fu].items():
                if du + w < d.get(v, 1 << 30):
                    d[v] = du + w
                    heapq.heappush(q, (du + w, int(v)))
        out[src] = d
    return out


def _build_dist() -> dict[Field, dict[Field, int]]:
    """Hop distances (number of edges), for heuristics and rendering."""
    dist: dict[Field, dict[Field, int]] = {}
    for src in Field:
        d = {src: 0}
        q = deque([src])
        while q:
            cur = q.popleft()
            for n in NEIGHBORS[cur]:
                if n not in d:
                    d[n] = d[cur] + 1
                    q.append(n)
        dist[src] = d
    return dist


DIST: dict[Field, dict[Field, int]] = _build_dist()


def lane_field(lane: Lane, pos: int) -> Field:
    return LANE_FIELDS[lane][pos + LANE_DEPTH]


def is_base(field: Field) -> bool:
    return field in (Field.BASE_B, Field.BASE_R)


def base_owner(field: Field) -> Team | None:
    if field == Field.BASE_B:
        return Team.BLUE
    if field == Field.BASE_R:
        return Team.RED
    return None


def map_meta(cost: dict[Field, dict[Field, int]], pdist: dict[Field, dict[Field, int]]) -> dict:
    """Geometry for the viewer: positions scaled to 0..100 (y down), edges with point costs, groups."""
    def scale(p: tuple[int, int]) -> list[float]:
        x, y = p
        return [round(4 + 92 * x / MAP_SIZE, 2), round(4 + 92 * (MAP_SIZE - y) / MAP_SIZE, 2)]

    def xy(f: Field) -> list[float]:
        return scale(POS[f])
    lane_edges = {frozenset(e) for fs in LANE_FIELDS.values() for e in zip(fs, fs[1:])}
    return {
        "xy": {str(int(f)): xy(f) for f in Field},
        "edges": [[int(a), int(b), cost[a][b], "lane" if frozenset((a, b)) in lane_edges else "path"]
                  for a, b in EDGES],
        "pdist": [[pdist[a][b] for b in Field] for a in Field],
        "terrain": {str(int(f)): t for f, t in TERRAIN.items()},
        "lane_fields": [[int(f) for f in LANE_FIELDS[lane]] for lane in Lane],
        "tower_info": {str(int(f)): [int(t), int(lane), d] for f, (lane, t, d) in TOWER_FIELD_INFO.items()},
        "camps": {str(int(f)): [CAMP_KIND[f], int(CAMP_OWNER[f])] for f in CAMPS},
        "scuttle": [int(f) for f in SCUTTLE_FIELDS],
        "river": [int(Field.PIXEL_TOP), int(Field.PIXEL_BOT)],
        "pits": {"drake": int(Field.DRAKE), "baron": int(Field.BARON)},
        # the field sits at the crab's spot; the monster is drawn in its real pit (SR coordinates, point mirrored)
        "pit_xy": {"baron": scale((4950, 10400)), "drake": scale((MAP_SIZE - 4950, MAP_SIZE - 10400))},
        "short": {str(int(f)): n for f, n in SHORT_LABEL.items()},
    }
