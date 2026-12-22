"""Map v6 draft: fields placed at real Summoner's Rift coordinates, weighted edges, movement budget per tick.

Standalone (not used by the engine yet). Prints distance checks and writes docs/map_v6_preview.html.

    uv run python analysis/map_v6.py
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

# Map units (Summoner's Rift is ~14800 x 14800, blue base bottom left). Red is the point mirror of blue.
SIZE = 14800
DETOUR_LANE = 1.05       # lanes, river, base: nearly straight paths
DETOUR_JUNGLE = 1.2      # any edge touching a camp field: walls
UNIT = 500               # map units per movement point
BUDGET = 9               # movement points per 15 s tick (9 * 500 = 4500 units ~ 345 MS incl. small losses; boots +1 = +11 %)

# Blue half + neutral fields. Coordinates rounded from the real map (towers exact-ish, camps approximate).
BLUE: dict[str, tuple[int, int]] = {
    "BASE_B": (1550, 1650),
    "TOP_B3": (1170, 4290), "TOP_B2": (1510, 6700), "TOP_B1": (980, 10440),
    "MID_B3": (3650, 3700), "MID_B2": (5050, 4810), "MID_B1": (5850, 6400),
    "BOT_B3": (4280, 1250), "BOT_B2": (6920, 1480), "BOT_B1": (10500, 1030),
    # blue top-side quadrant (between top and mid)
    "GROMP_B": (2110, 8450), "BLUEBUFF_B": (3870, 7900), "WOLVES_B": (3780, 6440),
    # blue bot-side quadrant (between mid and bot)
    "RAPTORS_B": (6940, 5450), "REDBUFF_B": (7860, 4100), "KRUGS_B": (8400, 2700),
}
NEUTRAL: dict[str, tuple[int, int]] = {
    "TOP_M": (2300, 12500), "MID_M": (7400, 7400),
    "BARON": (5000, 10400), "SCUTTLE_TOP": (4400, 9600), "PIXEL_TOP": (6300, 8500),
}

# Blue-side edges; every edge is mirrored to the red side (B<->R, TOP<->BOT, BARON<->DRAKE).
EDGES_BLUE: list[tuple[str, str]] = [
    # lanes
    ("BASE_B", "TOP_B3"), ("TOP_B3", "TOP_B2"), ("TOP_B2", "TOP_B1"), ("TOP_B1", "TOP_M"),
    ("BASE_B", "MID_B3"), ("MID_B3", "MID_B2"), ("MID_B2", "MID_B1"), ("MID_B1", "MID_M"),
    ("BASE_B", "BOT_B3"), ("BOT_B3", "BOT_B2"), ("BOT_B2", "BOT_B1"), ("BOT_B1", "BOT_M"),
    # inner base ring: inhibitor turrets connected along the base wall
    ("TOP_B3", "MID_B3"), ("MID_B3", "BOT_B3"),
    # top-side quadrant: Gromp - Blue - Wolves
    ("TOP_B2", "GROMP_B"), ("TOP_B1", "GROMP_B"), ("GROMP_B", "BLUEBUFF_B"), ("BLUEBUFF_B", "WOLVES_B"),
    ("WOLVES_B", "MID_B2"), ("WOLVES_B", "MID_B1"), ("BLUEBUFF_B", "SCUTTLE_TOP"),
    # bot-side quadrant: Raptors - Red - Krugs
    ("MID_B1", "RAPTORS_B"), ("MID_B2", "RAPTORS_B"), ("RAPTORS_B", "REDBUFF_B"), ("REDBUFF_B", "KRUGS_B"),
    ("KRUGS_B", "BOT_B2"), ("KRUGS_B", "BOT_B1"), ("RAPTORS_B", "PIXEL_BOT"), ("REDBUFF_B", "DRAKE"),
    # river (top half; mirrored gives the bot half)
    ("TOP_M", "BARON"), ("BARON", "SCUTTLE_TOP"), ("SCUTTLE_TOP", "PIXEL_TOP"), ("PIXEL_TOP", "MID_M"),
]

_SWAP = {"B": "R", "R": "B", "TOP": "BOT", "BOT": "TOP", "BARON": "DRAKE", "DRAKE": "BARON"}


def mirror_name(n: str) -> str:
    out = []
    for tok in n.split("_"):
        if tok[0] in "BR" and tok[1:].isdigit():          # tower depth tokens: B3 <-> R3
            tok = _SWAP[tok[0]] + tok[1:]
        out.append(_SWAP.get(tok, tok))
    return "_".join(out)


CAMPS = ("GROMP", "BLUEBUFF", "WOLVES", "RAPTORS", "REDBUFF", "KRUGS")


def is_camp(n: str) -> bool:
    return n.split("_")[0] in CAMPS


def build() -> tuple[dict[str, tuple[int, int]], dict[str, dict[str, float]]]:
    pos: dict[str, tuple[int, int]] = {}
    for n, (x, y) in {**BLUE, **NEUTRAL}.items():
        pos[n] = (x, y)
        pos[mirror_name(n)] = (SIZE - x, SIZE - y)
    pos["MID_M"] = (SIZE // 2, SIZE // 2)
    adj: dict[str, dict[str, float]] = {n: {} for n in pos}
    for a, b in EDGES_BLUE:
        for u, v in ((a, b), (mirror_name(a), mirror_name(b))):
            jungle = any(is_camp(x) for x in (u, v))
            d = math.dist(pos[u], pos[v]) * (DETOUR_JUNGLE if jungle else DETOUR_LANE)
            adj[u][v] = adj[v][u] = max(1, round(d / UNIT))
    return pos, adj


def dijkstra(adj: dict[str, dict[str, float]], src: str) -> dict[str, float]:
    dist = {src: 0.0}
    q = [(0.0, src)]
    while q:
        d, u = heapq.heappop(q)
        if d > dist[u]:
            continue
        for v, w in adj[u].items():
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                heapq.heappush(q, (d + w, v))
    return dist


def main() -> None:
    pos, adj = build()
    n_edges = sum(len(v) for v in adj.values()) // 2
    print(f"{len(pos)} fields, {n_edges} edges, {BUDGET} points/tick of {UNIT} units (15 s)")
    longest = max((w, a, b) for a in adj for b, w in adj[a].items())
    print(f"longest edge {longest[1]}-{longest[2]}: {longest[0]} (must be <= budget)")
    checks = [
        ("BASE_B", "BASE_R"), ("TOP_M", "BOT_M"),
        ("BASE_B", "MID_M"), ("BASE_B", "TOP_M"), ("BASE_B", "BOT_M"),
        ("MID_B1", "MID_R1"), ("TOP_B1", "TOP_R1"),
        ("BASE_B", "REDBUFF_B"), ("BASE_B", "BLUEBUFF_B"),
        ("REDBUFF_B", "TOP_M"), ("REDBUFF_B", "BOT_M"), ("BLUEBUFF_B", "BOT_M"),
        ("MID_M", "BARON"), ("MID_M", "DRAKE"), ("BOT_M", "DRAKE"), ("TOP_M", "DRAKE"),
        ("REDBUFF_B", "REDBUFF_R"),
    ]
    print(f"{'route':28} {'pts':>4} {'ticks':>5}  {'sec':>4}")
    for a, b in checks:
        d = dijkstra(adj, a)[b]
        print(f"{a + ' -> ' + b:28} {d:4.0f} {math.ceil(d / BUDGET):5d}  {d / BUDGET * 15:4.0f}")
    # full clear: Red - Krugs - Raptors - Wolves - Blue - Gromp (blue side, starting red)
    route = ["REDBUFF_B", "KRUGS_B", "RAPTORS_B", "WOLVES_B", "BLUEBUFF_B", "GROMP_B"]
    walk = sum(dijkstra(adj, a)[b] for a, b in zip(route, route[1:]))
    print(f"full-clear walking (6 camps): {walk:.0f} points = {walk / BUDGET * 15:.0f} s")
    write_preview(pos, adj)


def write_preview(pos: dict[str, tuple[int, int]], adj: dict[str, dict[str, float]]) -> None:
    S = 700 / SIZE

    def xy(n: str) -> tuple[float, float]:
        x, y = pos[n]
        return 20 + x * S, 20 + (SIZE - y) * S

    def color(n: str) -> str:
        if n.startswith(("TOP_", "MID_", "BOT_")) and n[-1].isdigit():
            return "#4a90d9" if "_B" in n else "#d9534a"
        if n.startswith("BASE"):
            return "#2a5d9f" if n.endswith("B") else "#9f2a2a"
        if n in ("BARON", "DRAKE"):
            return "#9b59b6"
        if n.startswith(("SCUTTLE", "PIXEL")) or n.endswith("_M"):
            return "#5bc0be"
        return "#3c8d40"

    lines = []
    for a in adj:
        for b, w in adj[a].items():
            if a < b:
                (x1, y1), (x2, y2) = xy(a), xy(b)
                lines.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="#888" '
                             f'stroke-width="2"/><text x="{(x1 + x2) / 2:.0f}" y="{(y1 + y2) / 2:.0f}" '
                             f'fill="#e0bd48" font-size="11" font-weight="600" text-anchor="middle">{w}</text>')
    nodes = []
    for n in pos:
        x, y = xy(n)
        nodes.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="9" fill="{color(n)}"/>'
                     f'<text x="{x:.0f}" y="{y - 12:.0f}" fill="#e8efe9" font-size="8.5" '
                     f'text-anchor="middle">{n}</text>')
    svg = (f'<svg viewBox="0 0 740 740" style="width:100%;max-width:740px;height:auto;background:#0f2420;'
           f'border-radius:10px" role="img" aria-label="Map v6: {len(pos)} Felder an echten Koordinaten, '
           f'Zahlen an den Kanten sind Bewegungspunkte">{"".join(lines)}{"".join(nodes)}</svg>')
    docs = Path(__file__).resolve().parent.parent / "docs"
    (docs / "map_v6.svg").write_text(svg, encoding="utf-8")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Map v6 Entwurf</title></head>
<body style="background:#111;color:#ddd;font-family:sans-serif">
<h3>Map v6: {len(pos)} Felder, Kantenkosten in Bewegungspunkten ({UNIT} Units), {BUDGET} Punkte pro Tick</h3>
{svg}</body></html>"""
    (docs / "map_v6_preview.html").write_text(html, encoding="utf-8")
    print(f"preview: {docs / 'map_v6_preview.html'}")


if __name__ == "__main__":
    main()
