"""Local web UI: watch AI matches and play one side yourself.

    uv run python scripts/serve.py                 # then open http://localhost:8765
    uv run --group train python scripts/serve.py   # also offers the trained KI (runs/*/model.pt)
"""

from __future__ import annotations

import csv
import random
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolgame import Game, Team, load_config  # noqa: E402
from lolgame.session import AGENTS, Session  # noqa: E402

# trained policies (optional: needs the train dependency group). Looked up on every request, so runs that
# start while the server is up appear too; every new match loads the checkpoint fresh (latest training state).
try:
    from solvers.agent import NetAgent  # noqa: E402
except ImportError:
    NetAgent = None


def _models() -> list[Path]:
    return sorted((ROOT / "runs").glob("*/model.pt"), key=lambda p: p.stat().st_mtime)


def refresh_agents() -> None:
    if NetAgent is None:
        return
    for k in [k for k in AGENTS if k.startswith("ki_")]:
        del AGENTS[k]
    models = _models()
    for p in models:
        AGENTS[f"ki_{p.parent.name}"] = (lambda p=p: NetAgent(p))
    if models:
        AGENTS["ki_latest"] = (lambda p=models[-1]: NetAgent(p))     # the run that saved most recently
        AGENTS["ki_snap"] = None                                      # placeholder: resolved per match


def resolve_agent(name: str) -> str:
    """'ki_snap' = a random league snapshot of the newest run, registered under its own name for this match."""
    if name != "ki_snap":
        return name
    models = _models()
    snaps = sorted(models[-1].parent.glob("snap_*.pt")) if models else []
    if not snaps:
        return "ki_latest"
    p = random.choice(snaps)
    key = f"ki_{p.parent.name}_{p.stem}"
    AGENTS[key] = (lambda p=p: NetAgent(p))
    return key


def run_info(name: str) -> dict[str, Any]:
    """Training progress of a run from its metrics.csv (last row)."""
    p = _models()[-1].parent if name == "latest" and _models() else ROOT / "runs" / name
    info: dict[str, Any] = {"name": p.name}
    m = p / "metrics.csv"
    if m.exists():
        rows = list(csv.DictReader(open(m, encoding="utf-8")))
        if rows:
            r = rows[-1]
            info.update(minutes=float(r["minutes"]), games=int(r["games"]), win=float(r["win_rate"]),
                        ret=float(r["mean_return"]), ticks=float(r["mean_ticks"]))
    return info


refresh_agents()

PAGE = ROOT / "viewer" / "app.html"
GAME = Game(load_config())
SESSION: Session | None = None


def _team(v: Any) -> Team | None:
    return None if v in (None, "", "none") else Team(int(v))


def handle(path: str, body: dict[str, Any]) -> dict[str, Any]:
    global SESSION
    if path == "/api/new":
        refresh_agents()
        human = _team(body.get("human"))
        SESSION = Session(GAME, resolve_agent(body.get("blue", "heuristic")), resolve_agent(body.get("red", "heuristic")),
                          int(body.get("seed", 0)), human, random_teams=bool(body.get("draft")))
        SESSION.run_ai_until_human()
    elif SESSION is None:
        raise ValueError("no session, start a match first")
    elif path == "/api/act":
        SESSION.human_step(body["choice"])
    elif path == "/api/takeover":
        SESSION.take_over(int(body["frame"]), _team(body.get("human")))
        SESSION.run_ai_until_human()
    elif path != "/api/state":
        raise ValueError(f"unknown endpoint {path}")
    view = _team(body.get("view"))
    if SESSION.human is not None:
        view = SESSION.human if not body.get("reveal") else None
    return SESSION.snapshot(view)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # keep the console quiet
        pass

    def _send(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/agents":
            refresh_agents()
            self._send(200, json.dumps(sorted(AGENTS)).encode("utf-8"), "application/json")
        elif self.path.startswith("/api/run/"):
            refresh_agents()
            self._send(200, json.dumps(run_info(self.path.rsplit("/", 1)[1])).encode("utf-8"), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            out = handle(self.path, body)
            self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json")
        except Exception as e:  # report rule errors to the UI
            self._send(400, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")


def main() -> None:
    ports = [a for a in sys.argv[1:] if a.isdigit()]
    port = int(ports[0]) if ports else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"LoL Macro UI läuft auf {url} (Strg+C beendet)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
