import json

from lolgame import Game, Phase, Team, load_config
from lolgame.session import Session


def _game():
    return Game(load_config())


def test_spectate_runs_to_end_and_serializes():
    s = Session(_game(), "heuristic", "random", seed=1)
    s.run_ai_until_human()
    assert s.state.terminal
    snap = s.snapshot(None)
    json.dumps(snap)
    assert len(snap["history"]) == len(s.frames) > 0


def test_human_plays_blue_with_fog():
    s = Session(_game(), "heuristic", "heuristic", seed=2, human=Team.BLUE)
    s.run_ai_until_human()
    snap = s.snapshot(Team.BLUE)
    assert snap["legal"] and all(s.state.units[int(u)].team == Team.BLUE for u in snap["legal"])
    # red units in their base are not visible to blue
    assert all(u["hidden"] for u in snap["current"]["units"] if u["team"] == 1)
    for _ in range(30):   # always pick the first legal command
        snap = s.snapshot(Team.BLUE)
        s.human_step({uid: 0 for uid in snap["legal"]})
    assert s.state.tick >= 5


def test_takeover_rewinds_deterministically():
    s = Session(_game(), "heuristic", "heuristic", seed=3)
    s.run_ai_until_human()
    final_a = s.state.to_dict()
    s.take_over(20, None)
    s.run_ai_until_human()
    assert s.state.to_dict() == final_a
    s.take_over(20, Team.RED)
    assert s.state.phase in (Phase.MOVE, Phase.COMBAT, Phase.FARM)
    s.run_ai_until_human()
    assert s.snapshot(Team.RED)["legal"]
