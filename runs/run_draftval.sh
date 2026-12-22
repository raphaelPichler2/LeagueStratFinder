cd "/d/Games/Claude codes/leaguestrat"
until grep -q "v7_anchor7/model.pt: Top in Top-Lane" runs/v8.log; do sleep 60; done
{ echo "== Draft-Value-Check anchor7"
  CHAMP_RAND=1 uv run --group train python analysis/draft_value.py runs/v7_anchor7/model.pt 400
  CHAMP_RAND=0 uv run --group train python analysis/draft_value.py runs/v7_anchor7/model.pt 400; } >> runs/v8.log 2>&1
