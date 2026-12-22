cd "/d/Games/Claude codes/leaguestrat"
until grep -q "== Draft-Value-Check anchor7" runs/v8.log && [ $(grep -c "Value-Favorit gewinnt" runs/v8.log) -ge 2 ]; do sleep 60; done
sed -i 's/^  minions: false .*/  minions: true               # own minions (front + waves on the way) see their field (Raphi 2026-12-21)/' configs/default.yaml
R=v7_anchor8
uv run --group train python -m solvers.ppo --minutes 120 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.01 --ent-end 0.003 --lr 1e-4 --lr-end 3e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor7/model.pt --init-pool runs/v7_anchor7 --name $R > runs/$R.out 2>&1
{ echo "== $R (init + Pool anchor7, Minion-Sicht an, champ-rand 0.5, lr 1e-4→3e-5, ent 0.01→0.003)"
  BASE_M=runs/v7_anchor7/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor5/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt
  echo "== Turnier nach anchor8 (200 pro Paar)"
  uv run --group train python analysis/tournament.py runs/v7_anchor4b/model.pt,runs/v7_anchor5/model.pt,runs/v7_anchor6/model.pt,runs/v7_anchor7/model.pt,runs/v7_anchor8/model.pt 200; } >> runs/v8.log 2>&1
