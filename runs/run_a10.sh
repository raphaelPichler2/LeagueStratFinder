cd "/d/Games/Claude codes/leaguestrat"
until grep -A6 "== v7_anchor9b" runs/v8.log | grep -q "Top in Top-Lane"; do sleep 60; done
R=v7_anchor10
uv run --group train python -m solvers.ppo --minutes 120 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.01 --ent-end 0.003 --lr 1e-4 --lr-end 3e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor9b/model.pt --init-pool runs/v7_anchor9b --name $R > runs/$R.out 2>&1
{ echo "== $R (init + Pool anchor9b, gleiche Regeln/Flags)"
  BASE_M=runs/v7_anchor9b/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor9b/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt
  echo "== Turnier nach anchor10 (ench/burst/GA-Regeln, 200 pro Paar)"
  uv run --group train python analysis/tournament.py runs/v7_anchor7/model.pt,runs/v7_anchor8/model.pt,runs/v7_anchor9b/model.pt,runs/v7_anchor10/model.pt 200; } >> runs/v8.log 2>&1
