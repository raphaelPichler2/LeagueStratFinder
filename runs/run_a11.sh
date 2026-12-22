cd "/d/Games/Claude codes/leaguestrat"
R=v7_anchor11
uv run --group train python -m solvers.ppo --minutes 240 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.006 --ent-end 0.002 --lr 6e-5 --lr-end 1.5e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor10/model.pt --init-pool runs/v7_anchor10 --name $R > runs/$R.out 2>&1
{ echo "== $R (240 min am Stück, init + Pool anchor10, lr 6e-5→1.5e-5, ent 0.006→0.002, Adam-Zustand wird ab jetzt gespeichert)"
  BASE_M=runs/v7_anchor10/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor8/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor10/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt
  echo "== Turnier nach anchor11 (200 pro Paar)"
  uv run --group train python analysis/tournament.py runs/v7_anchor8/model.pt,runs/v7_anchor9b/model.pt,runs/v7_anchor10/model.pt,runs/v7_anchor11/model.pt 200; } >> runs/v8.log 2>&1
