cd "/d/Games/Claude codes/leaguestrat"; R=v7_anchor5
uv run --group train python -m solvers.ppo --minutes 120 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.02 --lr 1e-4 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --init runs/v7_anchor4b/model.pt --init-pool runs/pool_a5 --name $R > runs/$R.out 2>&1
{ echo "== $R (init + Pool anchor4b)"
  BASE_M=runs/v7_anchor4b/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor3/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt; } >> runs/v8.log 2>&1
