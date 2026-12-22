cd "/d/Games/Claude codes/leaguestrat"
R=v7_anchor9b
uv run --group train python -m solvers.ppo --minutes 50 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.005 --ent-end 0.003 --lr 4.5e-5 --lr-end 3e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor9/model.pt --init-pool runs/v7_anchor9 --name $R > runs/$R.out 2>&1
{ echo "== $R (anchor9 70 min + 50 min Fortsetzung; ench + burst + GA neutral an, champ-rand 0.5)"
  BASE_M=runs/v7_anchor8/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor8/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor7/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt; } >> runs/v8.log 2>&1
