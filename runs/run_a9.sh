cd "/d/Games/Claude codes/leaguestrat"
# wait until the anchor8 chain (training, evals, tournament) is finished
until grep -A8 "== Turnier nach anchor8" runs/v8.log | grep -q "^Elo:"; do sleep 60; done
sed -i 's/^  ench_dmg: 0.0 .*/  ench_dmg: 0.8               # enchanters on (Raphi 2026-12-21)/; s/^  ench_def: 0.0 .*/  ench_def: 0.6/; s/^  burst_k: 0.0 .*/  burst_k: 0.05              # damage timing on (Raphi 2026-12-21)/; s/^  shred_k: 0.0 .*/  shred_k: 0.7/' configs/default.yaml
sed -i 's/^  ga_slope: 0.1 .*/  ga_slope: 0.25              # GA neutral style value (Raphi 2026-12-21), tilts around ga_pivot/; s/^  ga_pivot: 0 .*/  ga_pivot: 24000             # ~minute 18 fight gold: GA+1 for a whole team = +0.01 (heuristic)/' configs/default.yaml
uv run python analysis/sanity.py > runs/sanity_comp2.txt 2>&1
R=v7_anchor9
uv run --group train python -m solvers.ppo --minutes 120 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.01 --ent-end 0.003 --lr 1e-4 --lr-end 3e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor8/model.pt --init-pool runs/v7_anchor8 --name $R > runs/$R.out 2>&1
{ echo "== $R (init + Pool anchor8, ench + burst + GA neutral an, champ-rand 0.5, lr 1e-4→3e-5, ent 0.01→0.003)"
  BASE_M=runs/v7_anchor8/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor8/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor7/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt; } >> runs/v8.log 2>&1
