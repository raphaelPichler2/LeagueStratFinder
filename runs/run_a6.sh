cd "/d/Games/Claude codes/leaguestrat"
# wait for the anchor5 evals (last line of its block is the top-drift line)
until grep -q "v7_anchor5/model.pt: Top in Top-Lane" runs/v8.log; do sleep 60; done
sed -i 's/^  mix_max: 0.0 .*/  mix_max: 0.10               # full AD\/AP team: -10 % fight damage (comp_lab: ~42 % vs mixed)/; s/^  cc_k: 0.0 .*/  cc_k: 0.45                  # comp_lab: no CC vs CC 4 30 %, funnel vs even 56 % (without CC 62 %)/; s/^  cc_escape: 0.0 .*/  cc_escape: 1.5              # escape logit per unit of CC load (1 - e^-load) above the reference/' configs/default.yaml
uv run python analysis/sanity.py > runs/sanity_comp.txt 2>&1
R=v7_anchor6
uv run --group train python -m solvers.ppo --minutes 120 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.02 --lr 1e-4 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor5/model.pt --init-pool runs/v7_anchor5 --name $R > runs/$R.out 2>&1
{ echo "== $R (init + Pool anchor5, Comp-Regeln AD/AP + CC, champ-rand 0.5)"
  BASE_M=runs/v7_anchor5/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor5/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt; } >> runs/v8.log 2>&1
