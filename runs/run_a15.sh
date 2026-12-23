cd "$(dirname "$0")/.."
# wait for the exploiter evals (2 h2h lines of v7_exploit_a14 in v8.log)
until [ "$(grep -c 'v7_exploit_a14/model.pt vs' runs/v8.log)" -ge 2 ]; do sleep 60; done
# pool: anchor14 snapshots + the exploiter (PFSP weights it by how often it still wins)
rm -rf runs/pool_a15; mkdir -p runs/pool_a15
cp runs/v7_anchor14/snap_*.pt runs/pool_a15/
cp runs/v7_exploit_a14/model.pt runs/pool_a15/snap_999.pt
R=v7_anchor15
uv run --group train python -m solvers.ppo --minutes 180 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.004 --ent-end 0.0015 --lr 4e-5 --lr-end 1e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --spirit 0.3,1.0 --init runs/v7_anchor14/model.pt --init-pool runs/pool_a15 --name $R > runs/$R.out 2>&1
{ echo "== $R (180 min, init + Adam anchor14, Pool anchor14 + Exploiter, Team-Spirit tau 0.3→1.0)"
  BASE_M=runs/v7_anchor14/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor14/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_exploit_a14/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt
  echo "== Turnier nach anchor15 (200 pro Paar)"
  uv run --group train python analysis/tournament.py runs/v7_anchor12/model.pt,runs/v7_anchor13/model.pt,runs/v7_anchor14/model.pt,runs/v7_anchor15/model.pt 200; } >> runs/v8.log 2>&1
