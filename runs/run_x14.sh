cd "$(dirname "$0")/.."
R=v7_exploit_a14
uv run --group train python -m solvers.ppo --minutes 60 --opponent league --mix 0,1,0,0 --snap-every 99999 --workers 14 --ent 0.03 --lr 3e-4 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --champ-rand 0.5 --init runs/v7_anchor14/model.pt --name $R > runs/$R.out 2>&1
{ echo "== $R (60 min nur gegen eingefrorenes anchor14, ent 0.03, lr 3e-4) = Exploitability-Schätzung"
  BASE_M=runs/v7_anchor14/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  BASE_M=runs/v7_anchor13/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 200; } >> runs/v8.log 2>&1
