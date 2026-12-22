#!/usr/bin/env bash
# Expert-iteration cycle: distill "top laner lanes until --switch, then the net" into the net,
# then league-train it. Each cycle starts from the previous cycle's league model and pool.
# Usage: scripts/cycle.sh <start_run> <first_cycle_no> <n_cycles> [minutes]
# Log: runs/cycle.log (one block per cycle incl. head-to-head vs the predecessor).
set -u
cd "$(dirname "$0")/.."
prev=$1; k=$2; n=$3; minutes=${4:-120}
log=runs/cycle.log
for ((i = 0; i < n; i++, k++)); do
  bc=v7_cyc${k}_bc; lg=v7_cyc${k}_league
  echo "=== cycle $k: from $prev ($(date '+%F %T'))" >> $log
  uv run --group train python -m solvers.imitate --games 800 --epochs 6 \
      --late runs/$prev/model.pt --switch 60 --lane-roles top --init runs/$prev/model.pt --name $bc \
      2>&1 | tail -1 >> $log || exit 1
  uv run --group train python -m solvers.ppo --minutes $minutes --opponent league --mix 0.4,0.3,0.15,0.15 \
      --workers 14 --ent 0.02 --lr 1e-4 --lam 0.99 --init runs/$bc/model.pt --init-pool runs/$prev --name $lg \
      > runs/$lg.out 2>&1 || exit 1
  BASE_M=runs/$prev/model.pt uv run --group train python analysis/h2h.py runs/$lg/model.pt 200 2>&1 | tail -1 >> $log
  OPP=heur uv run --group train python analysis/h2h.py runs/$lg/model.pt 200 2>&1 | tail -1 >> $log
  uv run --group train python analysis/topdrift.py runs/$lg/model.pt 2>&1 | tail -1 >> $log
  echo "=== cycle $k done ($(date '+%F %T'))" >> $log
  prev=$lg
done
