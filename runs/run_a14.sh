cd "$(dirname "$0")/.."
# wait for the anchor13 tournament (6th "Elo:" line in v8.log)
until [ "$(grep -c '^Elo:' runs/v8.log)" -ge 6 ]; do sleep 60; done
git add -A && git add -f runs/v7_anchor13/model.pt runs/v7_anchor13/opt.pt
git commit -q -m "anchor13 checkpoint, optimizer state and evals

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015BujuYpDAnqvfGXHt9q4QK" && git push -q origin main
R=v7_anchor14
uv run --group train python -m solvers.ppo --minutes 180 --opponent league --mix 0.4,0.3,0.15,0.15 --workers 14 --ent 0.004 --ent-end 0.0015 --lr 4e-5 --lr-end 1e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor13/model.pt --init-pool runs/v7_anchor13 --name $R > runs/$R.out 2>&1
{ echo "== $R (180 min, init + Pool + Adam anchor13, gleiche Flags, sus-Fix)"
  BASE_M=runs/v7_anchor13/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  CHAMP_RAND=1 BASE_M=runs/v7_anchor13/model.pt uv run --group train python analysis/h2h.py runs/$R/model.pt 400
  OPP=heur uv run --group train python analysis/h2h.py runs/$R/model.pt 200
  uv run --group train python analysis/topdrift.py runs/$R/model.pt
  echo "== Turnier nach anchor14 (200 pro Paar)"
  uv run --group train python analysis/tournament.py runs/v7_anchor11/model.pt,runs/v7_anchor12/model.pt,runs/v7_anchor13/model.pt,runs/v7_anchor14/model.pt 200; } >> runs/v8.log 2>&1
