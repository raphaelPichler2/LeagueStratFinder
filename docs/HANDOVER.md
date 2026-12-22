# Übergabe auf einen anderen Rechner

Stand: siehe letzter Status-Eintrag in `CLAUDE.md`.

## Was im Repo ist
- Code (`lolgame/`, `solvers/`, `analysis/`, `scripts/`, `tests/`, `viewer/`), Configs, Doku, alle Logs (`runs/*.log`, `runs/*.out`, `runs/*/metrics.csv`).
- Checkpoints (`*.pt` sind per `.gitignore` ausgeschlossen und nur für das Übergabe-Set mit `git add -f` drin):
  - `runs/v7_anchor3|4b|5|6|7|8|9b|10/model.pt` (Turnier-Gegner),
  - `runs/v7_anchor11/model.pt` + `opt.pt` (Adam-Zustand) + die Snapshots (Liga-Pool zum Weitertrainieren).
- Nicht drin: ältere Läufe, `runs_archive*`, Snapshots älterer Läufe (bleiben auf dem alten Rechner).

## Setup
1. Python über uv: `uv sync --group train` (PyTorch mit CUDA 12.6, siehe `pyproject.toml`; ohne NVIDIA-GPU läuft Training auf der CPU sehr langsam).
2. `uv run pytest -q` muss grün sein.
3. Viewer: `uv run --group train python scripts/serve.py` → http://localhost:8765
4. Weitertrainieren (Beispiel, Werte vom letzten Lauf anpassen):
   `uv run --group train python -m solvers.ppo --minutes 240 --opponent league --mix 0.4,0.3,0.15,0.15 --workers <Kerne-2> --ent 0.006 --ent-end 0.002 --lr 6e-5 --lr-end 1.5e-5 --lam 0.99 --steps 256 --epochs 2 --minibatch 4096 --anchor-coef 0.1 --anchor-ticks 60 --anchor-roles top --pfsp --champ-rand 0.5 --init runs/v7_anchor11/model.pt --init-pool runs/v7_anchor11 --name v7_anchor12`
   (`opt.pt` neben dem `--init`-Modell wird automatisch geladen.)
5. Eval: `BASE_M=runs/v7_anchor11/model.pt uv run --group train python analysis/h2h.py runs/v7_anchor12/model.pt 400`, Turnier: `uv run --group train python analysis/tournament.py a.pt,b.pt,c.pt 200`.

## Hinweise
- `runs/run_a*.sh` enthalten den alten Pfad `/d/Games/Claude codes/leaguestrat` (nur Historie). Neue Skripte relativ zum Repo schreiben.
- `--workers`: auf dem alten Rechner 14 (16 Threads). RAM: Imitation (`solvers/imitate.py`) nie parallel zu Training, braucht ~10 GB Spitze.
- `analysis/scratch/`: Hilfsskripte aus den Sitzungen (Kalibrierung, h2h-Varianten), nicht gepflegt.

## Arbeitsabsprachen mit Claude (früher nur im lokalen Claude-Gedächtnis)
- Raphi gibt Claude freie Hand bei Trainingsrichtung, Architektur, Subagenten und Research (Ziel: KI spielt den Sim nahezu optimal). Regeländerungen am Sim aber immer erst mit Raphi absprechen.
- Modellstärke vor allem im direkten Vergleich mit anderen Modellen messen (Vorgänger, Turnier, Exploiter); die Heuristik zu schlagen ist nur eine Untergrenze.
- Autonomer Loop: `/loop` ohne Intervall mit dem Prompt aus `docs/HANDOVER.md` → Abschnitt „Loop-Prompt“.

## Loop-Prompt
Arbeite autonom am LoL Macro Solver weiter (Ziel: KI spielt den Sim nahezu optimal; Raphi hat freie Hand gegeben, siehe CLAUDE.md und docs/HANDOVER.md). Bei jedem Durchlauf: Stand prüfen (laufende Trainings, runs/v8.log, runs/cycle.log, Research-Bericht docs/research_training.md), Ergebnisse auswerten, nächsten sinnvollen Schritt entscheiden und starten (Training, Eval, Code-Verbesserung, Subagenten für Research/Analyse), CLAUDE.md-Status aktualisieren. GPU/CPU nie leer laufen lassen, Imitation nie parallel zu Training (RAM). Regeländerungen am Sim nicht ohne Raphi. Kurzer deutscher Statusbericht pro Durchlauf.
