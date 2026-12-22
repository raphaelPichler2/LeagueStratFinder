# Counter-/Synergie-Daten (Recherche 2026-12-21, nichts gescrapt)

- Riot API (Personal Key, 100 Req/2 min pro Region): ~40-60k Ranked-Matches/Tag pro Cluster (EUROPE + ASIA parallel ~2x), match-v5 hat Champion, teamPosition, Bans, Win, Patch. Private Analyse passt zum Personal-Key-Zweck; nur PUUID-freie Aggregate behalten.
- Seiten nur als Referenz: OP.GG verbietet Scraping (https://op.gg/policies/agreement); LoLalytics hat Delta 2 (normalisiert gegen beide Champion-WRs, Lane/vs-Lane/Tier/Patch, ToS nicht gefunden); lolstats.gg Bot-Duo-Synergie; LeaguePhD (regularisierte Logit-Regression auf Comps).
- Methode: regularisierte logistische Regression mit Champion-Haupteffekten + geschrumpften Paar-Termen (Faktorisierungsmaschine / N(0, tau^2), tau per CV), Patch-Gewicht ~0.7^Alter, Spieler-Kovariaten (Spiele auf dem Champion, WR auf anderen Champions).
- Groessen: starke Lane-Counter nach Normalisierung ~+-2-5 WR-Punkte (Rohwerte bei n<500 meist Rauschen, SE 2.5-4 Punkte), Top-Duo-Synergien ~+3 (Jinx+Braum 54.8 %, 17.5k Spiele). Draft allein sagt nur ~55-60 % voraus (Dota AUC ~0.7).
- Folgerung fuer den Sim: Counter-Bonus klein halten, ~2-4 WR-Punkte im Lane-Duell.
