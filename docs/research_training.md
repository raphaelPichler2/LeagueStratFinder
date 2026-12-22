# Training research: fixing drift, credit assignment and self-play cycling

Date: 2026-12-20. Scope: what large game AIs did about the problems seen in `v7_*` runs, and what is worth building here on one RTX 3070 at ~4k steps/s.
Labels: **[S]** = the source says so, **[I]** = my own inference for this project, **[R]** = recalled from the paper but not re-checked in this session (check before you rely on the exact number).

## Executive summary

- **Diagnosis [I]:** The top-lane drift is mostly a **temporal-exploration problem**, and multi-unit credit assignment is the smaller part. Going to lane for one tick is worth roughly nothing. The payoff (+0.28 to +0.57) only comes from a commitment of about 60 ticks. Per-tick entropy noise never samples that commitment, so PPO never sees evidence for it. Meanwhile the roam kills pay out within a few ticks. Better per-unit baselines do not change this. Something has to **anchor** the good behaviour or **inject** committed trajectories. Every large system with a strong prior did one of the two: AlphaStar used a KL to its supervised policy, JueWu used teacher distillation, OpenAI Five used solo rewards early on.
- **The current batch is far too small for a ±1 outcome over 150 ticks [I].** One update uses 14×8×64 ≈ 7.2k steps, which is about 50 games' worth, and gets 4 epochs. OpenAI Five used 1–3M steps per update [S]. The ±0.2 swings between checkpoints match update noise plus opponent noise.
- **Recommendation 1: KL/BC anchor to a laning teacher during league PPO (AlphaStar style).** Each worker computes the teacher action on the learner's own states (DAgger-style labels). The loss adds `λ·CE(π_unit, a_teacher)`, applied only for tick < 60 and only for units in laning roles. Start at λ = 0.1 per unit-decision (relative to the normalised PG loss) and decay slowly, or keep it on through tick 40. Effort: 4–6 h. This acts directly on the drift. The same KL code also serves Recommendation 3.
- **Recommendation 2: bigger and steadier updates, plus PFSP and a fixed evaluation panel.** Set `--steps 256` so one batch is about 29k steps, use 2 epochs and minibatch 4096, and save the Adam state across runs. Sample snapshots with PFSP weights f(x) = (1−x)², where x is the win rate against that snapshot. Track a payoff matrix over a frozen panel and fit Elo/Bradley-Terry or use Nash averaging. Effort: 3–4 h. This tackles the oscillation and makes progress measurable.
- **Recommendation 3: per-unit solo rewards with team-spirit annealing (OpenAI Five), or alternatively UPGO/self-imitation on teacher-segment rollouts.** Split the potential-based shaping into per-unit terms: own gold + level value, plus a small lane-presence/farm signal. Mix as r_i = (1−τ)·r_i^solo + τ·r̄_team with τ going 0.3 → 1.0 over the run. Effort: 3–5 h, because per-unit advantages already exist in the `entity_cr` path.
- **Prefix-critic decomposition:** sound. With β = 1 it is an unbiased action-dependent control variate, provided the critic is consistent (details in section 2). Do not expect much from it, though. The literature says action-dependent baselines usually give small gains when long-horizon variance dominates [S, Tucker et al.].
- **Not worth it now:** full R-NaD, PBT, decision-time search, and large exploiter leagues. One cheap step is: one main exploiter restarted per cycle, with its snapshots added to the pool. That doubles as the exploitability measurement (section 4).

---

## 1. How the big systems handled the four problems

### AlphaStar (StarCraft II) — Vinyals et al., Nature 2019, https://www.nature.com/articles/s41586-019-1724-z, blog https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
- **(a) Drift away from delayed-payoff behaviour:**
  - The RL loss keeps a **KL toward the supervised (human-imitation) policy** for the whole run [S, also described in the TStarBot-X reimplementation: loss = V-trace + UPGO + entropy + distillation, https://arxiv.org/abs/2011.13729].
  - Agents are also conditioned on a **statistic z** sampled from a human replay: the first 20 build-order steps plus unit counts [S]. Pseudo-rewards reward following z: edit distance on the build order, Hamming distance on units [R]. The pseudo-rewards are active only part of the time, about 25 % for main agents [R].
  - The paper's ablations show large drops without the human prior or without z [R]. Exploration over long strategies came from z, not from entropy.
  - **[I] The z idea maps to us directly:** z = an early plan per unit, such as "laning role until tick k" versus "roam".
- **(b) Credit assignment:** there is one agent, so there is no multi-unit problem. Temporal credit used V-trace, TD(λ) and **UPGO** [S]. UPGO bootstraps from the value only where the behaviour action looked worse than the value. Where the trajectory beat the value, it keeps the actual return. That reinforces better-than-expected trajectories without letting bad tails drag them down.
- **(c) Cycling:** the league had main agents, **main exploiters** (train only against the current mains) and **league exploiters** (train against the whole league) [S].
  - Main agents' opponent mix: about 35 % self-play, 50 % PFSP over all past players, 15 % PFSP over forgotten players or main exploiters [R]. TStarBot-X reports 25/60/15 as "similar to AlphaStar" [S].
  - PFSP weights: f_hard(x) = (1−x)^p and f_var(x) = x(1−x) [S, survey https://arxiv.org/html/2408.01072v4].
  - Exploiters reset to the supervised policy roughly every 24 h or 2 days, or once they beat their target at > 70 % [S, via TStarBot-X].
- **(d) Exploitability:** measured with exploiters' win rates against the mains, plus human MMR.

### OpenAI Five (Dota 2) — Berner et al. 2019, https://arxiv.org/abs/1912.06680 (HTML: https://ar5iv.labs.arxiv.org/html/1912.06680)
- **(a)/(b) Rewards and credit:**
  - **Team spirit [S]:** r_i = (1−τ)·ρ_i + τ·ρ̄. Five's schedule took τ from **0.3 up to 1.0**. The Rerun went 0.3 → 0.8 and reached Five's level before hitting 1.0. The baseline ablation kept τ = 0.3.
  - The shaped reward has **solo** components (death, last hits, kills) and **team** components (towers, win = 5). Rewards are symmetrised by subtracting the opposing team's reward [S].
  - The **horizon was annealed** from γ = 0.998 (46 s half-life) to 0.9997 (5 min) [S, blog https://openai.com/index/openai-five]. GAE λ = 0.95 [S].
  - **[I] Comparison with us:** our γ = 0.9975 per 15 s tick is a half-life of ~69 ticks ≈ 17 min, which is already longer than Five's final horizon. The horizon is not our bottleneck. Exploration and variance are.
- **Scale and optimisation [S]:**
  - Batch 1–3M timesteps per update (2.95M at peak), a 4096-unit LSTM, 159M parameters.
  - Learning rate 5e-5 decaying to ~1e-6. Entropy 0.01 → 0.001. PPO clip 0.2.
- **(c) Cycling [S]:** 80 % of games are latest-vs-latest and 20 % are against past versions. Past opponents are sampled by softmax over quality scores q_i. When the agent beats opponent i, q_i ← q_i − η/(N·p_i), with η = 0.01.
- **Surgery [S]:** over 20 function-preserving (Net2Net-style) model or environment changes during 10 months of training. The from-scratch "Rerun" used 150 PF-days against 770–820 and still beat final Five at 98 %. So surgery saved compute but carried some path-dependence cost.
- **[I] Relevance:** our `load_checkpoint` with zero-filled new input weights is already surgery. The Rerun lesson suggests a periodic from-scratch distillation, like `v7_hyb_bc`, is healthy.

### JueWu (Honor of Kings, Tencent) — "Towards Playing Full MOBA Games with Deep RL", NeurIPS 2020, https://arxiv.org/abs/2011.12692; "Mastering Complex Control in MOBA Games", AAAI 2020, https://arxiv.org/abs/1912.09729
- **(a) Curriculum self-play learning [S]:**
  1. Teachers are trained on fixed lineups (half-size nets; Elo plateaus after about 72 h).
  2. A **multi-teacher policy distillation** into one student follows (about 48 h; the student lands slightly below the teachers).
  3. RL continues from the student.
  - Ablation: with 40 heroes the from-scratch baseline never converged and stayed about 400 Elo below after 480 h. CSPL finished in about 336 h.
  - **[I]** This is the same loop we run by hand (heuristic/hybrid teacher → BC → league PPO), but repeated from stronger teachers. JueWu also starts RL from a distilled net and does not regularise afterwards. Their RL phase does not have our lane drift, probably because the batch is huge and per-hero reward components are dense.
- **(b) Credit assignment [S]:** a **multi-head value** with one head per reward group (farming, KDA, damage, pushing, win/lose), combined as a weighted sum. **[I]** Separate heads cut critic variance and make per-hero solo terms learnable. That is the same motivation as team spirit.
- **Off-policy robustness [S]:** **dual-clip PPO**, which bounds the ratio by c = 3 when the advantage is negative (ε = 0.2). This matters when rollouts come from a stale policy or a teacher.
- **Compute [S]:** a resource unit is 320 GPUs + 35k CPUs. **[I]** Our budget is roughly 3–4 orders of magnitude smaller.

### DeepNash / R-NaD (Stratego) — Perolat et al., Science 2022, https://arxiv.org/abs/2206.15378
- **(c) Cycling [S]:** the reward is transformed as r − η·log(π/π_reg) + η·log(π_opp/π_opp,reg) with **η = 0.2**. The game is solved to the fixed point with NeuRD, then π_reg ← π_fixed. The outer loop ran Δ_m = 10k–100k learner steps per iteration over 7.21M steps, at batch 768 trajectories. V-trace estimates use full trajectories with no bootstrapping.
- **(d) Exploitability [S]:** a best response is called intractable, so evaluation is ≥ 97 % against bots and 84 % against top humans. Low-probability actions are also thresholded at test time (ε = 0.03).
- **[I]** The useful piece for us is the **KL-to-reference regulariser with a periodically updated reference**. A cheaper relative with the same idea is Magnetic Mirror Descent (Sokota et al. 2022, https://arxiv.org/abs/2206.05825): PPO plus KL to a "magnet" policy, which provably converges in two-player zero-sum games. Both reuse the KL machinery from Recommendation 1.

### Pluribus / ReBeL / Student of Games
- Pluribus: https://www.science.org/doi/10.1126/science.aay2400. ReBeL: https://arxiv.org/abs/2007.13544. Student of Games: https://arxiv.org/abs/2112.03178.
- **[S]** These systems avoid policy drift by **search at decision time** over public belief states, with value nets at the leaves. Exploitability is measured exactly in small games and with local best response (LBR) in large ones.
- **[I]** Search over 10^5–10^6 joint actions per unit-tick with fog is not affordable yet. It belongs in plan step 5, once the rules are stable.

### Gran Turismo Sophy — Wurman et al., Nature 2022, https://www.nature.com/articles/s41586-021-04357-7
- **[S]** QR-SAC (distributional, off-policy). Training used a **curated mixture of start scenarios**, such as specific overtaking situations and slipstream setups, so that rare but decisive situations got enough samples. Hand-weighted etiquette penalties were added.
- **[I]** The transferable trick: start some episodes from saved states. For example, start 10 % of games at tick 40–60 from hybrid-teacher trajectories where all lanes are held. The value net then learns what a held lane is worth. That is cheap in a pure-Python sim (deepcopy the state), but it fixes the value function, not the early policy.

---

## 2. Multi-agent credit assignment and the prefix critic

### Key literature
- **MAPPO** (Yu et al. 2021, https://arxiv.org/abs/2103.01955) [S]:
  - A centralised value plus independent per-agent PPO beats most specialised methods on SMAC, MPE and Hanabi.
  - The things that matter: value normalisation (PopArt), agent-specific global state, **few epochs on hard tasks** (data reuse hurts), clip ≤ 0.2, large batches, and death masking.
- **HAPPO/HATRPO** (Kuba et al. 2021, https://arxiv.org/abs/2109.11251) [S]:
  - The **multi-agent advantage decomposition** A(s, a^{1:n}) = Σ_i A(s, a^{1:i−1}, a^i).
  - Agents are updated sequentially in a **random order** each iteration, each weighted by the product of the earlier agents' ratios. This gives monotonic improvement guarantees.
- **Multi-Agent Transformer, MAT** (Wen et al. 2022, https://arxiv.org/abs/2205.14953) [S]: an encoder gives V(o), and an autoregressive decoder outputs actions one agent at a time, trained with PPO. That turns team-action search into sequential single-agent decisions.
- **Fu et al. 2022** (https://arxiv.org/abs/2206.07505) [S]: factored (independent) policies cannot represent multimodal joint optima. Autoregressive policies can.
- **COMA** (Foerster et al. 2017, https://arxiv.org/abs/1705.08926) [S]: counterfactual baseline Σ_{a'} π(a')·Q(s, a^{−i}, a'). On SMAC it was outperformed by MAPPO in later benchmarks.
- **Action-dependent factorised baselines** (Wu et al., ICLR 2018, https://arxiv.org/abs/1803.07246) [S]: when the policy factorises, the baseline for component i may depend on all other components' actions and stays unbiased.
- **Tucker et al. 2018**, "The Mirage of Action-Dependent Baselines" (https://arxiv.org/abs/1802.10031) [S]: in practice the variance reduction was small, because state and trajectory variance dominate. Several reported gains came from implementation artefacts.
- **Difference rewards** (Wolpert & Tumer; Agogino & Tumer) need a simulator rollout without agent i. That is affordable in a pure-Python sim but costs 5× rollouts. COMA's learned Q is the amortised version.

### What MOBA AIs actually use per hero
- **OpenAI Five [S]:** one shared network executed per hero, with per-hero solo rewards mixed by team spirit. A single value per hero over the mixed reward.
- **JueWu [S]:** grouped reward heads, and the reward components (KDA, farming) are hero-level.
- **[I]** Neither uses counterfactual critics. Both get per-hero credit from **dense solo reward terms**, not from clever baselines. That is the strongest hint for us.

### Is our `CreditPolicy` decomposition sound? Analysis [I]
The code (`solvers/ppo.py` line 226) uses `uadv_i = (q_{i+1} − q_i) + β·(R − q_5)`, where R is the GAE(λ) return.
- **With β = 1 it is unbiased (given a consistent critic).** Rewrite it as uadv_i = R − q_i − (q_5 − q_{i+1}).
  - q_i depends only on a_{<i}. Under the **factored** policy, a_{<i} is independent of a_i given s, so q_i is a valid baseline (Wu et al.).
  - The term q_5 − q_{i+1} depends on a_i, but its expectation over a_{>i} given a_{≤i} is zero **if** q_{i+1} = E_{a_{>i}}[q_5]. In that case it is an unbiased control variate that removes the noise from later units' actions.
  - So the estimator is unbiased exactly to the extent that the prefix critics are mutually consistent. Regressing every q_k on the same R makes them consistent in expectation, so that holds.
- **β < 1 trades bias for variance.** It shrinks the shared "luck" term R − q_5 (opponent actions, fight dice, future ticks) and leans on the critic. Bias then grows with critic error. Keep β ∈ [0.5, 1]; start at 1 and only lower it if the curves are noisy.
- **Fixed order gives unequal baselines.** The unit in position 5 gets the best baseline and unit 1 the worst. HAPPO and MAT randomise the order. Cheap fix: random permutation per sample, with a unit-ID embedding already present in the tokens.
- **The policy is factored, so the decoder only critiques.** Correlated team plans, such as two units both going bot, still can't be represented. If you later want MAT-style coordination, sample actions through the same decoder (the `entity_ar` path).
- **Expected gain is modest (Tucker et al.).** Our dominant variance is 150 ticks of opponent plus dice, not the teammates' actions. The decomposition does nothing for the drift mechanism in the executive summary. Use it, but don't count on it.
- **Advantage normalisation** over all unit-decisions jointly is fine. Normalising per position would distort the relative credit between positions.

---

## 3. Interventions ranked by expected gain per engineering day (our budget)

| # | Intervention | Addresses | Effort | Starting point | Expected gain [I] |
|---|---|---|---|---|---|
| 1 | **KL/BC anchor to laning teacher** on own states, early ticks only | drift (a) | 4–6 h | λ = 0.1 on CE(π, a_teacher) for tick < 60 and roles top/mid/bot/supp; anneal to 0.02 over ~120 min, or keep. If a net teacher is used: KL(π_teacher ‖ π), coefficient 0.05–0.1 | High: directly stops the drift that costs +0.3–0.5 |
| 2 | **Batch ↑, epochs ↓, Adam state saved** | oscillation | 1–2 h | steps 256 (~29k/update), epochs 2, minibatch 4096, lr 1e-4 → cosine to 3e-5, entropy 0.02 → 0.005 | Medium-high, nearly free |
| 3 | **PFSP over snapshots + fixed panel Elo** | cycling (c), measurement (d) | 3 h | weight ∝ (1 − winrate)², winrate EMA over the last 200 games per snapshot; panel of 6–8 frozen nets + 2 heuristics | Medium; mainly makes progress visible |
| 4 | **Per-unit solo shaping + team spirit** | credit (b), drift | 3–5 h | per-unit Φ_i = own gold + level value (+ 0.25 × lane farm share); τ 0.3 → 1.0 linearly over the run; keep the win reward team-level | Medium; τ < 1 changes the optimum, so anneal fully |
| 5 | **UPGO or self-imitation (SIL)** on mixed rollouts, where in 10–20 % of envs one random laning unit follows the teacher until tick 60 (behaviour data) | drift (exploration) | 6–8 h | UPGO target for those episodes; importance-truncate with ρ̄ = 1 (V-trace) or dual-clip c = 3; SIL (Oh et al. 2018, https://arxiv.org/abs/1806.05635) only on R > V | Medium-high, but more moving parts than #1 |
| 6 | **One main exploiter per cycle**, snapshots into the pool | cycling, exploitability | 2 h (exists as a manual run) | 60 min vs frozen main, init = main, ent 0.03; reset each cycle | Medium; provides the metric from section 4 |
| 7 | **Plan latent z per unit** (AlphaStar z): role or plan sampled at tick 0 from a teacher distribution, policy conditioned on it, pseudo-reward for adhering, active 25 % of games | exploration of long plans | 1.5–2 days | z ∈ {lane, roam-early, jungle-cover} per unit; pseudo-reward 0.01 per adhering tick until tick 60 | High ceiling, high effort; do it only if #1 + #5 plateau |
| 8 | MMD / R-NaD-style magnet KL to a periodically updated reference | cycling | +2 h on top of #1 | KL coefficient 0.05–0.2, reference = snapshot every 15–30 min | Low-medium; cycling is not yet our main loss |
| 9 | Curated start states (Sophy) | value accuracy in rare states | 4 h | 10 % of episodes start at tick 40–60 from hybrid games | Low-medium |
| — | PBT, full R-NaD, decision-time search, big leagues | — | days–weeks | — | Not at 4k steps/s |

Notes on #1 [I]:
- The heuristic teacher is cheap to query in the worker on the same state, so labels arrive with the rollout. This is DAgger, not plain BC, so it fixes the distribution shift that plain BC distillation suffers from.
- Restricting it to early ticks and laning roles leaves the late game free for RL.
- It is the minimal version of what AlphaStar (KL to the supervised policy, kept throughout) and Kickstarting (Schmitt et al. 2018, https://arxiv.org/abs/1803.03835, distillation weight annealed) did.
- Monitor two things: top-in-top-lane % in the first 5 min (target ≥ 80 %), and the role-forcing probes against the current model. A probe gain near 0 means the anchor is doing its job. If the probe gain goes negative, lower λ.

Notes on #4 [I]:
- Per-unit potential shaping is still potential-based per unit. The τ-mixture biases each unit toward its own farm while τ < 1, and that bias disappears at τ = 1.
- Five annealed over months [S]. For us, linear over one 120-min run is a guess.

---

## 4. Measuring progress and approximating exploitability on this budget

- **Statistical power [I]:** with payoff in [−1, 1] and SD about 0.95, 200 games give SE ≈ 0.07. Telling apart a +0.1 change reliably (2σ) needs about 400–800 games, which is 7–14 min at our throughput. Keep paired drafts with sides swapped (already done) and fix the draft seeds across comparisons (common random numbers). That cuts variance noticeably.
- **Fixed panel, not "vs predecessor" [I]:**
  - Freeze 6–8 nets: league5, hyb_league1, hyb2_league1, hyb3_league1, hyb3_league2, and each exploiter. Add heuristic v1 and v2.1.
  - Play every new checkpoint against the whole panel with 200 games per pair. Fit Bradley-Terry/Elo on win rates, or a least-squares rating on the payoff.
  - Comparing only against the predecessor hides cycles. A panel reveals them: payoff against an old model drops while the rating against the latest rises.
- **Nash averaging** (Balduzzi et al. 2018, https://arxiv.org/abs/1806.02643) [S]: solve the zero-sum meta-game on the panel payoff matrix. Score each agent against the max-entropy Nash mixture. That makes the score invariant to redundant panel members, so five near-identical heuristic-beaters cannot inflate it. α-Rank (https://arxiv.org/abs/1903.01373) is an alternative. **[I]** With ≤ 12 agents, a 30-line LP via scipy is enough.
- **Approximate exploitability** (Timbers et al. 2020, "Approximate exploitability: learning a best response", https://arxiv.org/abs/2004.09677) [S]: train a best response against the frozen target. Its win rate is a lower bound on exploitability.
  - **[I] Our version:**
    - **Fixed-budget exploiter:** 45–60 min PPO, init = target, entropy 0.03, opponent frozen. Report the exploiter's payoff against the target after a fixed budget, with the same budget for every checkpoint compared.
    - `v7_exploit1` already did this: +0.21 against league5.
    - About 1 h of compute per measurement, so measure once per cycle, not per checkpoint.
  - **Cheap targeted BR probes [I]:** the existing scripted deviations (role lanes until tick 60, Mid-stack, Top+Jungle laning) are handcrafted partial best responses. Keep them as a fixed probe suite of about 6 probes × 200 games and report the max gain. It is not an upper bound, but it catches exactly the drift seen so far, in minutes instead of an hour.
  - **[I] Also log the exploiter's own trajectory:** if a 60-min exploiter rediscovers laning, that confirms the drift is an exploration failure of the main agent rather than a sim property.
- **Report per cycle:**
  - panel Nash-average rating
  - exploiter margin
  - max probe gain
  - role-occupancy stats for the first 5 min
  - payoff against both heuristics

---

## Concrete next-cycle plan [I]

1. Implement #2 (config only) and #3 (PFSP + panel script), and run them on the current best `v7_hyb3_league2`.
2. Implement #1 with the v2.1 lane teacher (`group_minute` 99) as label source for tick < 60. Run 120 min with λ = 0.1. Compare against an identical run with λ = 0 using the panel, the probes and the exploiter.
3. If drift is gone but strength plateaus, add #4 (team spirit), then #5 (UPGO on teacher-segment rollouts). Consider #7 (plan latent) only after that.
4. Move the new entity/credit net (`entity_cr`) in through distillation from the best MLP (surgery-style, as JueWu and OpenAI Five did). Run it with the same anchor, so that architecture effects don't get confounded with drift.
