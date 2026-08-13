# Batch Model-Based Optimisation in SMAC3 — Implementation Report

**AAC Master Seminar SS'26 — Topic 4**
Integrating *Batch Bayesian Optimization via Local Penalization* (González et al., AISTATS 2016)
into **SMAC3**, and quantifying the effect of batch size on configuration quality and runtime.

This document has two parts:

1. **Original implementation plan** — the approved plan we set out to execute.
2. **Implementation summary** — what was actually built, how it maps to the plan,
   what we verified against the SMAC3 source, the results, and the deviations.

---

# Part 1 — Original Implementation Plan

> Goal (Topic 4 spec): extend SMAC with batch Bayesian Optimisation so each
> iteration proposes and evaluates *multiple* configurations in parallel, then
> quantify how batch size trades configuration quality against wall-clock time.

**Method.** BBO-LP picks a batch greedily: maximise the acquisition `α(x)`, then
multiply `α` by an analytic *local penalizer* `φ(x; x_j)` around each already-chosen
point, and repeat. `φ` is closed-form in the surrogate's posterior mean/variance,
an estimated Lipschitz constant `L̂`, and an estimated maximum `M̂` — so **no
surrogate refit is needed within a batch**.

**Why it fits SMAC cleanly (to be verified against source):**
- The maximise–penalise loop is *model-agnostic*: it needs only `α(x)` plus `µ, σ²`,
  which SMAC's Random Forest already exposes via `predict_marginalized`; EI/UCB exist.
- A custom acquisition *maximizer* returns the penalised batch; SMAC yields it in order.
- `ConfigSelector(retrain_after=nb)` ⇒ one model fit per batch (Algorithm 1).
- `Scenario(n_workers=nb)` ⇒ SMAC auto-wraps the Dask runner ⇒ parallel batch eval,
  with **no intensifier rewrite**.
- Only GP-specific gap: GPyOpt estimates `L̂` from the GP gradient; RF has none, so
  estimate `L̂` from data / finite differences.

**Repository & dependency strategy.** All code in `BBO-LP_SMAC/` is new; **SMAC3 is an
installed dependency, not a fork**. GPyOpt is reference-only (we port the `φ` math).

**Planned components.**
- `penalizer.py` — `φ(x;x_j)`, `L̂`, `M̂`, config distance (surrogate-agnostic core).
- `local_penalization_maximizer.py` — `LocalPenalizationMaximizer(AbstractAcquisitionMaximizer)`.
- `baselines.py` — `TopKMaximizer`, `RandomBatchMaximizer` (ablations).
- `facade.py` — `BatchLPFacade(HyperparameterOptimizationFacade)`.
- `targets.py` — synthetic functions + sklearn-RF-on-OpenML.
- `scripts/standalone_loop.py` — 1-D Fig-2 visualisation of the penalisation loop.
- `experiments/` + `analysis/` — run the matrix, plot quality vs wall-clock / #trials.
- `tests/` — penalizer math, distance, batch diversity > top-k.

**Planned experiment matrix.** `nb ∈ {1,2,5,10}` × acquisition `{EI, UCB}` × target
`{synthetic (Branin/Cosines/gSobol), sklearn-RF on ~10 OpenML tasks}` × seeds,
primary metric = incumbent quality vs wall-clock.

**Build/verification order.** env+smoke → penalizer+tests → maximizer/facade →
diversity check → baselines → experiments → analysis.

**Flagged risks.** fresh Python env needed (3.14 too new for SMAC); minimise-vs-maximise
sign in `φ` (unit-test on a 1-D toy); distance over conditional/categorical space is
heuristic; `L̂` from data is heuristic; CPU count caps real parallelism.

---

# Part 2 — Implementation Summary

## 2.1 Status

**Complete and working.** The integration runs end-to-end in SMAC3 for all four
strategies (`seq`, `lp`, `topk`, `random`), the core scientific claim (LP batches
are more diverse than top-k) is verified by a unit test, and the experiment harness
produces the headline quality-vs-wall-clock / quality-vs-#trials curves on both a
synthetic benchmark and the sklearn-RF-on-OpenML target.

`19 / 19` tests pass.

## 2.2 Environment (one notable deviation)

SMAC3 **2.4.0** uses an **sklearn-based** Random Forest (not `pyrfr`), so no
swig/pyrfr build is needed — but it imports **both** `sklearn.tree._tree.DTYPE`
(removed in newer sklearn) **and** `sklearn.utils.validation.validate_data` (added
in 1.6). The only version satisfying both is **scikit-learn == 1.6.1**, with
`numpy < 2`. This is pinned in `environment.yml`, `requirements.txt`, `pyproject.toml`.

```bash
conda env create -f environment.yml   # creates env "bbo_lp" (Python 3.11)
conda activate bbo_lp
pytest                                 # 19 passed
```

Host has 12 CPUs ⇒ `nb=10` parallelism is genuine (the facade caps `n_workers` to
available cores).

## 2.3 What each module does

| File | Role |
|---|---|
| `bbo_lp_smac/penalizer.py` | Surrogate-agnostic core: `local_penalizer` (φ = ½·erfc(−z)), `softplus`, `distances_to`, `estimate_lipschitz_data`/`_grad`, `max_in_maximization_convention`, `exclusion_radius`. Documents the SMAC minimise ↔ paper maximise mapping (`f = −cost`). |
| `bbo_lp_smac/local_penalization_maximizer.py` | `LocalPenalizationMaximizer` + `build_candidate_pool`. Builds a union pool (local-search optima + dense random sample), evaluates `α` uniformly, runs the maximise–penalise loop, returns the batch in selection order. Overrides `maximize` to drop random interleaving; propagates the acquisition function to the wrapped base maximizer. |
| `bbo_lp_smac/baselines.py` | `TopKMaximizer` (top-`nb` of unpenalised `α` over the same pool → collapses), `RandomBatchMaximizer` (argmax + random). |
| `bbo_lp_smac/facade.py` | `BatchLPFacade(HyperparameterOptimizationFacade)` — wires acquisition (EI / UCB-as-LCB), chosen maximizer, and `ConfigSelector(retrain_after=nb)`. `nb=1` ⇒ true sequential BO. |
| `bbo_lp_smac/targets.py` | Synthetic (`branin`, `cosines`, `gsobol`) and headline `rf_cv_error` (sklearn RF CV error on an OpenML task). Picklable for Dask workers; per-process dataset cache. RF space is mixed numeric/categorical with a real conditional (`max_samples` active iff `bootstrap`). |
| `bbo_lp_smac/trajectory.py` | `TrajectoryCallback` logging `(walltime, n_trials, cost, incumbent_cost)` via `on_tell_end`. |
| `bbo_lp_smac/sync_driver.py` | `optimize_synchronous(smac, nb, …)` — strictly-synchronous batch driver. Per round: `ask()` × `nb` (drains one penalised batch from a single surrogate fit, since `retrain_after=nb`), submit all `nb` to SMAC's runner, **barrier** (`wait()` until every trial returns), then `tell()` × `nb` (fires callbacks, triggers the refit). Reuses the facade's ask/tell and the stock Dask/serial runner — nothing reimplemented. |
| `experiments/run_experiment.py` | One run: build target+scenario(`n_workers=nb`)+facade, then `optimize()` (async, default) or `optimize_synchronous()` (`--sync`); save trajectory CSV + meta JSON (records `"sync"`). Output nested as `results/<tag>_<acq>/nb<nb>_seed<s>/wall<w>/trial<t>/`. Forces clean exit to skip SMAC's ~60s Dask `__del__` teardown. |
| `experiments/run_grid.py` | Sweep methods × batch sizes × seeds as subprocesses; forwards `--sync` to every run. |
| `analysis/plot_results.py` | Aggregate CSVs → incumbent vs wall-clock and vs #trials (mean ± std over seeds) + summary table. |
| `scripts/standalone_loop.py` | 1-D Fig-2-style visualisation of the penalisation loop. |
| `scripts/smoke_test.py` | SMAC sequential + parallel sanity check. |

## 2.4 Key SMAC3 integration findings (verified against installed 2.4.0 source)

These confirmed the "no fork / no intensifier rewrite" approach:

1. `AbstractAcquisitionMaximizer.maximize()` does **not** re-sort — it yields configs
   in the exact order `_maximize()` returns them. ✅ batch order preserved.
2. `ChallengerList` interleaves a random config ~8.4% of the time **unless**
   `random_design=None`. We pass `None` so the batch is exactly our selection.
3. `ConfigSelector.__iter__` calls `maximize()` once, then yields challengers until
   `counter == retrain_after`, then refits. Setting `retrain_after=nb` ⇒ one fit/batch.
4. `LocalAndSortedRandomSearch._maximize()` returns **only the local-search optima**
   (the modes), not the random pool — so we build our own richer union pool.
5. The facade sets `maximizer.acquisition_function` via the property setter and asserts
   it equals the facade's acquisition function — so we propagate it to the wrapped base.
6. `n_workers > 1` ⇒ facade wraps `DaskParallelRunner` automatically (caps to CPU count).

## 2.5 Tests (`pytest`, 19 passed)

- `test_penalizer.py` (16): φ ∈ [0,1], monotone in distance, suppress-near / free-far,
  stronger exclusion when a point is far below `M`, exclusion-radius monotonicity,
  `M̂ = −min cost`, `L̂` recovers a linear slope and is sign-invariant, softplus
  stability, and an **end-to-end 1-D sign check** (after committing to one peak, the
  penalised argmax jumps to the other mode).
- `test_maximizer_diversity.py` (3): with the **same** trained RF surrogate, LP's batch
  has larger mean pairwise distance than top-k; batch configs are distinct; diagnostics
  (`L̂`, `M̂`) recorded.

## 2.6 Results

### 2.6.1 Diversity (the mechanism)

`scripts/standalone_loop.py` → `analysis/standalone_penalization.png`: on a trained
1-D RF surrogate, each pick is followed by a local penalizer `φ` (blue) that suppresses
the acquisition (green) around it, pushing the next pick away. The diversity unit test
confirms quantitatively that, on the **same** surrogate, LP's batch is more spread out
than top-k's.

### 2.6.2 Synthetic headline — Cosines (UCB, 2 seeds, 80 trials, 12-core host)

Plots: `results/cosines/cosines_quality_vs_walltime.png` and `..._quality_vs_trials.png`.
Final incumbent cost (lower is better; min ≈ −1.6):

| method | final cost | wall-clock | speedup vs seq |
|---|---|---|---|
| seq (nb=1) | **−1.599 ± 0.001** | 125.7 s | 1.0× |
| LP nb=2  | −1.596 ± 0.004 | 75.9 s | 1.7× |
| LP nb=5  | −1.453 ± 0.147 | 32.5 s | 3.9× |
| **LP nb=10** | **−1.591 ± 0.002** | **17.3 s** | **7.3×** |
| TOPK nb=2  | −1.393 ± 0.207 | 74.3 s | — |
| TOPK nb=5  | −1.387 ± 0.205 | 31.3 s | — |
| TOPK nb=10 | −1.364 ± 0.228 | 17.2 s | — |

Takeaways, matching González et al.:
- **LP nb=10 reaches essentially the sequential-quality optimum (−1.59) at 7.3× lower
  wall-clock** (17 s vs 126 s).
- **LP beats naive top-k at every batch size**, with far smaller variance (LP ±0.00–0.15
  vs top-k ±0.20+) — direct evidence that the local-penalization *diversity* is what
  matters, not just parallelism.
- At equal *number of evaluations* sequential is best (it uses the most up-to-date model
  per decision); the batch win is in *wall-clock*, exactly the regime the paper targets.

### 2.6.3 Headline — sklearn RandomForest on OpenML (task 31, credit-g)

The real algorithm-configuration task: tune sklearn `RandomForestClassifier` to
minimise 3-fold CV error on OpenML task 31 (credit-g, 1000×76). **Fixed wall-clock
budget = 120 s**, UCB, 2 seeds. Plots: `results/rft31/rft31_quality_vs_walltime.png`,
`..._quality_vs_trials.png`.

| method | final CV error | wall-clock | evals in budget |
|---|---|---|---|
| seq (nb=1) | 0.2310 ± 0.0020 | 123 s | ~105 |
| LP nb=5  | 0.2290 ± 0.0010 | 121 s | ~206 |
| **LP nb=10** | **0.2285 ± 0.0045** | 125 s | **~271** |

Within the **same wall-clock budget**, parallel batching completes ~2–2.6× more
evaluations and reaches a **lower mean CV error than sequential** — i.e. better
configurations in the same wall-clock. This is exactly the regime the seminar targets:
expensive evaluations + parallel resources ⇒ batch BO via local penalization wins on
wall-clock-to-quality. (The walltime curve shows LP nb=10 descending fastest and
plateauing lowest.)

## 2.7 How to reproduce

```bash
conda activate bbo_lp

# unit + integration tests
pytest

# 1-D penalisation visualisation -> analysis/standalone_penalization.png
python scripts/standalone_loop.py

# synthetic sweep + plots
python experiments/run_grid.py --target cosines --acq UCB \
    --methods seq lp topk --batch-sizes 2 5 10 --seeds 0 1 --n-trials 80
python analysis/plot_results.py --tag cosines

# headline: sklearn RandomForest on OpenML (needs network for the dataset)
python experiments/run_grid.py --target rf --task-id 31 --acq UCB \
    --methods seq lp --batch-sizes 5 10 --seeds 0 1 --walltime 600
python analysis/plot_results.py --tag rft31

# same sweep with strictly synchronous batches (barrier per round); seq is skipped
# because nb=1 makes sync == async by definition
python experiments/run_grid.py --target rf --task-id 31 --acq UCB \
    --methods lp topk random --batch-sizes 2 5 10 --seeds 0 1 --walltime 300 \
    --sync --out results_sync
```

## 2.8 Deviations from the plan & rationale

- **scikit-learn pinned to exactly 1.6.1** (not "latest") — see §2.2.
- **`L̂` default is `"grad"`** (finite differences of the surrogate mean over a pool
  subsample), not the data-slope estimator. On noisy CV errors the raw max data slope
  is huge ⇒ tiny exclusion ⇒ batches collapse toward top-k; the smoothed surrogate-mean
  estimate gives larger, more useful exclusion. `"data"` remains available via a flag.
- **Richer candidate pool.** `LocalAndSortedRandomSearch` returns only local optima, so
  we union them with a dense random sample and evaluate `α` uniformly — this also makes
  the top-k ablation genuinely collapse (otherwise top-k of distinct local optima is
  already somewhat diverse).
- **Primary engine is `facade.optimize()` with `n_workers=nb`** (SMAC's native parallel
  loop), not a hand-rolled synchronous batch loop. This is the faithful "integrated into
  SMAC" path; it is *pipelined-asynchronous* (refit every `nb`, configs drip to workers —
  the moment one worker finishes, a fresh trial is asked and submitted). Note this bends
  LP's assumption that all `nb` batch points are pending simultaneously.
- **A strictly synchronous driver was additionally implemented** (`bbo_lp_smac/sync_driver.py`,
  enabled per run with `--sync`): ask `nb` → submit all → barrier until *all* return →
  tell all → refit. This restores LP's batch semantics exactly (Algorithm 1's
  "fit once, penalise `nb` times, evaluate the batch in parallel"). Verified on the
  cosines target: the trajectory CSV shows results landing in tight clusters of exactly
  `nb` per round (barrier working), vs. per-trial staggered timestamps in async mode.
  Trade-off: each sync round is as slow as its slowest evaluation (straggler penalty),
  so async completes more trials per wall-clock second — async favours throughput
  (helps top-k), sync favours clean batch diversity (helps LP).
- **GP / BlackBoxFacade cross-check deferred** — RF (the SMAC default and the seminar's
  framing) is the implemented surrogate.

## 2.9 Limitations & future work

- `L̂` on an RF is heuristic; sweeping it (or the `0.9`-quantile data estimator) would
  quantify sensitivity. Too-large `L̂` → collapse, too-small → over-exploration.
- Distance over conditional/categorical space uses the encoded-array Euclidean distance
  with default-imputed inactives — a pragmatic heuristic, not a learned metric.
- The selection is greedy (no batch-level optimality guarantee) — by design (this is the
  cheap heuristic BBO-LP trades against the intractable joint objective).
- The strict synchronous ask/tell driver (`--sync`) is implemented and verified, but the
  full sync-vs-async sweep on the RF target (to quantify the straggler penalty vs. the
  batch-diversity gain per method) is still to be run and plotted.
- Multi-instance algorithm configuration (vs. single-instance HPO) would re-introduce the
  intensifier's incumbent-racing; the `ask`/`tell` driver is the fallback there.
- Stretch goal (evolutionary population baseline) not implemented.

---

*References.* González, Dai, Hennig, Lawrence (2016), *Batch Bayesian Optimization via
Local Penalization*, AISTATS. Hutter, Hoos, Leyton-Brown (2011), *Sequential Model-Based
Optimization for General Algorithm Configuration* (SMAC). SMAC3: github.com/automl/SMAC3.
