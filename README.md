# BBO-LP × SMAC3 — Batch Model-Based Optimisation

Integrating **Batch Bayesian Optimization via Local Penalization** (González et al., 2016)
into **SMAC3**, so each iteration proposes and evaluates a *batch* of `nb` diverse configurations
in parallel — and measuring how batch size trades off configuration quality against wall-clock time.

AAC Master Seminar SS'26 — Topic 4.

## Idea in one paragraph

Sequential BO picks one point per round: maximise an acquisition `α(x)`, evaluate, refit. To pick a
*batch* without the intractable optimise-then-marginalise loop, BBO-LP picks greedily: take
`argmax α`, then multiply `α` by an analytic **local penalizer** `φ(x; x_j)` that suppresses the
acquisition near each already-chosen point, and repeat `nb` times. `φ` is closed-form in the
surrogate's posterior mean/variance, an estimated Lipschitz constant `L̂`, and an estimated max `M̂`
— so **no surrogate refit is needed within a batch**.

## How it plugs into SMAC3 (no fork)

SMAC3 is an **installed dependency**, used unmodified. We subclass public extension points only:

| Piece | What we do |
|---|---|
| `AbstractAcquisitionMaximizer` | `LocalPenalizationMaximizer` runs the maximise–penalise loop |
| `HyperparameterOptimizationFacade` | `BatchLPFacade` wires the maximizer + `retrain_after=nb` |
| `Scenario(n_workers=nb)` | SMAC auto-wraps the Dask runner → parallel batch evaluation |
| RF surrogate, EI/UCB, Dask runner | reused unchanged |

The only GP-specific gap (GPyOpt estimates `L̂` from the GP gradient; SMAC's RF has no gradient) is
handled by estimating `L̂` directly from data.

## Two parallel execution modes

| Mode | How | Semantics |
|---|---|---|
| **Async (default)** | `facade.optimize()` — SMAC's native loop | *Pipelined*: the moment a worker frees up, the next config is dispatched; batch members are never all in flight simultaneously. Maximises throughput. |
| **Sync (`--sync`)** | `sync_driver.optimize_synchronous()` via ask/tell | *Barrier per batch*: ask `nb` configs from one surrogate fit, evaluate all `nb` in parallel, wait for **all** to finish, tell, refit. Matches LP's "all `nb` pending simultaneously" assumption exactly, at the cost of a straggler penalty per round. |

```bash
python experiments/run_experiment.py --target rf --task-id 31 --method lp --batch-size 10 --walltime 300 --sync
```

## Layout

```
bbo_lp_smac/
  penalizer.py                    # φ(x;x_j), L̂, M̂, config distance  (core math)
  local_penalization_maximizer.py # LocalPenalizationMaximizer
  baselines.py                    # TopKMaximizer, RandomBatchMaximizer (ablations)
  facade.py                       # BatchLPFacade
  sync_driver.py                  # strictly-synchronous batch driver (barrier per batch)
  targets.py                      # synthetic functions + sklearn-RF-on-OpenML
experiments/run_experiment.py     # one run (--sync switches async -> synchronous batches)
experiments/run_grid.py           # sweep methods × batch sizes × seeds (forwards --sync)
analysis/plot_results.py          # quality vs wall-clock / #batches, diversity
scripts/standalone_loop.py        # thin Algorithm-1 driver (debug the math)
tests/                            # penalizer / distance / diversity unit tests
```

## Setup

```bash
conda env create -f environment.yml   # Python 3.11 (3.14 is too new for pyrfr)
conda activate bbo_lp
pytest                                # math + integration sanity checks
```

> SMAC's facade silently reduces `n_workers` to the available core count. For honest wall-clock
> comparisons at `nb=10`, run the headline experiments on a host with ≥ 10 usable cores.

## Reference

- González, Dai, Hennig, Lawrence (2016). *Batch Bayesian Optimization via Local Penalization*, AISTATS.
- Hutter, Hoos, Leyton-Brown (2011). *Sequential Model-Based Optimization for General Algorithm Configuration* (SMAC).
- SMAC3: https://github.com/automl/SMAC3 · GPyOpt (reference impl): https://github.com/SheffieldML/GPyOpt
