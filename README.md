# Synthetic data as an optimizer, not a target

Does abundant but distributionally biased synthetic data help **optimization**
even when it is a bad **target**?  The framework here tests that on an
unconditional 2D Gaussian-mixture flow-matching problem where the real sample is
tiny (256 points) and the synthetic pool is large (100k) but covers only part of
the real distribution.

## Layout

| file | contents |
|---|---|
| `datasets.py` | real / synthetic Gaussian mixtures, fixed sample sets |
| `models.py` | velocity MLP with a flat-parameter *functional* interface |
| `objectives.py` | conditional flow-matching loss, **analytic Bayes-optimal velocity** `v*`, Adam with propose/commit |
| `methods.py` | all baselines and proposed methods (one class each) |
| `evaluate.py` | Heun sampler and metrics (thresholds fixed up front) |
| `diagnostics.py` | oracle gradients, variance decomposition, curvature error, shared-noise coupling |
| `train.py` | single-run driver (`Config` + `run`) |
| `runner.py` | parallel execution of a JSONL of configs across GPUs |
| `sweep.py` | experiment definitions per stage |
| `analyze.py` | aggregation, tables, dev-based hyper-parameter selection |
| `plots.py` | all required figures |
| `sanity.py` | Stage-0 checks |
| `linear_sandbox.py` | exactly solvable least-squares sandbox for the curvature methods |

## Running

```bash
PY=/work/zp70/codd_bench/env/bin/python
$PY sanity.py                              # Stage 0
$PY sweep.py stage1_dev                    # emit configs/stage1_dev.jsonl
sbatch job.sh configs/stage1_dev.jsonl 24  # 4x A100, 24 workers
$PY analyze.py results/stage1_dev --select configs/best_stage1.json
$PY sweep.py stage1_eval configs/best_stage1.json
sbatch job.sh configs/stage1_eval.jsonl 24
$PY plots.py results/stage1 figures
```

## Design decisions that matter for the science

* **Primary metric is the analytic excess risk** `E||v_theta - v*||^2`, where `v*`
  is the Bayes-optimal velocity of the true mixture in closed form.  It equals
  the population flow-matching loss minus its irreducible floor, but integrates
  out the conditional-target noise, so it is far less noisy than the raw FM
  loss.  `v*` is validated three ways in `sanity.py` (two independent analytic
  derivations, Monte-Carlo conditioning, and `test_fm - floor == excess_risk`
  for a model trained on 100k real points).
* **Functional parameters.** Methods act on a flat vector through
  `torch.func.functional_call`; nothing is mutated in place, so trial steps,
  finite differences and candidate evaluations restore parameters exactly
  (checked bit-wise) and rejected candidates cannot touch optimiser state.
* **Everything is counted.** Forward and backward passes are counted per source
  (real / synthetic / validation), so results are reported at matched outer
  steps, matched FLOPs and matched real-data exposure.
* **Hyper-parameters are tuned on development seeds** (`data_seed=100`,
  `seed in {100,101}`) with an equal grid budget per method, then evaluated on
  `data_seed=0`, `seed in {0,1,2}`.  The independent test set is never used for
  any selection.
* **Thresholds before rankings**: off-manifold = further than `4 sigma = 1.2`
  from every true mode centre; a mode counts as recovered at `>= 0.5/8` of the
  probability mass; off-manifold samples are excluded from mode assignment and
  reported separately.

See `REPORT.md` for results.
