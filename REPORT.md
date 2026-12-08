# Synthetic data as an optimizer, not a target — report

**Status:** Stage 0 complete, Stage 1 complete, Stage 2 and Stage 3 in progress.
All numbers below are produced by the code in this directory; every table can be
regenerated with `analyze.py`.

---

## 1. Setup

### Benchmark
Unconditional 2D Gaussian mixture, exactly as specified.

* **Real**: 8 equally weighted isotropic modes, centres on a circle of radius 4,
  per-coordinate std 0.3.
* **Synthetic (default)**: the same means/variances but only modes 0–4
  (coverage 5 of 8), equal weights. Later sections displace means, rescale
  variances and skew mode frequencies.
* Sizes: real train 256 (stratified, 32 per mode), real optimization-validation
  128 (stratified), synthetic 100 000, independent test 100 000. All datasets
  are fixed for the whole of training.

### Model and loss
Conditional flow matching with `v_theta(x_t, t): R^3 -> R^2`, 3 hidden layers of
128 units, SiLU, 33 794 parameters; `x_0 ~ N(0,I)`, `t ~ U(0,1)`,
`x_t = (1-t)x_0 + t x_1`, `u = x_1 - x_0`, `L = E||v_theta(x_t,t) - u||^2`.
Adam, batch size 128 for every source, 10 000 outer steps, Heun sampling with
50 steps (NFE = 100) for every method.

### Primary metric: analytic excess risk
The flow-matching loss has a large irreducible floor (7.43 on this benchmark),
so differences between methods are a ~2 % effect on the raw loss and are swamped
by Monte-Carlo noise. We therefore derive the Bayes-optimal velocity field in
closed form for a Gaussian-mixture target with Gaussian source,

```
v*(x,t) = sum_i r_i(x,t) [ m_i + (c_i / a_i)(x - t m_i) ],
a_i = (1-t)^2 + t^2 s_i^2,  c_i = t s_i^2 - (1-t),
r_i prop. w_i N(x; t m_i, a_i I),
```

and report the **excess risk** `E||v_theta - v*||^2` on a fixed 50 000-point
battery drawn from the true flow-matching marginal. This equals the population
FM loss minus its floor but integrates out the conditional-target noise
analytically. `v*` is validated three ways in `sanity.py`:

| check | result |
|---|---|
| two independent analytic derivations agree | max abs diff 1.4e-6 |
| Monte-Carlo conditional expectation (bandwidth-extrapolated) | abs err 0.026–0.029 at t = 0.3, 0.5 |
| model trained on 100 000 real points: `test_fm - floor` vs `excess_risk` | 0.0151 vs 0.0167 |

`v*`, the true mixture parameters and the test set are used **only** for
evaluation and diagnostics — never in a training update, optimizer state,
validation decision or checkpoint selection.

### Fairness protocol
* Hyper-parameters (including the learning rate, for every method) are tuned on
  **development seeds** (`data_seed=100`, `seed in {100,101}`) with an equal
  grid budget per method, then evaluated on `data_seed=0`, `seed in {0,1,2}`.
  The test set is never used for selection.
* Every forward and backward pass is counted **by source**, so results are
  reported at matched outer steps, matched FLOPs and matched real-data
  exposure. Validation evaluations used for update selection are counted as
  real-data exposure.
* Metric thresholds were fixed before any ranking: off-manifold = more than
  `4 sigma = 1.2` from every true centre; a mode is recovered at `>= 0.5/8` of
  the mass; off-manifold samples are excluded from mode assignment and reported
  separately. Mode TV is computed over 9 bins (8 modes + off-manifold).
* Note on the missing-mode metric: the **ideal** missing-mode mass is `3/8 =
  0.375`, not 0. Values below that indicate synthetic-induced mode loss.

---

## 2. Stage 0: sanity checks

All checks in `sanity.py` pass:

| check | result |
|---|---|
| analytic `v*` (3 independent validations) | pass (above) |
| real-only training recovers all 8 modes | 8/8, mode TV 0.039, off-manifold 2.1 % |
| synthetic-only learns the synthetic distribution | missing-mode mass 0.0000, synthetic excess risk 0.139 vs real 10.67 |
| direct mixing changes mode probabilities | missing-mode mass 0.185 vs 0.357 for real-only |
| exact parameter restoration after temporary updates | bit-identical (max abs diff 0) |
| optimizer-state consistency (rejected C1 candidates) | bit-identical `m`, `v`, `t` |
| limiting cases | `B1 lam=0`, `mix lam=0`, `A2 alpha=0`, `A3 beta=0`, `C1 cands=[real]` all bit-identical to real-only Adam; `B3 K=1` matches real SGD to 4e-9 |
| finite-difference curvature vs exact HVP | cos 0.999 / 1.000 / 1.000 at displacement 1.0 / 0.1 / 0.01 units |
| evaluation determinism under equal seeds | exact |

---

## 3. The exactly-solvable sandbox (`linear_sandbox.py`)

Flow matching **is** least-squares regression of `u` on `(x_t, t)`, so the right
deterministic sandbox is linear regression with a mis-specified synthetic
distribution: real `x ~ N(0, S_r)`, `y = x'w* + eps`; synthetic `x ~ N(0, S_s)`,
`y = x'w_s`, with `S_s != S_r` (curvature mismatch, including rank-deficient
"missing directions") and `w_s != w*` (target bias). It subsumes the requested
"different optima, shared Hessian" quadratic (`S_s = S_r`).

Two exact results, verified numerically to machine precision:

1. **B3 is a damped Newton step with synthetic curvature.** The corrected
   synthetic objective has gradient `H_s (phi - theta) + g_r(theta)`, so K inner
   SGD steps are K Richardson iterations on `H_s d = -g_r`:
   `theta+ = theta - [I - (I - eta H_s)^K] H_s^{-1} g_r`. Verified: max
   difference between the inner loop and this closed form over 50 outer steps =
   **3.6e-15**. A3 is the K = 2 truncation.
2. **B3 is exactly invariant to the synthetic target bias.** That update does
   not contain `w_s`. Verified: scaling the synthetic optimum bias by
   0, 1, 10, 100 changes the risk trajectory by **0.00e+00** at every step.

This is the sharpest possible statement of the project's central hypothesis:
for the gradient-corrected family, distributional accuracy and optimization
utility are *provably* decoupled — only the synthetic **input marginal**
(curvature) can ever enter, and the synthetic **targets** cancel identically.
It also sets the ceiling: the only thing synthetic data can contribute to such
a method is curvature.

(Sandbox comparison table and the bias sweep: see section 7.)

---

## 4. Stage 1 results (development screening, 2 seeds, 10 000 steps)

(Development-seed numbers; the eval-seed table is section 6.)

Ranking by excess risk — the top of the table is dominated by **real-only
controls**:

| run | excess risk | SWD | mode TV | missing-mode mass | modes rec. | FLOPs |
|---|---|---|---|---|---|---|
| `real_only lr3e-3 bs512` | 0.1136 ± 0.014 | 0.119 | 0.050 | 0.377 | 8 | 5.2e11 |
| `real_only lr3e-4 20k steps` | 0.1237 | 0.127 | 0.037 | 0.388 | 8 | 5.2e11 |
| `t3_real lr1e-3 trial2.0` | 0.1249 ± 0.015 | 0.120 | 0.048 | 0.376 | 8 | 2.6e11 |
| `real_sgd lr1e-2 K4` | 0.1283 ± 0.026 | 0.107 | 0.039 | 0.379 | 8 | 1.0e12 |
| `B3 lr1e-3 K8 (adam)` | 0.1364 ± 0.012 | 0.120 | 0.048 | 0.372 | 8 | 2.3e12 |
| `real_only lr1e-3 (reference)` | 0.1374 ± 0.015 | 0.117 | 0.047 | 0.373 | 8 | 2.6e11 |
| `pretrain_ft lr1e-3 frac0.25` | 0.1390 ± 0.009 | 0.112 | 0.052 | 0.375 | 8 | 2.6e11 |
| `B1 lr1e-3 lam1.0` | 0.1405 ± 0.015 | 0.128 | 0.056 | 0.375 | 8 | 5.2e11 |
| `real_only lr1e-3 pooled val` | 0.1488 ± 0.012 | 0.127 | 0.055 | 0.372 | 8 | 2.6e11 |
| `mix lam0.25` | 0.1923 ± 0.026 | 0.338 | 0.100 | **0.278** | 8 | 5.2e11 |
| `A1 lr1e-3 trial0.25` | 0.2054 ± 0.009 | 0.218 | 0.055 | 0.396 | 8 | 5.2e11 |
| `mix lam0.5` | 0.4591 ± 0.041 | 0.647 | 0.189 | **0.186** | 6.5 | 5.2e11 |
| `mix lam0.75` | 1.0294 ± 0.072 | 0.956 | 0.278 | **0.097** | 5.0 | 5.2e11 |
| `synth_only` | 9.66 ± 0.84 | 1.288 | 0.375 | **0.000** | 5.0 | 2.6e11 |

Readings:

* **Direct mixing is strictly harmful and destroys modes.** Even `lam = 0.25`
  costs 40 % excess risk and pulls the missing-mode mass from the ideal 0.375
  down to 0.278; `lam = 0.75` loses 3 of 8 modes.
* **The synthetic gradient direction is not a useful trial direction.** A1
  degrades monotonically with trial-step size and diverges at large steps.
* **B1 (synthetic second moments only) is neutral**, within noise of real-only
  at 2x the compute.
* **B3 as first configured was a no-op** (inner step size `= lr`, far too small
  to build a quadratic model) — re-run with a proper inner step size in
  Stage 1d.
* **The best use of extra compute is more real noise draws**: real-only with
  batch 512 (4x compute) is the best configuration found so far.
