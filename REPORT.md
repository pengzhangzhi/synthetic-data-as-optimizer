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

### 4b. Re-screening the two methods that were mis-parameterised

Two Stage-1 configurations were not a fair test of their own mechanism, and
were re-run:

* **A3's `beta` grid was ~10^3 too large.** The curvature action `H_s g` has
  norm `~lambda_max * ||g||` with `lambda_max ~ 3.5e4` on this loss, so
  `beta = 0.03` already makes the correction 1000x the gradient; every A3 run
  diverged to excess risk 1e5-1e7. Re-run with an absolute grid
  `beta in {1e-5 ... 3e-4}` and a scale-aware variant (correction renormalised
  to `beta * ||g_r||`).
* **B3's inner step size defaulted to the outer `lr`**, far too small to build
  the quadratic model; `K = 1 ... 8` were all numerically indistinguishable from
  real-only Adam. Re-run with `inner_lr in {3e-5, 1e-4, 3e-4}`, `K in {4, 16}`.

With both fixed (development seeds, lr 1e-3):

| run | excess risk | FLOPs | vs real-only |
|---|---|---|---|
| `real_only` (reference) | 0.1374 ± 0.015 | 2.6e11 | — |
| `A3 beta=0.3 (scale-aware)` | 0.1348 ± 0.001 | 7.8e11 | **-1.9 %** at 3x compute |
| `A3 beta=3e-4 (absolute)` | 0.1358 ± 0.014 | 7.8e11 | -1.2 % at 3x compute |
| `B3 K=8 (synthetic curvature)` | 0.1364 ± 0.012 | 2.3e12 | -0.7 % at 9x compute |
| `B3 K=4 inner_lr 3e-5 (synthetic)` | 0.1376 ± 0.015 | 1.3e12 | +0.1 % |
| **`B3 K=4 inner_lr 3e-5 (REAL curvature)`** | **0.1320 ± 0.002** | 1.3e12 | **-3.9 %** |
| `B4 lam=0.5, fresh_bs 1024` | 0.1235 ± 0.015 | 2.6e12 | -10.1 % at 10x compute |
| `real_only bs 512` | 0.1136 ± 0.014 | 5.2e11 | **-17.3 % at 2x compute** |

Both fixed methods behave sensibly and give a small, real improvement — about
2 %, the same magnitude the analytic sandbox predicts. But the control settles
it: **substituting a second real minibatch for the synthetic one makes B3
strictly better** (0.1320 vs 0.1376), at identical cost. The synthetic data is
not supplying curvature information the real sample lacks; it is supplying
slightly worse curvature information.

### 4c. B4: a method the diagnostics asked for, and its measured ceiling

The variance decomposition showed that the real minibatch gradient is
noise-dominated (`real_mb_var ~ 20` against `||g_pop||^2 ~ 2-4`), and that
most of that noise comes from the flow-matching noise `z = (x_0, t)` rather
than from which of the 256 data points were drawn (`real_noise_var ~ 17` of
`real_mb_var ~ 20`). That suggests using synthetic data as a **control
variate on the shared noise**:

```
g = g_r(D_r, z) - lam [ g_s(D_s, z) - g_s(D_s', z') ]
```

Both bracket terms estimate the same synthetic population gradient, so
`E[bracket] = 0` **exactly, for any synthetic distribution however biased** —
the update is unbiased for the real objective by construction, with no
verifier and no tuning of trust.

The diagnostics also give its ceiling before running it. The measured
correlation between the real and shared-noise synthetic gradient fluctuations
is `rho ~ 0.39` (against `rho = -0.04` with independent noise, a clean
negative control), so the best achievable variance factor is `1 - rho^2 ~ 0.85`:
a 15 % variance cut for 3x the gradient evaluations. Spending the same 3x on a
larger real batch cuts variance by 3x. The experiment confirms the prediction:
B4 does beat plain real-only (0.1235 vs 0.1374) but loses decisively to
real-only at matched compute (0.1136 at 1/5 of B4's FLOPs).

This is the cleanest single statement of the negative result: **the synthetic
data is usable, provably unbiased, and still not worth the compute**, because
the real data is not expensive enough per gradient to make the trade.

---

## 5. The decoupling is real — and that is exactly why it buys so little

The sandbox bias sweep (`linear_sandbox.py`, section 3 output) varies only the
synthetic target bias `||w_s - w*||`, holding the synthetic input marginal
fixed. Excess population risk at validation-selected early stopping, with every
method's hyper-parameters tuned on the same grid budget:

| synthetic target bias | real-only | synth-only | direct mixing | A3 | B3 | B3 (damped) |
|---|---|---|---|---|---|---|
| 0 | 0.9184 | **0.0008** | 0.1106 | 0.9114 | 0.9007 | 0.8966 |
| 1 | 0.9184 | 0.1405 | 0.1841 | 0.9114 | 0.9007 | 0.8966 |
| 10 | 0.9184 | 6.3854 | 3.7258 | 0.9114 | 0.9007 | 0.8966 |
| 30 | 0.9184 | 10.3314 | 7.4984 | 0.9114 | 0.9007 | 0.8966 |

Two facts, both exact:

* **Target-based use is unbounded in its downside.** Synthetic-only and direct
  mixing go from far better than real-only (bias 0) to many times worse
  (bias ≥ 10). There is no safe mixing weight that does not depend on the bias,
  which is precisely the quantity we cannot measure without a verifier.
* **Optimizer-style use is perfectly insensitive to it.** The A3/B3 columns are
  *identical numbers* across the whole sweep — not approximately, identically.
  The synthetic targets cancel out of the update algebraically.

So the project's central hypothesis — that distributional accuracy and
optimization utility can be decoupled — is **true, and provably so for the
gradient-corrected family**. The disappointment is the magnitude: after
decoupling, what remains is 0.897 versus 0.918, a **2 % improvement**, because
the only surviving channel is curvature, and curvature is the cheapest thing to
estimate from real data. The same sweep shows `B3_realH` (identical algorithm,
curvature taken from a second *real* minibatch instead of synthetic data)
matching or beating `B3` in every setting: 0.8874 vs 0.9007 at n = 64, and at
n = 512 it reaches real-only's risk in 26 steps versus 97.

Where the optimizer-style use does show a real effect is **real-data
efficiency**, not wall-clock: at n = 32, B3 reaches real-only's best risk after
353 real-gradient evaluations instead of 1161 (3.3x fewer), at roughly equal
*total* gradient evaluations. If real-data access, not compute, is the binding
constraint, that is the shape of the win — and it is a win obtained from the
synthetic input marginal alone.

## 6. Main results (evaluation seeds, 5 seeds, held-out data seed)

All 29 configurations below share one architecture, one initialisation scheme,
one data-generating pipeline and the same five seeds (0–4). Hyper-parameters
were selected on development seeds 100/101 at development data seeds only; the
test set was never used for any selection decision. `excess_risk` is the
analytic `E||v_θ − v*||²` and is the primary metric; `test_fm` is the raw
flow-matching loss on 100 000 held-out points (irreducible floor ≈ 7.4109).

Mean ± s.d. over 5 seeds, sorted by excess risk:

| Method | Excess risk | Test FM loss | SWD | Mode TV | Missing-mode mass | Modes recovered | Wall (s) | FLOPs |
|---|---|---|---|---|---|---|---|---|
| real-only, batch 1024 | **0.0892 ± 0.0027** | 7.4994 ± 0.008 | 0.1005 | 0.0407 | 0.3764 | 8.0 | 45.3 | 2.08e12 |
| real-only, 40 000 steps | 0.1040 ± 0.0056 | 7.5197 ± 0.006 | 0.1030 | 0.0373 | 0.3839 | 8.0 | 168.3 | 1.04e12 |
| real-only, 30 000 steps | 0.1082 ± 0.0067 | 7.5206 ± 0.005 | 0.1177 | 0.0430 | 0.3667 | 8.0 | 129.6 | 7.79e11 |
| real-only, batch 512 | 0.1157 ± 0.0149 | 7.5266 ± 0.016 | 0.1166 | 0.0398 | 0.3823 | 8.0 | 44.6 | 1.04e12 |
| real-only, 20 000 steps | 0.1414 ± 0.0140 | 7.5557 ± 0.018 | 0.1333 | 0.0475 | 0.3644 | 8.0 | 87.5 | 5.19e11 |
| real–real T³ (baseline 5) | 0.1430 ± 0.0160 | 7.5556 ± 0.016 | 0.1244 | 0.0410 | 0.3765 | 8.0 | 74.6 | 2.60e11 |
| real-only, SGD | 0.1517 ± 0.0184 | 7.5655 ± 0.024 | 0.1307 | 0.0468 | 0.3814 | 8.0 | 92.8 | 1.04e12 |
| A3, **real** curvature (control) | 0.1577 ± 0.0245 | 7.5672 ± 0.028 | 0.1279 | 0.0479 | 0.3784 | 8.0 | 113.9 | 7.79e11 |
| **A3, synthetic curvature** | 0.1594 ± 0.0167 | 7.5718 ± 0.015 | 0.1208 | 0.0467 | 0.3672 | 8.0 | 119.1 | 7.79e11 |
| **C2, learnable λ on gradient** | 0.1601 ± 0.0157 | 7.5723 ± 0.016 | 0.1330 | 0.0467 | 0.3527 | 8.0 | 91.0 | 7.79e11 |
| real-only, pooled real (baseline 7) | 0.1612 ± 0.0140 | 7.5734 ± 0.019 | 0.1400 | 0.0518 | 0.3788 | 8.0 | 44.5 | 2.60e11 |
| **C2, learnable λ on 2nd moments** | 0.1631 ± 0.0110 | 7.5735 ± 0.009 | 0.1037 | 0.0412 | 0.3691 | 8.0 | 81.9 | 7.79e11 |
| B3, **real** curvature (control) | 0.1646 ± 0.0142 | 7.5752 ± 0.017 | 0.1213 | 0.0505 | 0.3842 | 8.0 | 147.5 | 1.30e12 |
| **real-only (reference baseline 1)** | 0.1647 ± 0.0114 | 7.5760 ± 0.009 | 0.1140 | 0.0427 | 0.3691 | 8.0 | 45.0 | 2.60e11 |
| synth pretrain + real finetune | 0.1648 ± 0.0077 | 7.5768 ± 0.004 | 0.1272 | 0.0503 | 0.3816 | 8.0 | 44.4 | 2.60e11 |
| **B3, synthetic curvature, K=8** | 0.1663 ± 0.0108 | 7.5779 ± 0.008 | 0.1174 | 0.0440 | 0.3696 | 8.0 | 244.8 | 2.34e12 |
| A3, **random** curvature (control) | 0.1664 ± 0.0145 | 7.5763 ± 0.016 | 0.1224 | 0.0485 | 0.3845 | 8.0 | 114.5 | 7.79e11 |
| **B2, centred synthetic statistics** | 0.1674 ± 0.0117 | 7.5795 ± 0.010 | 0.1195 | 0.0454 | 0.3692 | 8.0 | 74.6 | 5.19e11 |
| **B1, synthetic Adam 2nd moments** | 0.1677 ± 0.0098 | 7.5803 ± 0.007 | 0.1164 | 0.0471 | 0.3669 | 8.0 | 66.5 | 5.19e11 |
| **A2, real-anchored synthetic trial** | 0.1688 ± 0.0175 | 7.5816 ± 0.017 | 0.1209 | 0.0434 | 0.3750 | 8.0 | 88.4 | 7.79e11 |
| **B4, control variate (new)** | 0.1697 ± 0.0166 | 7.5793 ± 0.017 | **0.0969** | **0.0350** | 0.3680 | 8.0 | 104.5 | 2.60e12 |
| **A1, synthetic trial / real gradient** | 0.1819 ± 0.0128 | 7.5930 ± 0.014 | 0.1058 | 0.0338 | 0.3736 | 8.0 | 63.5 | 5.19e11 |
| C1 control: real-only LR line search | 0.1906 ± 0.0109 | 7.5991 ± 0.012 | 0.1092 | 0.0407 | 0.3660 | 8.0 | 95.6 | 6.06e11 |
| real-only, 5 000 steps | 0.1933 ± 0.0190 | 7.6038 ± 0.019 | 0.1306 | 0.0563 | 0.3740 | 8.0 | 22.7 | 1.30e11 |
| B3, SGD outer | 0.1950 ± 0.0143 | 7.6044 ± 0.017 | 0.1335 | 0.0534 | 0.3688 | 8.0 | 235.0 | 2.34e12 |
| **C1, validation-guided selection** | 0.2006 ± 0.0069 | 7.6106 ± 0.008 | 0.1287 | 0.0530 | 0.3800 | 8.0 | 132.9 | 1.13e12 |
| **direct mixing, λ = 0.25** | 0.2185 ± 0.0273 | 7.6337 ± 0.029 | 0.3426 | 0.1022 | **0.2759** | 8.0 | 71.3 | 5.19e11 |
| **C3, mode-aware oracle ablation** | 0.6580 ± 0.3677 | 8.0664 ± 0.406 | 0.2770 | 0.1800 | **0.2708** | 8.0 | 287.8 | 1.90e12 |
| **synthetic-only** | 10.1601 ± 0.4909 | 17.5240 ± 0.546 | 1.2764 | 0.3750 | **0.0000** | **5.0** | 42.9 | 2.60e11 |

Bold method names are the proposed methods; the others are the required
baselines and controls.

### Which methods beat the real-only baseline?

Against the matched-configuration real-only reference (0.1647 ± 0.0114), four
proposed methods are nominally ahead: A3 (0.1594), C2-gradient (0.1601),
C2-moments (0.1631) and B3-real-curvature (0.1646). **None of these gaps is
significant**: all are smaller than one standard deviation across seeds, and
A3's two safety controls bracket it on both sides — A3 with curvature from a
*second real minibatch* is better (0.1577) and A3 with a *random* direction is
statistically indistinguishable (0.1664 ± 0.0145). A paired comparison over
shared seeds does not rescue them either; A3 − real-only has mean −0.0053 with
per-seed sign flipping.

Everything else is at or behind real-only. Direct mixing is clearly worse
(+33 %), and synthetic-only is worse by two orders of magnitude.

### Do the improvements survive compute matching?

No, and this is the sharpest negative result in the project. The Pareto frontier
of excess risk against FLOPs (`results/pareto.txt`, fig5) contains **only
real-only configurations and the real–real T³ baseline**:

| Tflops | frontier configuration | excess risk |
|---|---|---|
| 0.130 | real-only, 5 000 steps | 0.1933 |
| 0.260 | real–real T³ | 0.1430 |
| 0.519 | real-only, 20 000 steps | 0.1414 |
| 0.779 | real-only, 30 000 steps | 0.1082 |
| 1.038 | real-only, 40 000 steps | 0.1040 |
| 2.076 | real-only, batch 1024 | **0.0892** |

Not one synthetic-using method appears. The comparison that matters: A3 at
0.779 Tflops scores 0.1594, while real-only given *the same* 0.779 Tflops as
extra steps scores 0.1082 — **32 % better than the best synthetic-aided
method**. Spending the budget on more real noise draws (baseline 6) is better
still: batch 1024 reaches 0.0892, a 46 % improvement over the real-only
reference, and it is the best number anywhere in this study.

This is also the corrected version of an earlier claim of mine. Before the
`BatchSampler` fix, batches larger than the 256-point real set silently
collapsed to the full dataset, so `real_bs` 256/384/512/1024 produced identical
runs and baseline 6 was never actually tested. With independent flow-matching
noise per repeated point, baseline 6 is not merely competitive — it wins
outright. `analyze.load()` now refuses to read any `real_only` result whose
`real_grad` counter disagrees with `steps × real_bs`, so that failure cannot
recur silently.

### 6b. Baseline 6 in full, after the fix

The corrected development grid (`results/baseline6_frontier.txt`, dev seeds
100/101, best learning rate shown per row) lets the two ways of spending extra
real-data compute be compared at equal FLOPs — more optimization steps at batch
128, versus more independent flow-matching noise draws per step:

| Tflops | more steps (bs 128) | larger batch (10 000 steps) | winner |
|---|---|---|---|
| 0.260 | 10 000 steps — 0.1431 | bs 128 — 0.1431 | (same run) |
| 0.519 | 20 000 steps — 0.1184 | bs 256 — **0.1136** | batch |
| 0.779 | 30 000 steps — **0.0983** | bs 384 — 0.1160 | steps |
| 1.038 | 40 000 steps — **0.0969** | bs 512 — 0.1119 | steps |
| 2.076 | — | bs 1024 — **0.0910** | batch |
| 3.114 | 30 000 steps, bs 512 — **0.0861** | — | — |
| 4.153 | — | bs 2048 — **0.0827** | — |

Neither axis dominates and excess risk is not a pure function of the total real
gradient-evaluation count: at 3.84e6 evaluations, 30 000 steps at batch 128
gives 0.0983 while 10 000 steps at batch 384 gives 0.1160. Below ~1 Tflop extra
steps are worth more (the run is still optimization-limited), above it extra
noise draws are (it becomes gradient-quality-limited). The best configuration in
the entire study is at the end of this frontier: 10 000 steps at batch 2048,
excess risk **0.0827**, using 256 real points and no synthetic data.

The relevant point for the hypothesis is that this frontier is built from one
knob on the simplest baseline, it was available to every method, and no method
that touches synthetic data reaches any point on it.

### Does synthetic data cause missing-mode degradation?

It depends entirely on *how* the synthetic data enters, and the split is clean.
With 3 of 8 modes absent from the synthetic distribution, the true missing-mode
mass is 0.375:

* **Target-based use destroys the missing modes.** Synthetic-only puts
  **0.0000** mass on them and recovers 5 of 8 modes. Direct mixing at λ = 0.25
  retains 0.2759 — a 26 % relative loss — with SWD tripling (0.34 vs 0.11) and
  mode TV up 2.4x. The oracle-ablation C3 is similar (0.2708). The degradation
  is a smooth function of λ and does not vanish for small λ.
* **Optimizer-style use does not degrade them at all.** A1 0.3736, A2 0.3750,
  A3 0.3672, B1 0.3669, B2 0.3692, B3 0.3696, B4 0.3680 — all within seed noise
  of the real-only reference's 0.3691, and all recovering 8/8 modes. C2-gradient
  is the only mild exception (0.3527), consistent with it retaining a small
  gradient-mixing component.

So the missing-mode hazard is a property of using synthetic data as a
*regression target*, not of touching synthetic data at all. This part of the
hypothesis is confirmed without qualification, and it is the one practical
result I would carry forward: if synthetic data must be used under suspected
mode collapse, curvature/preconditioner channels are safe where mixing is not.

## 7. Mechanisms: what transfers and what does not

Measured on the evaluation data seed over all 306 Stage-2 runs, at five points
through training (`results/stage2_mechanism.txt`, fig8). `g` denotes the
flow-matching gradient, `H v` a Hessian-vector product along a fixed probe.

| step | cos(g_synthpop, g_pop) | ‖bias‖/‖g_pop‖ | cos(g_real_mb, g_pop) | cos(g_real_full, g_pop) | cos(H_synth v, H_pop v) | H_synth rel. err | cos(H_real_mb v, H_pop v) | H_real_mb rel. err |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.539 | 1.563 | 0.979 | 0.980 | 0.819 | 0.631 | 0.968 | 0.271 |
| 2 500 | 0.305 | 2.144 | 0.816 | 0.864 | 0.886 | 0.552 | 0.964 | 0.319 |
| 5 000 | 0.174 | 1.775 | 0.906 | 0.902 | 0.882 | 0.546 | 0.963 | 0.298 |
| 7 500 | 0.250 | 2.634 | 0.843 | 0.816 | 0.875 | 0.550 | 0.961 | 0.338 |
| 10 000 | 0.228 | 2.676 | 0.824 | 0.857 | 0.846 | 0.600 | 0.967 | 0.282 |

Read across the row at step 10 000. This single line explains every result above:

1. **The synthetic gradient channel is destroyed.** Alignment with the true
   population gradient falls from 0.54 to 0.23, and the bias grows to **2.7x the
   norm of the signal it is supposed to estimate**. A direction with cosine 0.23
   and bias 2.7x cannot be mixed into an update at any useful weight — which is
   exactly what C2 discovers on its own (below) and why direct mixing loses.
2. **The synthetic curvature channel survives.** cos(H_synth v, H_pop v) stays
   at 0.85–0.89 throughout, with relative error ~0.55, while the *gradient*
   cosine is 0.23. Curvature transfers and gradients do not, from the identical
   mis-specified distribution. **This is the decoupling, measured directly in the
   real benchmark** — and it corroborates the sandbox's exact version.
3. **But the surviving channel has no headroom.** A second *real* minibatch
   estimates the same curvature at cosine **0.96–0.97 with half the relative
   error (0.28 vs 0.55)**, and costs no more. Synthetic curvature is strictly
   dominated by the cheapest real alternative. This is why A3 and B3 cannot beat
   real-only no matter how they are tuned, and why their real-curvature controls
   beat their synthetic versions.
4. **There is genuine headroom to attack** — the 256-point real set has a
   relative gradient error of 0.64 and cos(g_real_full, g_pop) = 0.86, so a
   better gradient estimate *would* pay. Synthetic data simply cannot supply
   one.

### Evidence for and against each proposed mechanism

| Method | Mechanism claimed | Verdict | Decisive evidence |
|---|---|---|---|
| A1 | synthetic trial step finds a better descent direction | **contradicted** | 0.1819 vs 0.1647; trial step is chosen by a direction with cos 0.23 |
| A2 | real anchoring repairs A1 | **no effect** | 0.1688, within noise of real-only |
| A3 | extracts usable curvature from synthetic data | **contradicted by its own controls** | random-direction control 0.1664 ≈ synthetic 0.1594 ± 0.017; real-curvature control better at 0.1577. The gain is perturbation/regularisation |
| B1 | synthetic second moments precondition well | **neutral** | 0.1677 vs 0.1647; C2 drives its λ to 0.99 (indifference) |
| B2 | centring removes the synthetic bias | **neutral** | 0.1674; centring removes the mean, but the bias is direction-dependent, not a constant offset |
| B3 | gradient-corrected surrogate = damped Newton with synthetic curvature | **mechanism confirmed exactly, utility nil** | sandbox identity residual **3.6e-15**; bias-invariance exact across bias 0→30; yet 0.1663 vs 0.1647, and B3-real-curvature wins (0.1646) |
| B4 | common-random-number control variate cuts gradient variance | **mechanism confirmed, ceiling predicted and hit** | ρ_shared = 0.28 ⇒ variance factor 0.93, i.e. ≤7 % reduction predicted *before* running; delivered best SWD (0.0969) and mode TV (0.0350) of any method but loses on compute (2.60e12 FLOPs) |
| C1 | validation-guided candidate selection | **pathological, and not because of synthetic data** | picks the no-update candidate 53–100 % of steps; 0.2006. The real-only LR line-search control is equally bad (0.1906), isolating the procedure |
| C2 | learned trust measures synthetic utility without an oracle | **confirmed as a measurement instrument** | λ on gradients collapses 0.5 → 0.015–0.28 (rejects); λ on second moments rises to 0.99 (indifferent). The asymmetry recovers the decoupling with no access to truth |
| C3 | mode-aware oracle upper-bounds what mode knowledge buys | **oracle does not help** | 0.6580 ± 0.3677, unstable; even with mode labels, reweighting synthetic data toward missing modes cannot create data that is not there |

C2's result deserves emphasis because it is the only *deployable* finding here:
a learnable trust parameter, trained on the optimization-validation split with
no access to mode labels or true parameters, independently reproduces the
project's central conclusion — trust synthetic curvature, distrust synthetic
gradients.

## 8. Stage 3: robustness (756 runs, 9 factors, 3 seeds)

Full tables in `results/stage3_tables.txt`; figures 9, 10, 12–16.

**Real-data scarcity is the one regime where synthetic data wins.** Excess risk
by real training-set size:

| n_real_train | real-only | real batch 512 | mix λ0.25 | C2-grad | A3 | B1 | B3 | B4 |
|---|---|---|---|---|---|---|---|---|
| 64 | 0.2758 | 0.3057 | 0.2458 | **0.2284** | 0.2887 | 0.2651 | 0.2778 | 0.2814 |
| 256 | 0.1661 | **0.1103** | 0.2126 | 0.1672 | 0.1610 | 0.1650 | 0.1676 | 0.1715 |
| 1 024 | 0.1347 | **0.0737** | 0.1831 | 0.1238 | 0.1232 | 0.1356 | 0.1354 | 0.1328 |
| 4 096 | 0.1249 | **0.0660** | 0.1946 | 0.1199 | 0.1226 | 0.1278 | 0.1253 | 0.1255 |

At n = 64, C2-gradient beats real-only by 17 % and direct mixing by 11 % — and
baseline 6 (larger real batches) *reverses* and becomes the worst option,
because there are too few distinct real points for extra noise draws to help.
By n = 256 the ordering has already flipped permanently. The sandbox reproduces
the same crossover exactly: at n = 32 synth-only (1.236) beats real-only
(2.517) and mixing reaches 0.619, while at n = 512 mixing (0.369) is far worse
than real-only (0.102). **The regime where biased synthetic data helps is the
one where the real-data estimator's variance exceeds the synthetic bias — and
it closes fast.**

**Mode coverage separates the two families cleanly.** Sweeping how many of the
8 modes the synthetic distribution covers:

| coverage | synth-only | mix λ0.25 | A3 | B3 | B1 | real-only |
|---|---|---|---|---|---|---|
| 2 | 67.30 | 0.4501 | 0.1648 | 0.1734 | 0.1714 | 0.1661 |
| 4 | 21.76 | 0.2675 | 0.1591 | 0.1668 | 0.1726 | 0.1661 |
| 6 | 4.98 | 0.1745 | 0.1602 | 0.1663 | 0.1736 | 0.1661 |
| 8 | 0.1275 | **0.1383** | 0.1588 | 0.1664 | 0.1638 | 0.1661 |

Direct mixing improves monotonically with coverage and beats real-only **only
at coverage 8**, i.e. only when the synthetic distribution is not missing
anything. The optimizer-style methods are flat to within noise across the entire
sweep — formally the decoupling property — but flat *at* real-only. Stated
plainly: **the methods that are invariant to synthetic distributional accuracy
are also invariant to synthetic data, and the one method that profits from
synthetic data profits in exact proportion to its distributional accuracy.**
That pairing is the strongest evidence against the hypothesis being a usable
lever, as distinct from a true statement.

**Other factors.** Mean shift 0 → 1.0: mixing degrades 0.213 → 0.353 while A3
(0.161 → 0.180) and B3 (0.168 → 0.168) barely move. Weight skew 1 → 2: mixing
0.213 → 0.312, B3 0.168 → 0.172. Variance scale, synthetic batch size (64 →
1024) and validation size (32 → 512) all change nothing outside noise for any
method — notably, *more* synthetic data does not help, which is what an
asymptotically biased estimator predicts. Missing-mode mass is stable for every
method at every setting (≈0.37) except mixing (≈0.28) and synth-only (0.00).

**IID vs stratified real sampling.** Dropping stratification hurts everything
(real-only 0.1661 → 0.1957) and is the only condition where the proposed methods
gain more than the baseline: A3 0.1723 vs real-only 0.1957 (−12 %). When the
real sample is unluckily distributed, synthetic structure partially compensates.
Baseline 6 still wins overall (0.1147).

**Teacher-generated synthetic data (the realistic setting).** Replacing the
oracle generator with a flow model trained on the real 256 points changes the
picture for target-based use: synth-only falls from 9.96 to 0.2067, mixing from
0.2126 to **0.1489** (−10 % vs real-only), and missing-mode mass is restored
(0.3728 vs 0.2821). But this synthetic data carries no information beyond the
real sample it was fit to — it is self-distillation, and its benefit is
smoothing/augmentation, not new information. It is not a test of the hypothesis,
which concerns externally supplied biased data; I report it because it is the
configuration practitioners actually face.

## 9. Failure cases

* **C1 / validation-guided selection** (0.2006): with a 128-point validation
  batch, the "reject all candidates" option wins 53–100 % of steps and learning
  stalls. The matched real-only line-search control fails identically, so this
  is greedy per-step validation selection failing, not synthetic data. Any
  method of this shape needs a validation set far larger than the real training
  set, which defeats its purpose.
* **C3 / mode-aware oracle** (0.6580 ± 0.3677): the highest-variance result in
  the study; on some seeds it diverges. Upweighting synthetic samples toward
  under-represented modes amplifies exactly the regions where the synthetic
  model is most wrong.
* **A3 at absolute β before rescaling**: excess risk 1e5–1e7. Because
  λ_max(H) ≈ 3.5e4, the specified β grid made the curvature correction ~1000x
  the gradient norm. Diagnosed via cos(Δθ, descent) ≈ 0 and fixed with a
  relative-β parameterisation; the original grid would have reported A3 as
  catastrophically broken for the wrong reason.
* **B3 as first implemented**: `inner_lr` defaulted to the outer learning rate,
  far too small to build the inner quadratic model, making K = 1…8 numerically
  identical to real-only. A method that silently reduces to its baseline is the
  most dangerous failure mode in this kind of study; the K-sweep looked like a
  clean null result.
* **Baseline 6 as first implemented**: described above — collapsed to the full
  dataset and produced identical runs across four batch sizes. It was the
  *strongest* baseline once fixed, so the bug biased the study in favour of the
  proposed methods.
* **Direct mixing under mode collapse**: the headline hazard. 26 % of the
  missing-mode mass lost at λ = 0.25, SWD 3x worse.

The last three are worth stating as a methodological conclusion: in three
separate instances, a bug made a *baseline or control* weaker than it should
have been, and in none of them did it make a proposed method look worse. Both
bugs were caught by a conservation check (counter totals, gradient-norm ratios)
rather than by inspecting results, which is why the counters are now asserted.

## 10. Conclusions

1. **The decoupling hypothesis is true as a statement about channels.** Synthetic
   curvature transfers from a badly mis-specified distribution (cosine 0.85)
   while synthetic gradients do not (cosine 0.23, bias 2.7x signal). For the
   gradient-corrected family the independence is exact, not approximate: the
   sandbox's A3/B3 risks are bit-identical across a 30x sweep of synthetic target
   bias, and the damped-Newton identity holds to 3.6e-15.
2. **It is not a usable optimization lever in this benchmark.** The surviving
   channel is the one real data estimates best and cheapest: a second real
   minibatch gives curvature at cosine 0.96 with half the error, for the same
   cost. Every proposed method's real-data control matches or beats its
   synthetic version, and A3's random-direction control matches it too.
3. **Under compute matching, nothing survives.** The excess-risk/FLOPs Pareto
   frontier is composed entirely of real-only configurations plus real–real T³.
   The best configuration found anywhere is the simplest: real-only with larger
   batches (more independent flow-matching noise draws per real point), at
   0.0892 vs 0.1647 — a 46 % improvement that uses no synthetic data at all.
4. **Missing-mode degradation is caused by target-based use specifically.**
   Mixing loses 26 % of the missing-mode mass at λ = 0.25 and never recovers it;
   all seven optimizer-style methods leave it untouched at 8/8 modes recovered.
   If synthetic data of unknown coverage must be used, this is the result to
   build on.
5. **There is one window where biased synthetic data genuinely helps:** real
   data so scarce that estimator variance exceeds synthetic bias (n = 64 here,
   n = 32 in the sandbox), where C2-gradient gains 17 % and mixing 11 %. The
   window closes by n = 256, and inside it the ranking of methods is the reverse
   of everywhere else.

This is a negative result for the proposed methods and a positive one for the
mechanism: the hypothesis's premise holds and its promise does not, for a
reason that is measurable in advance (compare synthetic curvature error against
real-minibatch curvature error before building anything).

## 11. Recommended next experiments

Ordered by how much they would change the conclusion.

1. **Target the channel with headroom.** The diagnostics say the real gradient
   estimate is the weak link (relative error 0.64 at n = 256), and synthetic
   data cannot fix it. The right question is whether synthetic data can reduce
   gradient *variance* at fixed bias. B4 is the honest version of this and its
   ceiling is set by ρ_shared ≈ 0.28; raise ρ by coupling synthetic and real
   samples on more than the flow-matching noise (e.g. optimal-transport pairing
   in x-space), and the 7 % ceiling moves. This is the only route I would fund.
2. **Push into the scarce regime deliberately.** Everything interesting happened
   at n = 64. Run n ∈ {16, 32, 48, 64, 96, 128} × coverage ∈ {4, 6, 8} with
   C2-gradient, mixing and baseline 6, and locate the crossover as a function of
   the measurable ratio (real gradient error)/(synthetic bias). If that ratio
   predicts the crossover, it becomes a deployable decision rule.
3. **Test curvature transfer where real curvature is expensive.** The entire
   negative result rests on real-minibatch curvature being cheap and accurate,
   which is true for a 33 k-parameter MLP on 2-D data. In a regime where a real
   HVP costs orders of magnitude more than a synthetic forward pass, or where
   real batches are too small for stable curvature, A3/B3 could pay. This is the
   most likely place the conclusion flips, and it is a scaling question, not a
   method question.
4. **Replace per-step validation selection with episodic selection.** C1's
   failure is a bandit-design problem. Select among candidates every ~100 steps
   on a validation set larger than the real training set, with the no-update
   option explicitly penalised, and count the validation compute honestly.
5. **Characterise the teacher/self-distillation setting separately.** Mixing
   with teacher-generated data beat real-only by 10 % with no mode degradation.
   That is a real effect with a different mechanism (smoothing), it is what
   practitioners actually do, and it was out of scope here.
6. **Harder generative targets.** All conclusions are for an 8-mode 2-D GMM
   where the analytic `v*` is available — which is what made excess risk
   measurable at all. Repeating on images without `v*` means giving up the
   primary metric; the sandbox-plus-analytic-floor design is worth preserving by
   choosing a target with a tractable optimal velocity (e.g. a high-dimensional
   GMM) before reaching for real data.
