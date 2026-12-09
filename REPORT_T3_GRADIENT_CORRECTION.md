# Is synthetic-first T3 a gradient correction, or does it only work behind a verifier?

2D conditional flow matching, `n_real_train = 64`, 10,000 Adam steps, `lr = 1e-3`,
3-layer MLP, 33,794 parameters. All headline numbers are **analytic population
excess risk** `E_{x,t} ||v_theta(x,t) - v*(x,t)||^2`, which subtracts the
irreducible flow-matching noise floor, so 0 is attainable.

> **Status.** Complete. 396 screen runs (`results/t3_screen`, 44 configs x 3 rho x 3
> seeds, zero missing cells), 108 gap-filling small-alpha runs
> (`results/t3_smallalpha`, Section 6, zero missing cells), 2
> checkpoint-diagnostic files
> (`results/t3diag_rho{0.25,0.5}_lam0.5_a3.0.json`), and the exact quadratic
> sandbox (`exp1_quadratic.py`).
>
> **Headline verdict: outcome D.** Synthetic-first T3 does run without
> verification and does not break, but it buys nothing: at `rho > 0` no
> configuration beats a real-only baseline at T3's own compute budget (every
> paired difference is positive, +0.038 to +0.306), and none beats direct mixing
> by more than noise. At `rho = 0` it at best ties that baseline. The measured bias is not reduced —
> it is *inflated* 2-6x at the alpha values originally used. The limiting
> mechanism is identified and is not a tuning problem: **the real-data Hessian is
> essentially isotropic between the useful and the hallucinated synthetic gradient
> directions** (`mu_bad / mu_good = 0.58-1.31`, median ~0.9), and the exact
> quadratic theory says that in exactly that regime cancelling the bias must also
> destroy or reverse the useful signal. The gain previously attributed to
> "STRV + synthetic-first T3" belongs to the verifier, which *is* selective.

**Reproduce**

```bash
python analyze_t3.py                 # all tables -> results/t3_tables/tables.txt
python exp1_quadratic.py             # exact 2D sandbox (main + noisy_study)
python t3_diag.py 0.5 0.5 3.0        # regenerate a diagnostic file
./submit_shards.sh configs/t3_smallalpha.jsonl 2    # the Section-6 gap-filling runs
```

`analyze_t3.py` asserts, on load, that (method, tag, n_real_train, data_seed,
seed) is unique across every result file and that all 3 seeds x 3 rho cells are
present for every tag, so the earlier silent output-path collision cannot recur
unnoticed. Both conditions hold: 504 runs, 56 tags, 0 missing cells.

---

## 1. What is being tested

Synthetic-first T3 takes a temporary trial step along the synthetic gradient,
reads the **real** gradient at the perturbed point, restores the parameters, and
mixes:

```
phi   = theta - alpha * unit * ghat_s ,   unit = lr * sqrt(dim) = 1e-3 * sqrt(33794) = 0.18383
g_T3  = (1 - lam) * grad L_real(phi) + lam * g_s
```

To first order `grad L_real(phi) = g_r - H_r delta + O(|delta|^2)` with
`delta = alpha * unit * ghat_s`, so

```
g_T3 ~ (1 - lam) g_r + [ lam I - alpha (1 - lam) H_r ] g_s .      (T)
```

The synthetic gradient is passed through a **real-data curvature transform**. The
hypothesis under test is that this transform removes the part of `g_s` that comes
from corruption. `alpha = 0` reduces the method *exactly* to direct mixing, which
is what makes the factorial interpretable (`methods.py:T3Mix.step`).

Two quantities are measured at frozen checkpoints by `t3_diag.py`, using a
200,000-sample batch from the true `p` as a low-variance estimate of the
population gradient `g*`:

```
b = g_s^pop - g*      the synthetic gradient bias
c = g_T3   - g_mix    the T3 correction
```

and the central test is `cos(c, -b)`: does the correction point against the bias?

### 1.1 Factors in the screen

| factor | levels |
|---|---|
| T3 | off (`mix`) / on (`T3`, `alpha` in {0.1, 0.3, 1, 3, 6}) |
| verification | off / STRV (validation-based update verification) |
| `lam` | 0.1, 0.25, 0.5 |
| corruption `rho` | 0, 0.25, 0.5 |
| real-data budget | matched-64 (train 64 / val 64) or **pooled-128** (all 128 real points in training) |
| seeds | 0, 1, 2, all at `data_seed = 0` |

---

## 2. Compute accounting

`cost = P * (6 * grads + 2 * fwds)` with `P = 33,794` (asserted against
`r["n_params"]`). Counters are per-sample gradient/forward evaluations.

| run | real_grad | synth_grad | val_fwd | GFLOPs | rel. | real-sample evals |
|---|---|---|---|---|---|---|
| `real_only` / `real_pooled` | 640,000 | 0 | 0 | 129.8 | 1.00 | 640,000 |
| `mix_lam0.5` / `mixPOOL_lam0.5` | 640,000 | 160,000 | 0 | 162.2 | 1.25 | 640,000 |
| `STRV_lam0.5` | 640,000 | 160,000 | 1,280,000 | 248.7 | 1.92 | 1,920,000 |
| **`real_compute_matched`** (pooled, `real_bs=128`) | 1,280,000 | 0 | 0 | **259.5** | **2.00** | 1,280,000 |
| **`T3_lam0.5_a3.0` / `T3POOL_...`** | 1,280,000 | 160,000 | 0 | **292.0** | **2.25** | 1,280,000 |
| `T3STRV_lam0.5_a3.0` | 1,280,000 | 160,000 | 1,280,000 | 378.5 | 2.92 | 2,560,000 |
| `oracle` (clean synthetic) | 640,000 | 160,000 | 0 | 162.2 | 1.25 | 640,000 |

T3 costs **2.25x** a real-only run because it needs a second real gradient at the
perturbed point every step. The natural control at that budget is
`real_compute_matched`: real data only, all 128 real points, `real_bs = 128`,
which is 2.00x. This control matters a great deal (Section 5).

---

## 3. The 2x2 factorial

Mean +- sd over 3 seeds; paired per-seed differences with `scipy.stats.ttest_rel`
(`n = 3`, so 2 degrees of freedom — these t-tests are weak by construction and
are reported for sign consistency, not for significance claims).

### 3.1 At the configuration the project had been using (`lam = 0.5`, `alpha = 3`)

| | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| mixing, no verification | 0.1728 +- 0.0021 | 0.2645 +- 0.0178 | 0.4764 +- 0.0184 |
| mixing + STRV | 0.1983 +- 0.0057 | 0.2329 +- 0.0102 | 0.2886 +- 0.0499 |
| **T3, no verification** | **0.1676 +- 0.0115** | **0.2572 +- 0.0087** | **0.4263 +- 0.0265** |
| T3 + STRV | 0.1781 +- 0.0123 | 0.2132 +- 0.0342 | 0.2598 +- 0.0299 |

Paired effects (negative = first term better):

| effect | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| T3 effect without verification (`T3 - mix`) | -0.0052 (t=-0.79, p=.51) | -0.0073 (t=-0.79, p=.51) | -0.0501 (t=-2.00, p=.18) |
| T3 effect with verification (`T3STRV - STRV`) | -0.0202 (t=-2.54, p=.13) | -0.0197 (t=-1.11, p=.38) | -0.0288 (t=-2.25, p=.15) |
| **verification effect without T3** (`STRV - mix`) | +0.0256 (t=+6.16, p=.025) | **-0.0315** (t=-3.22, p=.084) | **-0.1878** (t=-5.20, p=.035) |
| verification effect with T3 (`T3STRV - T3`) | +0.0105 (t=+0.82, p=.50) | -0.0440 (t=-2.40, p=.14) | **-0.1665** (t=-9.02, p=.012) |
| interaction | -0.0151 (p=.40) | -0.0124 (p=.28) | +0.0213 (p=.53) |

Reading: **the verification main effect is 4-7x larger than the T3 main effect at
`rho > 0`** (-0.188 vs -0.050 at `rho = 0.5`), and the interaction is
indistinguishable from zero. The two factors are roughly additive here, with
verification doing nearly all the work.

### 3.2 The whole T3 arm, without verification

`excess_risk`, mean +- sd, 3 seeds. `alpha = 0` rows are direct mixing. The
real-only rows use no synthetic data, so `rho` does not apply to them and the
single value holds at every `rho` (shown as `—` in the other columns).

| run | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `real_only` (train 64, val 64 unused) | 0.2703 +- 0.0356 | — | — |
| `real_pooled` (128, `real_bs=64`) | 0.2157 +- 0.0308 | — | — |
| **`real_compute_matched` (128, `real_bs=128`)** | **0.1712 +- 0.0166** | — | — |
| `mix_lam0.1` (alpha=0) | 0.2244 +- 0.0217 | 0.2353 +- 0.0336 | 0.2609 +- 0.0359 |
| `T3_lam0.1_a0.1` | 0.2254 +- 0.0197 | 0.2372 +- 0.0313 | 0.2573 +- 0.0323 |
| `T3_lam0.1_a0.3` | 0.2298 +- 0.0184 | 0.2421 +- 0.0355 | 0.2570 +- 0.0274 |
| `T3_lam0.1_a1.0` | 0.2377 +- 0.0353 | 0.2302 +- 0.0399 | 0.2551 +- 0.0330 |
| `T3_lam0.1_a3.0` | 0.3602 +- 0.0631 | 0.2954 +- 0.0405 | 0.3403 +- 0.0600 |
| `T3_lam0.1_a6.0` | 1.0383 +- 0.1762 | 0.8623 +- 0.0600 | 0.8425 +- 0.1053 |
| `mix_lam0.25` (alpha=0) | 0.1917 +- 0.0098 | 0.2253 +- 0.0255 | 0.2960 +- 0.0190 |
| `T3_lam0.25_a0.1` | 0.1899 +- 0.0098 | 0.2247 +- 0.0277 | 0.2920 +- 0.0192 |
| `T3_lam0.25_a0.3` | 0.1887 +- 0.0048 | 0.2231 +- 0.0254 | 0.2821 +- 0.0159 |
| `T3_lam0.25_a1.0` | 0.1824 +- 0.0095 | 0.2062 +- 0.0294 | 0.2760 +- 0.0239 |
| `T3_lam0.25_a3.0` | 0.2412 +- 0.0149 | 0.2304 +- 0.0318 | 0.2781 +- 0.0243 |
| `T3_lam0.25_a6.0` | 0.5562 +- 0.1145 | 0.4769 +- 0.0691 | 0.4542 +- 0.0344 |
| `mix_lam0.5` (alpha=0) | 0.1728 +- 0.0021 | 0.2645 +- 0.0178 | 0.4764 +- 0.0184 |
| `T3_lam0.5_a0.1` | 0.1738 +- 0.0025 | 0.2632 +- 0.0180 | 0.4731 +- 0.0125 |
| `T3_lam0.5_a0.3` | 0.1691 +- 0.0037 | 0.2607 +- 0.0152 | 0.4685 +- 0.0066 |
| `T3_lam0.5_a1.0` | 0.1640 +- 0.0114 | 0.2581 +- 0.0126 | 0.4511 +- 0.0147 |
| `T3_lam0.5_a3.0` | 0.1676 +- 0.0115 | 0.2572 +- 0.0087 | 0.4263 +- 0.0265 |
| `T3_lam0.5_a6.0` | 0.2533 +- 0.0116 | 0.2892 +- 0.0122 | 0.4380 +- 0.0303 |
| `oracle` (clean synthetic, cheating) | 0.1838 +- 0.0124 | 0.1877 +- 0.0140 | 0.1693 +- 0.0019 |
| `pretrain_ft` | 0.2774 +- 0.0447 | 0.2911 +- 0.0391 | 0.2899 +- 0.0420 |

Four facts are visible before any statistics:

1. **The alpha response is a cliff, not a basin.** Performance degrades
   monotonically with alpha past a `lam`-dependent threshold, and the threshold
   moves right with `lam`: `lam = 0.1` is already broken at `alpha = 3`
   (0.2244 -> 0.3602 at `rho = 0`), `lam = 0.25` at `alpha = 6`, `lam = 0.5` only
   mildly at `alpha = 6`. Equation (T) predicts exactly this ordering: the
   effective synthetic weight is `w = lam - alpha (1 - lam) mu`, so the alpha at
   which the synthetic term flips sign is `lam / ((1 - lam) mu)` — monotone
   increasing in `lam`.
2. **T3 never opens a gap at high corruption.** The best T3 cell at
   `rho = 0.5` without verification is `T3_lam0.1_a1.0` at 0.2551 +- 0.0330;
   plain `mix_lam0.1` is 0.2609 +- 0.0359 (paired -0.0058, t = -1.39, p = 0.30).
   Both are far from `real_compute_matched` (0.1712 +- 0.0166).
3. **`T3real_noverif`** (real-first T3, `lam = 0.5`, `alpha = 3`): 0.1720 /
   0.3545 / 0.6126 — dramatically worse than `mix_lam0.5` at `rho > 0`. This
   reproduces, in the real network, the quadratic sandbox's result that real-first
   T3 is worse than plain mixing in every configuration.
4. **`T3_raw_a3`** (unnormalized perturbation, `delta = alpha * g_s`):
   861.17 / 273.20 / 361.94 excess risk — total divergence. Its mean trial
   displacement is **2958 / 5697 / 4118** versus 0.5515 for the normalized
   version at the same nominal `alpha = 3`. **`alpha` is meaningless without the
   normalization**, and every alpha in this report refers to the normalized form.

---

## 4. The honest data budget: pooled-128

T3-without-verification and direct mixing need no validation split, so holding
out 64 of the 128 real points for them is an artificial handicap. The `POOL`
runs give those methods all 128 real points.

**The pooled-128 comparison is the honest one** for the no-verification cells.
STRV genuinely needs the split, so STRV cells can only be compared at matched-64;
this asymmetry is itself a real cost of verification and is noted in Section 7.

| run | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `real_pooled` | 0.2157 +- 0.0308 | — | — |
| **`real_compute_matched`** | **0.1712 +- 0.0166** | — | — |
| `mixPOOL_lam0.1` | 0.1951 +- 0.0243 | 0.2132 +- 0.0325 | **0.2289 +- 0.0231** |
| `mixPOOL_lam0.25` | 0.1790 +- 0.0175 | 0.2314 +- 0.0289 | 0.2915 +- 0.0070 |
| `mixPOOL_lam0.5` | 0.1722 +- 0.0135 | 0.2905 +- 0.0220 | 0.4883 +- 0.0333 |
| `T3POOL_lam0.1_a1.0` | 0.1979 +- 0.0180 | 0.2133 +- 0.0234 | 0.2469 +- 0.0365 |
| `T3POOL_lam0.1_a3.0` | 0.3158 +- 0.0625 | 0.3027 +- 0.0482 | 0.3421 +- 0.0311 |
| `T3POOL_lam0.1_a6.0` | 1.0650 +- 0.1792 | 0.9061 +- 0.0250 | 0.8865 +- 0.0782 |
| `T3POOL_lam0.25_a1.0` | 0.1713 +- 0.0207 | 0.2091 +- 0.0293 | 0.2871 +- 0.0371 |
| `T3POOL_lam0.25_a3.0` | 0.2045 +- 0.0384 | 0.2156 +- 0.0215 | 0.2921 +- 0.0347 |
| `T3POOL_lam0.25_a6.0` | 0.5607 +- 0.0968 | 0.5105 +- 0.0724 | 0.5199 +- 0.0551 |
| `T3POOL_lam0.5_a1.0` | 0.1657 +- 0.0263 | 0.2798 +- 0.0255 | 0.4768 +- 0.0280 |
| `T3POOL_lam0.5_a3.0` | **0.1590 +- 0.0103** | 0.2529 +- 0.0220 | 0.4480 +- 0.0553 |
| `T3POOL_lam0.5_a6.0` | 0.2392 +- 0.0379 | 0.3061 +- 0.0371 | 0.4865 +- 0.0459 |

Paired `T3POOL - mixPOOL` at matched `lam` (negative = T3 better):

| | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `lam=0.1, a=1` | +0.0028 (p=.56) | +0.0001 (p=.98) | +0.0179 (p=.15) |
| `lam=0.25, a=1` | -0.0078 (p=.37) | **-0.0222** (t=-5.62, p=.030) | -0.0044 (p=.83) |
| `lam=0.25, a=3` | +0.0254 (p=.38) | -0.0158 (p=.54) | +0.0006 (p=.97) |
| `lam=0.5, a=1` | -0.0065 (p=.68) | -0.0108 (p=.15) | -0.0115 (p=.64) |
| `lam=0.5, a=3` | **-0.0132** (t=-4.07, p=.055) | -0.0377 (p=.066) | -0.0403 (p=.29) |
| `lam=0.5, a=6` | +0.0670 (p=.055) | +0.0156 (p=.35) | -0.0018 (p=.95) |

Paired `T3POOL - real_compute_matched` (the compute-honest control):

| | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `lam=0.25, a=1` | +0.0000 (p=.995) | **+0.0379** (t=+5.11, p=.036) | **+0.1159** (t=+9.53, p=.011) |
| `lam=0.5, a=1` | -0.0055 (p=.61) | **+0.1085** (t=+16.3, p=.004) | **+0.3056** (t=+25.4, p=.002) |
| `lam=0.5, a=3` | -0.0122 (t=-3.28, p=.082) | **+0.0816** (t=+5.33, p=.033) | **+0.2768** (t=+9.77, p=.010) |
| `lam=0.1, a=1` | **+0.0267** (t=+5.11, p=.036) | **+0.0421** (t=+6.12, p=.026) | **+0.0757** (t=+5.48, p=.032) |

**Every** T3 configuration is significantly *worse* than real-only-at-matched-
compute once `rho > 0`. At `rho = 0` (uncorrupted synthetic data) the single cell
`T3POOL_lam0.5_a3.0` is 0.0122 better, at `p = 0.082` with 3 seeds and after
selecting the cell on the test metric.

### 4.1 Best-of-family (test-metric selection, so optimistic upper bounds)

| family | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| real only (128, 1x compute) | 0.2157 | 0.2157 | 0.2157 |
| **real only (128, 2x compute)** | **0.1712** | **0.1712** | **0.1712** |
| direct mixing, pooled | 0.1722 | 0.2132 | **0.2289** |
| T3, no verification, pooled | **0.1590** | 0.2091 | 0.2469 |
| STRV (matched-64) | 0.1983 | 0.2280 | 0.2540 |
| T3 + STRV (matched-64) | 0.1781 | 0.2119 | 0.2335 |
| oracle (clean synthetic, cheating) | 0.1838 | 0.1877 | 0.1693 |

The most uncomfortable row is the second: **a real-only run that spends T3's
extra compute on a bigger real batch instead, and spends the validation split on
training, beats every synthetic-data method at `rho = 0.25` and `rho = 0.5`, and
is beaten only by the oracle at `rho = 0.5`.** In this problem, at this
`n_real = 64`, the dominant lever is not how synthetic gradients are corrected but
whether the real data is being used at full batch.

---

## 5. Diagnostics: what the correction actually does

From `results/t3diag_rho{0.25,0.5}_lam0.5_a3.0.json`, at four checkpoints along
both a `real_only` and a `mix` trajectory.

### 5.1 Does the correction oppose the bias? (`cos(c, -b)`)

`rho = 0.5`, `lam = 0.5`, `alpha = 3`:

| checkpoint | `cos(c,-b)` | `cos` per-minibatch | `|c|` | `|b|` | `|c|/|b|` | bias removed | `bias_t3 / bias_mix` |
|---|---|---|---|---|---|---|---|
| step 0 | **+0.621** | +0.558 | 0.862 | 3.746 | 0.23 | +0.143 | 0.81 |
| `real_only` 500 | +0.459 | +0.217 | 8.831 | 2.923 | 3.02 | +1.385 | 4.32 |
| `real_only` 2000 | +0.505 | +0.202 | 7.596 | 4.135 | 1.84 | +0.927 | 2.96 |
| `real_only` 10000 | +0.597 | +0.306 | 8.874 | 5.970 | 1.49 | +0.888 | 2.28 |
| `mix` 500 | +0.098 | +0.041 | 9.138 | 3.228 | 2.83 | +0.277 | 4.48 |
| `mix` 2000 | +0.143 | +0.086 | 5.360 | 3.141 | 1.71 | +0.245 | 2.86 |
| `mix` 10000 | +0.354 | +0.156 | 7.739 | 3.694 | 2.09 | +0.741 | 3.32 |

`rho = 0.25`: `cos(c,-b)` = +0.411 (step 0), +0.288 / +0.312 / +0.391 along
`real_only`, +0.539 / **+0.036** / +0.294 along `mix`; `|c|/|b|` = 3.1-6.8 at
non-initial checkpoints; `bias_t3 / bias_mix` = 3.9-6.5.

**Verdict.** `cos(c, -b)` is positive at all 16 measured checkpoints (range +0.036 to
+0.621; above +0.09 at 15 of 16), so the correction direction *does* oppose the
bias — this part of the hypothesis survives. But the magnitude is wrong by a
factor of 2-7: `|c| / |b|` is 1.5-6.8, `bias_removed_frac` *exceeds 1* at six of sixteen
checkpoints (up to +2.95, meaning the correction's projection on `-b` is three
times the whole bias), and the net effect is that the T3 estimator's bias is
**2.3-6.5x larger than the mixing estimator's**, with 3-6x the variance:

| `rho=0.5`, `mix` step 2000 | real | synth | mix | **t3** |
|---|---|---|---|---|
| bias `|E[g] - g*|` | 1.494 | 3.691 | 2.061 | **5.900** |
| variance | 28.7 | 106.8 | 34.6 | **148.4** |
| `cos(E[g], g*)` | +0.880 | +0.398 | +0.753 | **+0.153** |

So at `alpha = 3` T3 is a *worse* gradient estimator than the thing it replaces
on every axis. This is precisely the quadratic sandbox's "past `2 alpha*` the bias
reverses and is worse than no correction" regime, reached in the real network.

Two scale caveats, stated so the numbers are not over-read:

- The diagnostic evaluates the correction at checkpoints on `real_only` / `mix`
  trajectories. On T3's *own* trajectory the in-training correction norm
  (`extras.corr_norm_mean`) is smaller: 1.74-1.82 for `T3_lam0.5_a3.0`, versus
  `|b| ~ 1.7-3.7`. So on its own trajectory T3 at `alpha = 3, lam = 0.5` is
  roughly scale-matched; the 2-7x overshoot in the table is partly an
  off-trajectory measurement. It is still the case that `|c|` grows ~linearly in
  alpha while `|b|` does not, and that `T3_lam0.1_a6.0` has `corr_norm = 5.2`
  against the same `|b|`.
- `bias_removed_frac = c . (-b) / (b . b)` is not bounded by 1; values above 1
  mean overshoot, not "more than all the bias removed".

### 5.2 Does the first-order (Hessian) picture hold at the alphas used?

Exact correction `(1-lam)(grad L_r(theta - delta) - g_r)` versus the exact
Hessian-vector product `-(1-lam) H_r delta`:

| alpha | displacement | cos(exact, HVP) | relative error |
|---|---|---|---|
| 0.3 | 0.055 | 0.996-1.000 | **0.02-0.10** |
| 1.0 | 0.184 | 0.954-0.999 | 0.06-0.35 |
| 3.0 | 0.551 | 0.67-0.99 | **0.41-0.82** |
| 10.0 | 1.838 | 0.41-0.81 | 0.73-0.91 |

**Equation (T) is a good description only for `alpha <~ 1`.** At the project's
default `alpha = 3` the relative error of the linear model is 41-82%: the method
being run is not the method the theory describes. The exact correction norm also
grows superlinearly — at `rho = 0.5`, `mix` step 2000: `|c|` = 1.59 / 5.25 /
16.94 / 99.63 for alpha = 0.3 / 1 / 3 / 10, against `|b| = 3.14`. Scale-matching
`|c|` to `|b|` requires **alpha ~ 0.3-0.6**, which is below everything the
original screen tested. Section 6 closes that gap.

### 5.3 Is the real Hessian responsible?

Five candidate correction directions, all renormalized to the exact T3
correction's norm; `cos(v, -b)` and the resulting `bias_removed`:

| checkpoint (`rho=0.5`) | T3 exact | explicit `-H_r delta` | **synthetic `-H_s delta`** | random | `-g_r` |
|---|---|---|---|---|---|
| step 0 | +0.713 | +0.664 | +0.539 | -0.006 | +0.122 |
| `real_only` 500 | +0.393 | +0.563 | **+0.712** | +0.002 | -0.484 |
| `real_only` 2000 | +0.581 | +0.646 | **+0.781** | +0.000 | -0.493 |
| `real_only` 10000 | +0.578 | +0.625 | **+0.795** | -0.002 | -0.193 |
| `mix` 500 | +0.278 | +0.363 | **+0.459** | +0.004 | -0.529 |
| `mix` 2000 | +0.230 | +0.363 | **+0.542** | -0.001 | -0.647 |
| `mix` 10000 | +0.459 | +0.532 | **+0.701** | +0.003 | -0.500 |

At `rho = 0.25` the two curvature sources are instead comparable: synthetic-Hessian
`cos(-b)` is +0.003 to +0.479 against real-Hessian -0.093 to +0.537, and the
synthetic Hessian wins at 3 of 7 distinct checkpoints. `real_grad_dir` stays
negative throughout (-0.20 to -0.53) and `random_dir` stays at ~0.00.

**Verdict: real curvature is NOT necessary, and is not even the best choice.**

- A **random** direction of the same norm gets `cos(c,-b) ~ 0.000` — so the
  positive cosine is a real, non-trivial geometric fact, not an artifact.
- The **synthetic** Hessian `H_s` beats the real Hessian at opposing the bias at
  6 of 7 distinct checkpoints at `rho = 0.5` (+0.70 vs +0.53 at step 10000) and at
  3 of 7 at `rho = 0.25`. `H_s` requires no real data at all. If the mechanism were
  specifically "real-data curvature corrects synthetic gradients", the real
  Hessian should dominate here; it does not.
- The reason both work is mundane and is visible in `decompose.cos_corr_neg`
  (+0.78 to +0.93 for the useful component and +0.69 to +0.81 for the
  hallucinated one, at every non-initial checkpoint): for any PSD curvature
  matrix `H`, `-H ghat_s` is strongly
  anti-aligned with `g_s` itself. Since `b = g_s^pop - g*` and `cos(g_s^pop, g*)`
  is low and falling (-0.19 to +0.61 at `rho = 0.5`, +0.38 to +0.87 at
  `rho = 0.25`), `b` is dominated by its component along `g_s`.
  **Anything that shrinks the synthetic gradient opposes the measured bias.** That
  is nearly the whole effect, and it is reproduced by simply lowering `lam`.
- `-g_r` (the real-gradient direction, i.e. what real-first T3 effectively adds)
  is *aligned with* the bias, `cos(c,-b)` = -0.19 to -0.65. This explains
  mechanistically why `T3real_noverif` is so much worse than mixing.

### 5.4 Does it selectively suppress the hallucinated component?

`t3_diag.decompose` splits `g_s` using the corruption labels (measurement only)
into `g_good` (clean synthetic points) and `g_bad` (hallucinated points), applies
the curvature transform to each, and reports
`gain = |lam g + corr| / (lam |g|)`.

The published `suppression_ratio = bad_gain / good_gain` is 0.13-0.70, i.e. < 1,
which looks like the hoped-for selectivity. **It is an artifact.** `gain` divides
by `lam |g|`, and `|g_bad| / |g_good|` is 1.4-6.2 in this problem, so an equal
correction norm produces a smaller `gain` for the larger component with no
selectivity whatsoever. Removing that normalization and reading the curvature
directly (`|corr|` is proportional to `|H_r ghat|`):

| checkpoint | `|H_r ghat_good|` | `|H_r ghat_bad|` | **`mu_bad / mu_good`** | `|g_bad|/|g_good|` | reported `suppr.ratio` |
|---|---|---|---|---|---|
| `rho=0.25` `mix` 500 | 16.83 | 9.69 | **0.576** | 1.97 | 0.261 |
| `rho=0.25` `mix` 2000 | 16.58 | 15.23 | **0.919** | 2.46 | 0.344 |
| `rho=0.25` `mix` 10000 | 14.97 | 19.55 | **1.306** | 4.80 | 0.243 |
| `rho=0.25` `real_only` 2000 | 18.86 | 16.24 | **0.861** | 4.25 | 0.178 |
| `rho=0.5` `mix` 500 | 13.41 | 8.43 | **0.628** | 1.43 | 0.397 |
| `rho=0.5` `mix` 2000 | 15.58 | 14.21 | **0.912** | 1.55 | 0.566 |
| `rho=0.5` `mix` 10000 | 18.89 | 18.02 | **0.954** | 2.51 | 0.350 |
| `rho=0.5` `real_only` 10000 | 16.31 | 16.51 | **1.012** | 6.20 | 0.127 |

**This is the central mechanistic finding.** `mu_bad / mu_good` is 0.58-1.31 with
median ~0.9: **the real-data Hessian is essentially isotropic with respect to the
useful and the hallucinated synthetic gradient directions, and if anything the
curvature along the hallucinated direction is slightly *lower*.** Also note
`gain_good` (7-20 at `alpha = 3`) and `gain_bad` (2-5) are both >> 1 and
`proj_retained` is **negative for both components** (-6 to -16 for good, -1.2 to
-3.7 for bad): at `alpha = 3` the transform does not attenuate the synthetic
signal, it reverses and amplifies it. Both components, not selectively.

### 5.5 What the exact quadratic theory says about that

`exp1_quadratic.py` establishes analytically (verified against gradient descent
to `1.4e-16`):

- effective synthetic weight per real-Hessian eigendirection
  `w_j = lam - alpha (1 - lam) mu_j`;
- exact bias cancellation at `alpha* = lam / ((1 - lam) mu_bias)`;
- at `2 alpha*` the bias **reverses** and `|bias|` exceeds the no-correction
  value (0.1111 vs 0.0909 in the `Hr = diag(1,10)` case);
- at `alpha*`, `w_useful = lam (1 - mu_useful / mu_bias)`.

The last identity is the one that bites:

| `mu_useful` | `mu_bias` | `alpha*` | `w_useful` | consequence |
|---|---|---|---|---|
| 1 | 10 | 0.100 | +0.450 | useful signal retained |
| 1 | 2 | 0.500 | +0.250 | useful signal retained |
| 1 | 1 | 1.000 | **0.000** | **useful signal destroyed too** |
| 10 | 1 | 1.000 | **-4.500** | **useful signal reversed** |

Measured here, `mu_bias / mu_useful = mu_bad / mu_good ~ 0.9`, i.e.
`mu_useful / mu_bias ~ 1.1`, which lands on the last two rows:
`w_useful ~ -0.1 lam`. **The configuration in which synthetic-first T3 is
theoretically useful — synthetic bias concentrated in high real-curvature
directions — is empirically absent from this problem.** The theory and the
diagnostics agree, and they agree that there is nothing to tune.

The one place the mechanism does help, in the sandbox, is when the real gradient
is noisy (`noisy_study()`, `noise = 2.0`, 200 seeds, `lam = 0.5`): with
`Hr = diag(1,10)` the stationary expected excess risk is 0.0215 (real only) /
0.0478 (mix) / **0.0077** at `alpha = alpha*`, and 0.0213 at `1.5 alpha*`. With
isotropic `Hr = diag(1,1)` the optimum is just as deep (0.0106 at `alpha*`) but
the cliff is adjacent: 0.518 at `1.5 alpha*`, a 25x blow-up. That knife-edge is
the sandbox's prediction of the alpha cliff seen in Section 3.2, and it is why no
fixed alpha is safe without a verifier.

---

## 6. Closing the alpha gap: `alpha` in {0.1, 0.3}

Section 5.2 showed that `|c| ~ |b|` requires `alpha ~ 0.3-0.6`, below anything in
the original screen, and Section 3.2 showed the best T3 cells were always at the
smallest alpha tested. That is a specific, falsifiable gap, so 108 extra runs
(`configs/t3_smallalpha.jsonl`, `alpha` in {0.1, 0.3} x `lam` in {0.1, 0.25, 0.5}
x {matched-64, pooled-128} x 3 rho x 3 seeds, unique output paths asserted before
submission) were run to settle it.

`excess_risk`, mean +- sd over 3 seeds; `alpha = 0` is direct mixing.

| run | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `mix_lam0.25` (alpha=0) | 0.1917 +- 0.0098 | 0.2253 +- 0.0255 | 0.2960 +- 0.0190 |
| `T3_lam0.25_a0.1` | 0.1899 +- 0.0098 | 0.2247 +- 0.0277 | 0.2920 +- 0.0192 |
| `T3_lam0.25_a0.3` | 0.1887 +- 0.0048 | 0.2231 +- 0.0254 | 0.2821 +- 0.0159 |
| `T3_lam0.25_a1.0` | **0.1824 +- 0.0095** | **0.2062 +- 0.0294** | **0.2760 +- 0.0239** |
| `T3_lam0.25_a3.0` | 0.2412 +- 0.0149 | 0.2304 +- 0.0318 | 0.2781 +- 0.0243 |
| `mixPOOL_lam0.5` (alpha=0) | 0.1722 +- 0.0135 | 0.2905 +- 0.0220 | 0.4883 +- 0.0333 |
| `T3POOL_lam0.5_a0.1` | 0.1717 +- 0.0135 | 0.2906 +- 0.0230 | 0.4873 +- 0.0299 |
| `T3POOL_lam0.5_a0.3` | 0.1699 +- 0.0129 | 0.2894 +- 0.0263 | 0.4855 +- 0.0251 |
| `T3POOL_lam0.5_a1.0` | 0.1657 +- 0.0263 | 0.2798 +- 0.0255 | 0.4768 +- 0.0280 |
| `T3POOL_lam0.5_a3.0` | **0.1590 +- 0.0103** | **0.2529 +- 0.0220** | **0.4480 +- 0.0553** |

Paired `T3(alpha) - mixing(alpha=0)` at the new small alphas (negative = T3 better):

| | rho=0 | rho=0.25 | rho=0.5 |
|---|---|---|---|
| `T3_lam0.1_a0.1` | +0.0010 (p=.68) | +0.0019 (p=.59) | -0.0036 (p=.38) |
| `T3_lam0.1_a0.3` | +0.0053 (p=.34) | +0.0068 (p=.57) | -0.0039 (p=.71) |
| `T3_lam0.25_a0.1` | -0.0018 (p=.23) | -0.0007 (p=.70) | -0.0040 (t=-4.50, p=.046) |
| `T3_lam0.25_a0.3` | -0.0031 (p=.40) | -0.0022 (p=.67) | -0.0140 (t=-4.48, p=.046) |
| `T3_lam0.5_a0.1` | +0.0010 (p=.23) | -0.0013 (p=.18) | -0.0033 (p=.46) |
| `T3_lam0.5_a0.3` | -0.0037 (p=.10) | -0.0038 (p=.23) | -0.0078 (p=.43) |
| `T3POOL_lam0.1_a0.1` | +0.0034 (p=.22) | +0.0020 (p=.25) | +0.0078 (p=.17) |
| `T3POOL_lam0.1_a0.3` | +0.0093 (p=.18) | +0.0069 (p=.077) | +0.0226 (p=.15) |
| `T3POOL_lam0.25_a0.1` | +0.0003 (p=.94) | +0.0005 (p=.83) | +0.0036 (p=.59) |
| `T3POOL_lam0.25_a0.3` | -0.0013 (p=.83) | -0.0027 (p=.094) | +0.0067 (p=.63) |
| `T3POOL_lam0.5_a0.1` | -0.0005 (p=.83) | +0.0000 (p=.999) | -0.0010 (p=.77) |
| `T3POOL_lam0.5_a0.3` | -0.0022 (p=.64) | -0.0012 (p=.86) | -0.0029 (p=.71) |

**The gap closes negatively: there is no hidden optimum at small alpha.** Every
paired effect at `alpha` in {0.1, 0.3} is within +-0.014 of zero, 18 of 18 are
smaller in magnitude than the corresponding `alpha = 1` effect at the same
`(lam, budget)`, and 8 of 18 have the wrong sign. `halluc_mass` is likewise
unmoved: at `rho = 0.5, lam = 0.25` it is 0.1189 / 0.1186 / 0.1185 / 0.1213 for
`alpha` = 0 / 0.1 / 0.3 / 1, i.e. flat to three decimal places.

The alpha response is therefore: **nothing below `alpha ~ 1`, a shallow and
mostly non-significant dip near `alpha ~ 1`, then a cliff.** Scale-matching `|c|`
to `|b|` — the regime in which the first-order theory is accurate to 2-10%
relative error — produces *no* benefit, which is the strongest single piece of
evidence against the gradient-correction mechanism: where the theory applies, the
effect is absent; where the effect is largest, the theory does not apply.

These cells also fail the compute bar. `T3POOL_lam0.5_a0.3` versus
`real_compute_matched`: -0.0013 (p=.62) / **+0.1182** (t=+17.6, p=.003) /
**+0.3142** (t=+16.2, p=.004) at `rho` = 0 / 0.25 / 0.5.
`T3POOL_lam0.25_a0.3`: +0.0066 (p=.36) / **+0.0574** (t=+7.8, p=.016) /
**+0.1269** (t=+17.5, p=.003).

---

## 7. The seven questions

### Q1. Does synthetic-first T3 work without verification?

**No — it runs, it does not help.** It is not catastrophic at small alpha
(`T3_lam0.25_a1.0` = 0.1824 / 0.2062 / 0.2760 against `mix_lam0.25` =
0.1917 / 0.2253 / 0.2960, paired -0.009 / -0.019 / -0.020, |t| = 2.9-4.5), but at
the pooled-128 budget the same comparison collapses to -0.008 / -0.022 / -0.004,
and the `alpha = 3` configuration the project had been using gives
-0.005 / -0.007 / -0.050, none significant at `n = 3`. Pushing alpha down into
the regime where the first-order theory is accurate (`alpha` = 0.1, 0.3,
Section 6) shrinks the effect further rather than improving it: all 36 paired
cells fall within +-0.023 of zero and 16 of 36 favour plain mixing. The
verification main effect at `rho = 0.5` is -0.188; the T3 main effect is -0.050
at best. **The
confound is broken in verification's favour: the gain previously credited to
"STRV + synthetic-first T3" is mostly the verifier's.**

### Q2. Does it reduce synthetic gradient bias?

**No, it increases it.** The correction direction is right — `cos(c, -b) > 0` at
16/16 checkpoints, +0.04 to +0.62 (above +0.09 at 15/16), against +0.00 for a norm-matched random
direction — but at the alphas in use the magnitude overshoots: `|c|/|b|` =
1.5-6.8, `bias_removed_frac` exceeds 1 at 6/16 checkpoints, and the T3 estimator's
measured bias is **2.3x to 6.5x** the mixing estimator's with 3-6x the variance
and `cos(E[g], g*)` falling from +0.75 to +0.15. The first-order model that
motivates the method has 41-82% relative error at `alpha = 3`.

### Q3. Is the real Hessian responsible for any improvement?

**No.** A norm-matched **random** direction removes 0.0% of the bias, so the
effect is not an artifact — but the **synthetic** Hessian `H_s`, which uses no
real data, opposes the bias at least as well as the real Hessian (better at 6 of
7 distinct checkpoints at `rho = 0.5`, +0.70 vs +0.53 at step 10000; 3 of 7 at
`rho = 0.25`). The real-gradient direction is
*anti*-helpful (`cos(-b)` = -0.19 to -0.65), which is the mechanism behind
real-first T3's failure. What is actually happening is that `-H ghat_s` is
anti-aligned with `g_s` for any PSD `H` (`cos_corr_neg` +0.69 to +0.93 at every
non-initial checkpoint), and `b`
is dominated by its `g_s` component, so **any shrinkage of the synthetic gradient
registers as bias removal**. That is reproducible by lowering `lam`, and lowering
`lam` does it better: `T3_lam0.5_a3.0` vs `mix_lam0.25` is +0.032 / +0.130 at
`rho = 0.25 / 0.5` (worse), and `T3POOL_lam0.5_a3.0` vs `mixPOOL_lam0.25` is
+0.022 / +0.157 (worse).

### Q4. Does it selectively suppress hallucinated modes?

**No.** Trading hallucination mass at `rho = 0.5` against accuracy cost at
`rho = 0` (where all synthetic signal is useful), at `lam = 0.5`:

| method | `halluc_mass` @ rho=0.5 | change | excess risk @ rho=0 | change |
|---|---|---|---|---|
| `mix_lam0.5` | 0.2448 | — | 0.1728 | — |
| **`STRV_lam0.5`** | **0.1002** | **-59.1%** | 0.1983 | **+14.8%** |
| `T3_lam0.5_a1.0` | 0.2434 | -0.6% | 0.1640 | -5.1% |
| `T3_lam0.5_a3.0` | 0.2381 | -2.7% | 0.1676 | -3.0% |
| `T3_lam0.5_a6.0` | 0.2197 | -10.2% | 0.2533 | **+46.6%** |

At `lam = 0.1` the same trade is -9.8% hallucination for **+363%** excess risk at
`rho = 0` (`alpha = 6`); at `lam = 0.25`, -13.0% for +190%. Verification buys
-41% to -59% hallucination for +7% to +15%. `off_rate` (off-manifold sample rate)
tells the same story: it *rises* with alpha, 0.0085 (real only) -> 0.0135
(`T3_lam0.1_a3`) -> 0.142 (`T3_lam0.1_a6`), i.e. large alpha damages the model
rather than cleaning it. `missing_mode_mass` is identically 0 and
`modes_recovered` is 8 for every run in the screen, so neither discriminates here.

### Q5. Does it preserve useful synthetic knowledge?

**Only while alpha is small enough to be doing nothing.** At `rho = 0` the
synthetic data is uncorrupted, so any degradation there is pure destruction of
useful signal. `lam = 0.1`: 0.2244 -> 0.2377 (`a=1`) -> 0.3602 (`a=3`) ->
**1.0383** (`a=6`). `lam = 0.25`: 0.1917 -> 0.1824 -> 0.2412 -> 0.5562.
`lam = 0.5`: 0.1728 -> 0.1640 -> 0.1676 -> 0.2533. (At `alpha` = 0.1 and 0.3 the
`rho = 0` numbers are statistically indistinguishable from mixing — nothing is
destroyed because nothing is happening.) The diagnostics say why:
`proj_retained` is negative for the *good* component at every non-initial
checkpoint (-6 to -16), i.e. the transform reverses the useful synthetic signal,
and it does so at a `mu_bad/mu_good ~ 0.9` where the exact theory guarantees
`w_useful <= 0` at any alpha that cancels the bias.

### Q6. Does it beat strong real-only and mixing baselines at matched compute?

**No.** T3 costs 2.25x a real-only run. The matched control
(`real_compute_matched`: 128 real points, `real_bs = 128`, 2.00x) scores **0.1712
+- 0.0166**. No T3 configuration beats it at `rho = 0.25` or `rho = 0.5` — every
paired comparison is positive and most are significant even at `n = 3`
(+0.038 to +0.306, `p` = 0.002-0.036). At `rho = 0` exactly one cell,
`T3POOL_lam0.5_a3.0`, is 0.0122 better (`t = -3.28`, `p = 0.082`) after selecting
the cell on the test metric. Against direct mixing at matched `lam` and matched
real budget, T3's advantage never exceeds 0.04 and is never significant at the
pooled budget except `lam=0.25, a=1` at `rho=0.25` (-0.0222, `p = 0.030`).

A second honest note on compute: STRV also fails this bar
(best 0.1983 / 0.2280 / 0.2540 at 1.92x), as does `T3 + STRV`
(0.1781 / 0.2119 / 0.2335 at 2.92x). **At `n_real = 64` in this problem, none of
the synthetic-data machinery beats spending the same FLOPs on full-batch real
gradients.** That is a statement about this benchmark, not about synthetic data in
general — `real_bs = 128` here is the entire real dataset, so
`real_compute_matched` is noiseless full-batch descent, a regime that does not
exist at realistic scale. It is nonetheless the correct control for these runs and
it was not previously reported.

### Q7. Are the findings robust?

**Partly, and cross-draw robustness is explicitly NOT established.**

Established:
- The alpha cliff and its ordering in `lam` are large, monotone, and
  reproduce at every rho and in both real-data budgets (effects of +0.08 to +0.87
  with `|t|` up to 32).
- The *absence* of any effect at `alpha <= 0.3` is consistent across 36 cells and
  two real-data budgets, so the "we were just using the wrong alpha" explanation
  is ruled out at `data_seed = 0`.
- `cos(c, -b) > 0` (16/16), `|c|/|b| > 1` and `bias_t3 > bias_mix` (at every
  non-initial checkpoint), `mu_bad/mu_good ~ 0.9`, and `random_dir ~ 0` hold of both diagnostic files and both
  trajectory types.
- The quadratic results are exact algebra verified numerically to `1.4e-16`.
- `T3_raw` divergence and `T3real_noverif` degradation are enormous and unambiguous.

Not established:
- **Everything in this screen is at `data_seed = 0`: one draw of 64 real points,
  one draw of the synthetic pool.** With 3 training seeds the paired tests have 2
  degrees of freedom, so `p ~ 0.05` here is weak evidence and the small effects in
  Q1/Q6 (|differences| ~ 0.01-0.04 against seed sds of 0.01-0.06) are not
  separable from draw-specific noise.
- Only `n_real = 64`, one architecture, one lr, one corruption geometry
  (3 plausible in-gap hallucination modes), one `synth_bs = 16`.
- `mu_bad / mu_good` was measured at `lam = 0.5, alpha = 3` only, on two rho
  values, on `real_only`/`mix` trajectories.

To establish robustness one would need: >= 5 independent `data_seed`s x >= 5
training seeds for the handful of cells that matter
(`mix`/`T3`/`STRV`/`T3STRV` at the best `lam` and `alpha <= 1`, plus
`real_compute_matched`); `n_real` in {32, 128, 256} to see whether the
`real_compute_matched` dominance is an artifact of `real_bs = n_real`; and a
`mu_bad/mu_good` measurement across rho, lam and alpha to test whether any
problem in this family has the anisotropy the theory needs. That is roughly
600-900 runs — worth spending only if the anisotropy measurement first comes back
far from 1, since that is the single quantity on which the whole mechanism
depends.

---

## 8. Which outcome holds

**Outcome D: nothing robustly beats strong baselines, and the limiting mechanism
is identified.**

Not A: T3 does run without verification, but it does **not** reduce measured
synthetic bias — it inflates it 2.3-6.5x — so the "real-data-driven gradient
correction" reframing is not supported.

Not B: the small, inconsistent wins at `alpha ~ 1` are not large enough to
motivate a variance-reduction or regularization investigation, and they vanish at
the scale-matched `alpha <= 0.3` where the mechanism is supposed to be
cleanest; T3's gradient variance is 3-6x *higher* than mixing's, not lower, so a variance-reduction story
is directly contradicted.

Not C: verification does carry nearly all of the measured benefit, but the 2x2
interaction is indistinguishable from zero at every rho and every `lam`
(`p` = 0.28-0.53 at `lam = 0.5`), so this is additivity with a dominant
verification main effect, not a *necessary interaction*. T3 contributes little
either way.

**The limiting mechanism.** Synthetic-first T3's benefit requires the synthetic
bias to live in directions of *high* real-data curvature relative to the useful
synthetic signal. Exactly:

```
w_useful(alpha*) = lam ( 1 - mu_useful / mu_bias )
```

is the effective weight retained on the useful synthetic signal at the
bias-cancelling alpha. Here `mu_bias / mu_useful ~ 0.9`, so
`w_useful ~ -0.1 lam < 0`. The real Hessian in this problem does not distinguish
hallucinated from clean synthetic gradient directions, so there is no alpha that
removes the bias and keeps the signal. The positive `cos(c, -b)` that made the
hypothesis look alive is explained without any appeal to real-data information:
`-H ghat_s` anti-aligns with `g_s` for *any* PSD `H`, so any shrinkage of the
synthetic gradient scores as bias removal — and the synthetic Hessian, which uses
no real data at all, scores at least as high.

**What to carry forward**

1. The project's claim should be restated as: **validation-based verification is
   what works** (-41% to -59% hallucination mass for +7% to +15% accuracy cost at
   `rho = 0`; the verification main effect at `rho = 0.5` is -0.188 excess risk
   against -0.050 for T3), and its previously reported pairing with synthetic-first T3 was a
   confound. T3 should be dropped from the headline method.
2. Report `real_compute_matched` as a first-class baseline in every future table.
   Its omission flattered every method in the earlier reports, and it wins here.
3. `alpha` must never be quoted without the normalization: at nominal
   `alpha = 3`, the normalized displacement is 0.5515 and the unnormalized one is
   2958-5697, which diverges by a factor of 10^4 in excess risk.
4. Before any further curvature-based correction work, measure
   `mu_bad / mu_good` first. It is cheap (one HVP per component per checkpoint)
   and it is the single quantity that decides whether the mechanism can work at
   all. On this problem it says no.
