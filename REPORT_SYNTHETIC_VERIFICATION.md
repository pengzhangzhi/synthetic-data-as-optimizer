# Learning from Biased Synthetic Data: Theory-Guided Algorithm Development

2D conditional flow matching. All numbers are **analytic population excess risk**
`E_{x,t} ||v_theta(x,t) - v*(x,t)||^2`, which removes the irreducible flow-matching
noise floor, so 0 is attainable and differences are directly comparable.

> **Status.** Phase I (problem establishment) and the Section-8 mechanistic
> experiments are complete. The Section-9 end-to-end table is running; dev-seed
> selection of the new hyperparameters is in flight. Sections marked *(pending)*
> will be filled from those runs.

---

## 1. Setup

| | |
|---|---|
| Real `p` | 8 equal Gaussians, radius 4, std 0.3 |
| Hallucinations `p_bad` | 3 Gaussians at inter-mode gaps, radius 4, std 0.3 |
| Separation | 1.561 from the nearest true centre = **5.2 sigma**; 3.061 apart |
| Synthetic `q` | `(1-rho) p_good + rho p_bad`, `rho` in {0, .1, .25, .5, .75, 1} |
| Sizes | real train 32/64/128, real val = train, synth 1e5, test 1e5 |
| Model | 3-layer MLP, width 128, 33,794 params |
| Optimizer | Adam, lr tuned per method on dev seeds |

The hallucinations are *plausible*, not outliers: they sit on the same radius as
the true modes, with the same width, in the gaps between them.

**Reproduce:**
```bash
python sanity_strv.py                     # 8 exactness checks (all pass)
python sweep.py phase1    | ./submit_shards.sh configs/p1.jsonl 4
python gradient_diag.py 0.5               # Section-8 diagnostics
python plots_verif.py                     # Figures A, B, D, E
```

### 1.1 Exactness guarantees (verified, not assumed)

`sanity_strv.py` checks all of these to machine precision:

- Both STRV candidates start from **bit-identical** parameters *and* Adam state
  (`propose()` returns a new state without mutating; only the winner is committed).
- The two candidates are scored on **one** verification batch — identical samples,
  identical Gaussian noise, identical timesteps.
- `STRV(lambda=0)` reproduces `real_only` bit-exactly.
- **`T3-STRV(alpha=0)` reproduces plain STRV bit-exactly** for both variants
  (`max|dtheta| = 0.000e+00`), as the spec requires.
- Permuting corruption labels leaves STRV's trajectory unchanged -> labels never
  leak into the algorithm.
- `real_train`, `real_val` and `test` are bit-identical across `rho`, so changing
  corruption changes only the synthetic stream.

---

## 2. Phase I: the problem, and how much headroom there actually is

The theory in Section 2 of the spec is exact and we did not spend compute
reconfirming it. We measured its *magnitude* instead.

### 2.1 The error-inheritance law holds exactly

Generated hallucination mass tracks **`lambda * rho`** across the whole grid
(fig6). This is a statistical fact, not an optimization artifact: it does not
decrease with longer training.

### 2.2 The desired inequality holds, but the headroom is smaller than it looks

At `n_real = 64`, 10k steps, 5 seeds:

| | excess risk |
|---|---|
| scarce real-only | 0.2735 |
| real pooled (train+val, 128 pts) | 0.2241 |
| clean mixing (`rho`=0, `lambda`=0.5) | 0.1760 |
| corrupted mixing (`rho`=0.5, `lambda`=0.5) | 0.4786 |
| oracle-filtered mixing | 0.1778-0.1908 |
| abundant real (1e5 pts, converged) | **0.0153** |

`R_clean_mix < R_real < R_corrupted_mix` holds. **But two corrections matter:**

1. **The honest real-only baseline is `real_pooled` (0.2241), not `real_only`
   (0.2735).** Any method that spends real data on verification must beat the
   model that simply trains on all of it. This single control removes roughly
   40% of the apparent headroom.
2. **The `q_good = p` assumption inflates everything.** When the teacher has
   realistic defects (missing modes, wrong mode frequencies) rather than being a
   perfect copy of `p` plus hallucinations, the oracle advantage collapses and
   goes **negative in 4 of 9 conditions** we tested. With an incomplete teacher
   (coverage 4), corruption actively *helps*: mixing at `rho`=0.5 scores 0.347
   against 0.707 at `rho`=0 — the hallucinated modes fill in mass the teacher is
   missing.

### 2.3 Scarce real data cannot be fixed with compute

| n_real | bs 64, 10k steps | bs 1024, 60k steps |
|---|---|---|
| 16 | 0.914 | **5.63** |
| 64 | 0.270 | 1.10 |

More optimization on a small real set makes generalization strictly *worse*.
The real-data limit is statistical. Conversely clean synthetic data keeps
improving with compute (0.0458 -> 0.0244 at 10k -> 30k steps, batch 1024),
approaching the 0.0153 data ceiling.

### 2.4 Oracle filtering is far stronger than Phase II suggested

Our first headroom estimate used the same small synthetic batch as STRV. With an
adequate batch the oracle is dramatically better:

| `rho`=0.5, 30k steps | synth batch 128 | synth batch 1024 |
|---|---|---|
| oracle clean mixing | 0.0634 | **0.0328** |
| STRV (batch 16) | 0.2593 | - |
| real-only | 0.3314 | - |

So at `rho`=0.5 the true headroom over real-only is **88%**, not the 62% we
measured at matched small batches — and STRV captures about 4% of it. *The
binding constraint on STRV is how much synthetic information one accepted update
carries, not only whether the accept/reject decision is correct.* A sweep over
STRV's trial-batch size (16/64/256/1024) is running to test this directly.

---

## 3. Section 8: does the verification mechanism exist at all?

This is the decisive part of the study. Before training anything end-to-end we
asked whether a real verification gradient can see corruption.

**Method.** The per-sample utility `u_i = g_v^T grad L_i(theta)` is a directional
derivative, so **all `u_i` come from a single JVP** — exact, not
finite-differenced, and no per-sample backward pass. Verified against explicit
per-sample gradients: max abs error 1.9e-6 (float32).

### 3.1 Experiment A: plain gradient alignment does **not** detect corruption

AUROC for separating hallucinated from correct synthetic samples at `theta`
(figure A):

| checkpoint | 0 | 500 | 2000 | 10000 |
|---|---|---|---|---|
| real-only trajectory, `rho`=0.25 | 0.523 | 0.480 | 0.458 | 0.472 |
| real-only trajectory, `rho`=0.5 | 0.523 | 0.497 | 0.463 | 0.475 |
| mixed trajectory, `rho`=0.5 | 0.523 | 0.498 | 0.535 | 0.576 |

**AUROC is at chance, and often below it.** For most of training the mean utility
of *hallucinated* samples is **higher** than that of correct ones
(e.g. real-only, step 2000, `rho`=0.5: `u_bad` = 1.13e+01 vs `u_good` = 6.51e+00).

This is the single most important negative result in the project. The premise
behind per-sample gradient filtering — that `g_v^T g_i` ranks synthetic samples
by correctness — **is false here**, at every checkpoint we examined.

### 3.2 Experiment B: temporary adaptation helps only at initialization, then inverts

| adaptation | step 0 | step 500 | step 2000 | step 10000 |
|---|---|---|---|---|
| none (`alpha`=0) | 0.523 | 0.497 | 0.463 | 0.475 |
| real-first, `alpha`=3 | 0.580 | 0.394 | 0.541 | 0.451 |
| synth-first, `alpha`=3 | **0.743** | 0.358 | 0.274 | 0.511 |

(`rho`=0.5, real-only trajectory.)

Synthetic-first adaptation is genuinely informative **at initialization**
(AUROC 0.743 at `rho`=0.5, 0.720 at `rho`=0.25) — the spec's hypothesis that real
gradients respond more strongly after a synthetic trial is *correct there*. But
once training starts the signal **inverts**: AUROC 0.274 at step 2000 means the
adapted utility ranks hallucinated samples as *better* than correct ones, far
more reliably than chance.

A fixed decision rule cannot exploit a signal whose sign flips during training.
This also explains Experiment C's weak correlations directly.

**The spec's own caution was warranted and we confirm it empirically:** real-first
adaptation does not help, and on the mixed trajectory at step 10000 it is actively
harmful (AUROC 0.271-0.297), consistent with it strengthening the synthetic
gradient's pull toward hallucinated modes.

### 3.3 Experiment C: update-level verification is weakly but genuinely informative

`U_val = L_C(theta_r') - L_C(theta_s')` against the analytic `U_pop`:

| `rho` | Pearson | Spearman | sign agreement | false accept | false reject |
|---|---|---|---|---|---|
| 0.00 | 0.409 | 0.366 | 0.645 | 0.276 | 0.454 |
| 0.10 | 0.181 | 0.175 | 0.580 | 0.423 | 0.417 |
| 0.25 | 0.143 | 0.037 | 0.530 | 0.408 | 0.529 |
| 0.50 | 0.425 | 0.438 | 0.691 | 0.321 | 0.297 |
| 0.75 | 0.385 | 0.229 | 0.610 | 0.571 | 0.259 |
| 1.00 | 0.278 | 0.232 | 0.660 | 0.719 | 0.162 |

Sign agreement 53-69%: better than chance, far from reliable. Note the contrast
with Experiment A — **verifying the update is measurably more informative than
verifying the data**, which is the one place the project's guiding principle is
empirically vindicated.

### 3.4 Experiment D: the bias concentrates at small `t`, and so does detectability

We computed `v_q - v_p = omega_t(x)[v_bad(x,t) - v_p(x,t)]` analytically and
verified the identity to **2.7e-7 relative error** against an independently
constructed `v_bad`.

| `t` bin | `\|v_q-v_p\|` | `omega_t` | AUROC (step 10000) |
|---|---|---|---|
| 0.0-0.1 | 1.654 | 0.495 | **0.657** |
| 0.1-0.2 | 1.534 | 0.460 | 0.621 |
| 0.2-0.3 | 1.128 | 0.404 | 0.561 |
| 0.4-0.5 | 0.474 | 0.304 | 0.467 |
| 0.6-0.7 | 0.505 | 0.171 | 0.447 |
| 0.8-0.9 | 0.063 | 0.022 | 0.465 |
| 0.9-1.0 | 0.010 | 0.009 | 0.468 |

(`rho`=0.5, averaged over `x_t` drawn from the real marginal.)

**The spec's hypothesis is confirmed, with the opposite sign to the usual
intuition: the *early* timesteps carry the signal, not intermediate ones.**
Detectability tracks `omega_t` almost monotonically.

Figure E explains the mechanism. At `t`=0.15 the bias is a broad, smooth region
covering most of the plane. At `t`=0.5 it collapses into narrow rays pointing at
the hallucinated centres. At `t`=0.9 it is a set of razor-thin filaments: the
*magnitude* is still large (>1.8) but the support has nearly zero measure under
`p`, so a finite verification batch essentially never samples it. Large-`t`
corruption is enormous and invisible; small-`t` corruption is modest and
everywhere.

This is the only mechanism the diagnostics justify acting on, so it is the only
algorithmic change we made: **restrict the verification batch to `t ~ U(0, t_hi)`**.
It adds no network, no Hessian, and no extra gradient; `t_hi`=1 recovers plain STRV.

---

## 4. Section 9: end-to-end comparison *(pending)*

Running: dev-seed selection of `alpha`, `t_hi` and the filtering `lambda`
(seeds 100-102, never reused for confirmation), then the confirmation grid over
5 seeds x independent real draws, with the full control set (compute-matched
real-only, pooled real-only, real-real STRV, real-real T3, well-tuned mixing,
norm-matched candidates).

### Phase II result carried forward (STRV, `n`=64, 5 seeds)

| `rho` | real-only | real pooled | mix (`lambda`=.1) | STRV | retention |
|---|---|---|---|---|---|
| 0 | 0.2735 | 0.2241 | 0.2214 | **0.1902** | 0.994 |
| 0.1 | " | " | 0.2216 | 0.2041 | 0.803 |
| 0.25 | " | " | 0.2274 | 0.2357 | 0.427 |
| 0.5 | " | " | **0.2436** | 0.2854 | -0.125 |
| 0.75 | " | " | **0.2685** | 0.3434 | -0.846 |
| 1.0 | " | " | **0.2950** | 0.3734 | - |

Paired per-seed tests vs real-only: STRV wins at `rho`=0 (-0.0833, t=-6.66, 5/5),
0.1 (-0.0694, t=-6.90, 5/5), 0.25 (-0.0378, t=-3.20, 5/5); **loses** at 0.75
(+0.0699, t=4.71, 0/5) and 1.0 (+0.0999, t=6.86, 0/5). Against `real_pooled` STRV
wins only at `rho`=0 (-0.0339, t=-2.42, 4/5).

Acceptance falls monotonically 0.503 -> 0.301 as `rho` goes 0 -> 1, and *within*
a fixed `rho` it tracks the individual batch's corruption (at `rho`=0.75: 0.440 at
40% corrupt vs 0.304 at 100%). Adaptivity is real.

---

## 5. Conclusions, separated by epistemic status

### 5.1 Mathematical (exact)

- `p_mix = (1-lambda*rho) p + lambda*rho p_bad`; generated hallucination mass is
  `lambda*rho`. Confirmed numerically across the grid.
- `v_q - v_p = omega_t(x)[v_bad - v_p]`, verified to 2.7e-7 relative error.
- `omega_t` decays sharply with `t`; the bias support contracts to measure zero
  as `t -> 1`.

### 5.2 Established empirical observations

1. **Per-sample gradient alignment does not detect corruption** (AUROC 0.46-0.58,
   often below chance). This invalidates the premise of Section-7 filtering in
   this setting.
2. **Update-level verification is weakly informative** (sign agreement 53-69%) —
   better than data-level verification, consistent with the project's guiding
   principle.
3. **The verification signal's sign inverts during training**, which bounds what
   any fixed-rule verifier can achieve.
4. **Corruption is most detectable at small `t`** (AUROC 0.657 vs 0.465), tracking
   `omega_t`; the mechanism is support measure, not bias magnitude.
5. **Temporary adaptation helps only at initialization** (synth-first `alpha`=3:
   AUROC 0.743) and inverts thereafter. Real-first adaptation does not help and
   is harmful on mixed trajectories.
6. **STRV beats real-only at `rho` <= 0.25 and the strongest real baseline only at
   `rho` <= 0.1**; conservative mixing is more robust above that.
7. **Scarce real data cannot be rescued with compute**; clean synthetic data can.
8. **Oracle headroom at `rho`=0.5 is 88%** with adequate synthetic batch size, and
   STRV captures ~4% of it.

### 5.3 Hypotheses NOT supported

- *That `g_v^T g_i` ranks synthetic samples by correctness.* Refuted (3.1).
- *That real-first adaptation sharpens verification.* Refuted; the spec's own
  concern that it strengthens the hallucination pull is the better description.
- *That intermediate timesteps verify best.* Refuted — early timesteps do.
- *That STRV's main limitation is decision accuracy.* Only partly: trial-batch
  information content appears at least as binding (2.4).

### 5.4 Failure cases

- `rho >= 0.5`: STRV is significantly worse than both real-only and well-tuned
  mixing. The verification split costs more real data than the accepted synthetic
  updates are worth.
- Realistic teacher defects (missing modes / wrong frequencies) can make
  corruption *beneficial*, inverting the premise of the whole problem.
- `STRV_realreal` has negative retention at every `rho`, confirming that candidate
  testing per se buys nothing — but also that the verification split is a real cost.

### 5.5 Recommended next experiments

1. Trial-batch scaling (running) — likely the largest single lever.
2. Time-restricted verification `t_hi` in {0.1, 0.2, 0.5} (running).
3. Soft/accumulated verification to use the weak signal without a hard threshold.
4. A verifier that estimates and tracks the *sign flip*, rather than assuming it.
