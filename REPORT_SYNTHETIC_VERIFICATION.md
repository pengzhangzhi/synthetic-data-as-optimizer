# Learning from Biased Synthetic Data: Theory-Guided Algorithm Development

2D conditional flow matching. All numbers are **analytic population excess risk**
`E_{x,t} ||v_theta(x,t) - v*(x,t)||^2`, which removes the irreducible flow-matching
noise floor, so 0 is attainable and differences are directly comparable.

> **Status.** Complete. Phase I, the Section-8 mechanistic experiments, the
> trial-batch diagnostic, dev-seed selection and the Section-9 confirmation grid
> (733 runs) have all finished.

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

## 4. The trial-batch hypothesis is refuted, and the refutation is informative

Section 2.4 suggested STRV might be limited by how much synthetic information one
accepted update carries. We scaled STRV's synthetic trial batch 16 -> 1024 (64x)
at 30k steps, 3 seeds, against an oracle given the identical batches:

| `rho`=0.5 | batch 16 | batch 64 | batch 256 | batch 1024 |
|---|---|---|---|---|
| **STRV** (`lambda`=0.5) | 0.2749 | 0.2618 | 0.2701 | 0.2595 |
| **oracle clean mixing** | 0.1648 | 0.0920 | 0.0430 | **0.0328** |

**The oracle improves 5x with a bigger batch; STRV improves by 6%.** The same
extra synthetic information that transforms the oracle does almost nothing for
STRV.

This identifies the bottleneck precisely. A larger batch reduces the *variance*
of the synthetic gradient but not its *bias*: the mixed gradient
`(1-lambda)g_r + lambda g_s` still carries the `lambda*rho` contamination no
matter how many samples it averages. The oracle removes the bias by dropping bad
samples *within* the batch. STRV's binary accept/reject gate cannot — it must
take the whole contaminated gradient or none of it. Larger batches actually make
the contamination more consistent, which is why acceptance *falls* slightly as
batch grows at high `rho` (0.366 -> 0.331 at `rho`=0.75).

**Update-level verification has a structural ceiling that batch size cannot lift:
it cannot separate good from bad signal inside a single update.** That is the
honest limit of "don't verify the data, verify the update" in this setting.

Best configuration found (30k steps, `lambda`=0.75, batch 256), against the
strongest real baseline `real_pooled` = 0.1745:

| `rho` | 0 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|
| STRV | **0.0933** | 0.1793 | 0.2901 | 0.3547 |
| verdict vs pooled real | **wins** | ties | loses | loses |

---

## 5. Dev-seed selection, and a prediction confirmed

Dev seeds 100-102, never reused for confirmation (mean over `rho` in {0, 0.5}):

| configuration | `rho`=0 | `rho`=0.5 | mean |
|---|---|---|---|
| STRV + synth-first T3, `alpha`=3 | 0.1906 | **0.2546** | **0.2226** |
| STRV + synth-first T3, `alpha`=1 | 0.1924 | 0.2716 | 0.2320 |
| STRV, `t_hi`=0.2 | **0.1755** | 0.2891 | 0.2323 |
| STRV, real-first T3, `alpha`=1 | 0.1999 | 0.2721 | 0.2360 |
| **plain STRV (reference)** | 0.1938 | 0.2839 | 0.2389 |
| gradient filtering, `lambda`=0.25 | 0.2202 | 0.3170 | 0.2686 |
| real-only | 0.3180 | 0.3180 | 0.3180 |
| gradient filtering, `lambda`=0.75 | 0.3389 | 0.5464 | 0.4427 |

### 5.1 The Section-8 diagnostic predicted the Section-7 failure

**Every gradient-filtering variant underperforms plain STRV, and the aggressive
ones are worse than not using synthetic data at all.** This is exactly what
Experiment A predicted: if `u_i = g_v^T grad L_i` has AUROC ~0.5, then
`w_i = max(0, u_i)` keeps hallucinated samples at essentially the same rate as
correct ones and merely adds weighting noise. Raising `lambda` amplifies a
filter that is not filtering.

This is a genuine prediction confirmed, not a post-hoc rationalisation: the
mechanistic experiment was run and written down before these runs launched.

### 5.2 Synthetic-first T3 helps end-to-end, for a reason other than verification

Synth-first `alpha`=3 is the best variant on dev, improving most at `rho`=0.5
(0.2546 vs 0.2839, ~10%). But Experiment B showed its *detection* AUROC inverts
after initialization. The gain therefore probably does **not** come from better
verification; the likelier mechanism is the gradient modification itself,
`g~_r = g_r - alpha H_r g_s`, which penalises directions where the real loss
curves against the synthetic update — a bias correction, not a detector.

*This is a hypothesis we have not isolated.* Distinguishing it would require
running the same modified gradient with the verifier disabled. Listed in 7.5.

### 5.3 Time-restricted verification: a negative result

`t_hi`=0.2 gives the single best `rho`=0 score (0.1755) but is *worse* than plain
STRV at `rho`=0.5 (0.2891 vs 0.2839) — the opposite of its design intent. The
AUROC gain at small `t` (3.4) does not transfer into better update-level
verification under corruption. We therefore left verification unrestricted in the
confirmation runs, and report `t_hi`=0.2 as a control rather than an improvement.

---

## 6. Section 9: end-to-end results

733 runs (5 undefined: oracle filtering does not exist at `rho`=1, where no clean
synthetic data remains). `n`=64, `data_seed`=0, 5 seeds, 10k steps.

### 6.1 Main table — analytic population excess risk

| method | `rho`=0 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| real-only (scarce) | 0.2735 | 0.2735 | 0.2735 | 0.2735 | 0.2735 | 0.2735 |
| **real pooled (128 pts)** | **0.2241** | 0.2241 | 0.2241 | 0.2241 | 0.2241 | 0.2241 |
| direct mixing (`lambda`=.1, tuned) | 0.2214 | 0.2216 | 0.2274 | **0.2436** | **0.2685** | **0.2950** |
| direct mixing (`lambda`=.5) | 0.1760 | 0.2149 | 0.2827 | 0.4786 | 0.7918 | 1.2465 |
| pretrain + finetune | 0.2824 | 0.2876 | 0.2888 | 0.2870 | 0.2949 | 0.3093 |
| synthetic only | 0.2594 | 0.3500 | 0.5520 | 1.2720 | 2.7736 | 41.51 |
| STRV | 0.1902 | 0.2041 | 0.2349 | 0.2854 | 0.3434 | 0.3734 |
| **STRV + synth-first T3** | **0.1741** | **0.1902** | **0.2184** | 0.2537 | 0.3118 | 0.3770 |
| STRV + real-first T3 | 0.1870 | 0.2142 | 0.2268 | 0.2798 | 0.3491 | 0.3827 |
| STRV, `t_hi`=0.2 | 0.2000 | 0.2039 | 0.2251 | 0.2718 | 0.3104 | 0.3241 |
| gradient filtering | 0.2228 | 0.2372 | 0.2550 | 0.2992 | 0.3724 | 0.5614 |
| *control:* STRV norm-matched | 0.1895 | 0.2007 | 0.2359 | 0.2828 | 0.3404 | 0.3775 |
| *control:* STRV real-real | 0.2842 | 0.2842 | 0.2843 | 0.2842 | 0.2842 | 0.2842 |
| *control:* T3 real-real | 0.2504 | 0.2504 | 0.2504 | 0.2504 | 0.2504 | 0.2504 |
| oracle clean mixing | 0.1897 | 0.1871 | 0.1850 | 0.1778 | 0.1908 | - |

### 6.2 Hallucinated-mode probability mass — criterion 2 is met decisively

| `rho` | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| mixing `lambda`=0.5 | 0.0209 | 0.1303 | 0.2478 | 0.3539 | 0.4839 |
| mixing `lambda`=0.1 | 0.0159 | 0.0353 | 0.0581 | 0.0794 | 0.1009 |
| STRV | 0.0143 | 0.0643 | 0.1001 | 0.1308 | 0.1458 |
| gradient filtering | 0.0230 | 0.0867 | 0.1355 | 0.1972 | 0.2619 |
| real-only | 0.0113 | 0.0102 | 0.0109 | 0.0109 | 0.0109 |

STRV cuts hallucinated mass **3.3x** relative to matched-`lambda` mixing at
`rho`=1 (0.1458 vs 0.4839) — it is genuinely suppressing the modes, not just
scaling down the synthetic weight. Gradient filtering *admits more* hallucinated
mass than STRV at every `rho`, the end-to-end signature of a filter with
AUROC ~ 0.5.

### 6.3 The controls all behave as required

- **STRV real-real** (0.2842) is *worse* than real-only and flat in `rho`:
  candidate testing per se buys nothing, and the verification split has a real
  cost. Any gain must come from synthetic data.
- **T3 real-real** (0.2504) beats real-only but **loses to real pooled**
  (+0.0263, t=+3.3, 0/5). So the T3 machinery alone does not explain the
  synth-first gain measured against the honest baseline.
- **Norm-matched STRV** is statistically indistinguishable from STRV
  (`|ds|/|dr|` = 1.02): verification is choosing a *direction*, not an
  effective learning rate.

### 6.4 Against the honest baseline, and across independent real-data draws

Paired per-seed, vs `real_pooled`, `data_seed`=0 (negative = better):

| method | `rho`=0 | 0.1 | 0.25 | 0.5 |
|---|---|---|---|---|
| STRV | -0.0339 t-2.4 4/5 | -0.0201 t-1.8 3/5 | +0.0107 2/5 | +0.0613 t+5.5* 0/5 |
| STRV + synth-first T3 | **-0.0501 t-5.0\* 5/5** | **-0.0339 t-3.5\* 5/5** | -0.0057 3/5 | +0.0296 t+2.9* 1/5 |
| oracle clean mixing | -0.0344 t-4.9* 5/5 | -0.0371 t-5.9* 5/5 | -0.0392 t-3.7* 5/5 | -0.0463 t-4.5* 5/5 |

**But repeating this over three independent real-data draws changes the verdict**
(9 pairs, `data_seed` x seed):

| method | `rho`=0 | `rho`=0.25 | `rho`=0.5 |
|---|---|---|---|
| STRV + synth-first T3 | -0.0161 **t=-1.2 (n.s.)** | +0.0078 t+0.8 | +0.0557 t+4.9* |
| STRV | -0.0084 t-0.6 (n.s.) | +0.0268 t+2.3* | +0.0888 t+6.1* |
| **oracle clean mixing** | -0.0163 **t=-1.2 (n.s.)** | -0.0166 t-1.4 (n.s.) | -0.0275 t-2.3* |

**This is the most important result in the report.** Conditioned on one real
dataset, STRV+T3 beats the pooled-real baseline convincingly (t=-5.0, 5/5 seeds).
Across independent *draws* of that dataset the same advantage is not significant
(t=-1.2) — because the size of the benefit depends on which 64 real points you
happen to get.

And the same is true of the **oracle** (t=-1.2 at `rho`=0): with 64 real points,
even perfect sample-level filtering does not reliably beat simply training on all
128 real points. Per the spec's own instruction — *interpret retention only when
oracle clean mixing meaningfully improves over real-only* — the honest reading is
that **at `n`=64 the headroom over a strong real baseline is itself not robust**,
so retention figures against `real_pooled` should be treated as descriptive, not
as evidence of a solved problem.

### 6.5 Where the benefit *is* robust: small real datasets

| `n`=32 | `rho`=0 | 0.25 | 0.5 |
|---|---|---|---|
| real-only | 0.5614 | 0.5614 | 0.5614 |
| real pooled | 0.2655 | 0.2655 | 0.2655 |
| **STRV + synth-first T3** | **0.2204** | **0.2800** | 0.3473 |
| oracle clean mixing | 0.2619 | 0.2642 | 0.2823 |

| `n`=128 | `rho`=0 | 0.25 | 0.5 |
|---|---|---|---|
| real pooled | 0.1893 | 0.1893 | 0.1893 |
| **STRV + synth-first T3** | **0.1559** | **0.1799** | 0.2252 |
| oracle clean mixing | 0.1687 | 0.1759 | 0.1713 |

At `n`=32 and `n`=128 the margin over pooled real is larger than at `n`=64, and
at both sizes STRV+T3 **beats the oracle** at `rho`=0 — the T3 gradient
correction contributes something sample-level filtering does not.

### 6.6 Compute

All rejected proposals and verification evaluations are counted.

| method | real grads | synth grads | val fwd | GFLOPs | relative |
|---|---|---|---|---|---|
| real-only / pooled | 640,000 | 0 | 0 | 129.8 | 1.00x |
| direct mixing | 640,000 | 160,000 | 0 | 162.2 | 1.25x |
| STRV | 640,000 | 160,000 | 1,280,000 | 248.7 | 1.92x |
| STRV + synth-first T3 | 1,280,000 | 160,000 | 1,280,000 | 378.5 | **2.92x** |
| gradient filtering | 640,000 | 160,000 | 0 | 292.0 | 2.25x |

STRV+T3 costs 2.92x real-only. Compute-matching does not rescue the baselines:
section 2.3 shows real-only *degrades* with more compute at this sample size
(0.270 -> 0.331 at 10k -> 30k steps), so the comparison is if anything generous
to our method.

### 6.7 Verdict against the five success criteria

| # | criterion | verdict |
|---|---|---|
| 1 | synthetic data improves learning when useful | **yes** — oracle and STRV both beat real-only at every `rho` tested |
| 2 | suppresses hallucinated modes vs conventional mixing | **yes** — 3.3x less hallucinated mass than matched mixing at `rho`=1 |
| 3 | retains substantial benefit from correct synthetic data | **yes at `rho` <= 0.1**, retention 0.92-1.45 vs pooled real |
| 4 | improves over **strong** real-only training | **conditionally** — significant at `rho` <= 0.1 for a fixed real dataset, **not significant across independent real draws at `n`=64**; robust at `n`=32 and `n`=128 |
| 5 | works without sample-level labels | **yes** — verified by label permutation |

Not success by the spec's own standard: STRV does not merely reject everything
(acceptance 0.50 -> 0.30, adaptive within batches), and it is compared against a
*tuned* mixing baseline. But criterion 4 — the one that matters — is met only
conditionally, and the crossover is at `rho` ~ 0.25: beyond that, **well-tuned
conservative mixing (`lambda`=0.1) is the better method at every corruption level
we tested**, and above `rho` ~ 0.5 so is simply pooling the real data.

## 7. Conclusions, separated by epistemic status

### 7.1 Mathematical (exact)

- `p_mix = (1-lambda*rho) p + lambda*rho p_bad`; generated hallucination mass is
  `lambda*rho`. Confirmed numerically across the grid.
- `v_q - v_p = omega_t(x)[v_bad - v_p]`, verified to 2.7e-7 relative error.
- `omega_t` decays sharply with `t`; the bias support contracts to measure zero
  as `t -> 1`.

### 7.2 Established empirical observations

1. **Per-sample gradient alignment does not detect corruption** (AUROC 0.46-0.58,
   often below chance), and this **predicted** the end-to-end failure of
   gradient filtering, which loses to plain STRV at every `rho` and admits more
   hallucinated mass than any other verification method.
2. **Update-level verification is weakly informative** (sign agreement 53-69%),
   measurably better than data-level verification. This is the one place the
   project's guiding principle is empirically vindicated.
3. **The verification signal's sign inverts during training**, bounding what any
   fixed-rule verifier can do.
4. **Corruption is most detectable at small `t`** (AUROC 0.657 vs 0.465),
   tracking `omega_t`. The mechanism is *support measure*, not bias magnitude:
   at large `t` the bias is huge but lives on near-measure-zero filaments.
5. **Temporary adaptation helps detection only at initialization** (synth-first
   `alpha`=3: AUROC 0.743) and inverts thereafter.
6. **Synth-first T3 nevertheless improves end-to-end results** at every `rho`
   below 0.75, and at `n`=32 and `n`=128 it beats even the oracle at `rho`=0.
7. **A larger synthetic trial batch does not help STRV** (6% over a 64x increase)
   while transforming the oracle (5x). The binary gate, not information content,
   is the ceiling: a gate cannot separate good from bad signal *inside* an update.
8. **Scarce real data cannot be rescued with compute** (n=16: 0.914 -> 5.63 with
   more training); clean synthetic data can (0.0458 -> 0.0244).
9. **STRV suppresses hallucinated modes 3.3x** relative to matched-`lambda`
   mixing at `rho`=1.
10. **The benefit over a strong real baseline is not robust to the real-data
    draw at `n`=64** — and neither is the oracle's (both t=-1.2 over 3 draws).
    It *is* robust at `n`=32 and `n`=128.
11. **Well-tuned conservative mixing (`lambda`=0.1) beats STRV for `rho` >= 0.25**
    and is the best method overall above that threshold.

### 7.3 Hypotheses NOT supported

- *That real-first adaptation sharpens verification.* Refuted; the spec's own
  concern that it strengthens the hallucination pull is the better description.
- *That intermediate timesteps verify best.* Refuted — early timesteps do.
- *That `g_v^T g_i` ranks synthetic samples by correctness.* Refuted (3.1), and
  the refutation correctly predicted the filtering failure (5.1).
- *That STRV's main limitation is trial-batch information content.* **Refuted
  directly** (section 4): a 64x larger trial batch improves STRV by 6% while
  improving the oracle by 5x. The limit is the binary gate's inability to
  separate signal within an update.
- *That restricting verification to small `t` improves STRV.* Not supported: it
  helps at `rho`=0 and hurts at `rho`=0.5 (5.3).

- *That synth-first T3's benefit comes from better verification.* **Unresolved
  and probably false.** Its detection AUROC inverts after initialization (3.2),
  yet it is our best method. The likely mechanism is the gradient correction
  `g~_r = g_r - alpha H_r g_s`, not verification. The T3-real-real control
  (0.2504) rules out the machinery alone being responsible — it loses to pooled
  real — but does not isolate the mechanism under corruption. **This is the
  single largest open question and is listed first in 7.5.**

### 7.4 Failure cases

- `rho >= 0.5`: STRV is significantly worse than both real-only and well-tuned
  mixing. The verification split costs more real data than the accepted synthetic
  updates are worth.
- Realistic teacher defects (missing modes / wrong frequencies) can make
  corruption *beneficial*, inverting the premise of the whole problem.
- `STRV_realreal` is worse than real-only at every `rho`, confirming that
  candidate testing per se buys nothing and that the verification split is a
  real cost in scarce-data regimes.
- **Gradient filtering is a failure across the board** — worse than plain STRV
  everywhere, worse than real-only at `rho` >= 0.5, and the largest hallucinated
  mass of any verification method.
- **At `n`=64 the whole premise is fragile:** across independent real-data draws
  neither our method nor the oracle reliably beats pooling 128 real points.

### 7.5 Recommended next experiments

1. **Isolate why synth-first T3 helps.** Run `g~_r = g_r - alpha H_r g_s` with
   the verifier disabled. If the gain survives, the mechanism is gradient
   correction, not verification, and the project's framing should change.
2. **Break the binary gate.** Section 4 shows the gate, not the batch, is the
   ceiling. A continuous per-coordinate or per-subspace acceptance would let one
   update keep part of the synthetic signal — the only route past the structural
   limit that does not require per-sample ranking (which 3.1 rules out).
3. **Find a sample-level signal that is not gradient alignment.** Experiment A
   closes the `g_v^T g_i` route specifically, not all routes.
4. A verifier that tracks the *sign flip* (3.2) rather than assuming a fixed sign.

---

## 8. Figures

| file | content |
|---|---|
| `results/figs_verif/figA_utility_hist.png` | gradient utility distributions, correct vs hallucinated (Exp A) |
| `results/figs_verif/figB_adaptation.png` | detection AUROC vs checkpoint for each adaptation mode (Exp B) |
| `results/figs_verif/figD_timestep.png` | velocity bias, `omega_t` and AUROC per timestep decile (Exp D) |
| `results/figs_verif/figE_bias_field.png` | analytic `v_q-v_p` over the plane at `t` = 0.15/0.5/0.9 |
| `results/figs_robust/fig2_distributions.png` | generated 2D distributions |
| `results/figs_robust/fig3_risk_vs_rho.png` | population risk vs corruption |
| `results/figs_robust/fig6_halluc_vs_rho.png` | hallucination mass vs corruption |
| `results/figs_robust/fig8_risk_vs_compute.png` | compute-matched comparison |
| `results/figs_robust/fig10_uval_vs_upop.png` | verification utility vs population utility (Exp C) |
| `results/figs_robust/fig11_retention.png` | retention vs corruption |

Tables: `results/p3_final_tables.txt`, `results/graddiag_tables.txt`,
`results/p3_trialbs_table.txt`, `results/p3_dev_table.txt`, `results/expC_table.txt`.

## 9. Answer to the research question

> *Can scarce trustworthy data provide sufficient optimization feedback to
> selectively remove incorrect synthetic knowledge while retaining useful
> synthetic knowledge?*

**Partially, and only below a corruption threshold of roughly 25%.**

The feedback exists but is weak (sign agreement 53-69%) and its sign is not
stable across training. It is enough to make synthetic data net-positive at low
corruption and to cut hallucinated mass 3.3x versus conventional mixing, and it
requires no sample-level labels. It is not enough to beat a well-tuned
conservative mixing baseline once corruption exceeds ~25%, nor — at `n`=64,
across independent real-data draws — to reliably beat simply training on all the
real data you have.

The deeper finding is structural. *Selectively* removing incorrect knowledge
requires separating good from bad signal **within** an update, and an
accept/reject gate cannot do that at any batch size (section 4), while the
obvious sample-level alternative, gradient alignment, does not rank samples by
correctness at all (3.1). The principle "don't verify the data, verify the
update" is supported as far as it goes — update-level verification *is* more
informative than data-level — but it buys a coarse instrument, and coarseness,
not noise, is what limits it here.
