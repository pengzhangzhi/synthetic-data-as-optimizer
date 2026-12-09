# Backpropagation for Synthetic Data Curation

Can we optimise synthetic training-data weights by backpropagating downstream
generative performance through the student's training process?

**Short answer: the mechanism works and the learned dataset genuinely transfers
to a fresh model — but on this benchmark it never beats simply pooling the real
data, and it is far behind a kNN density filter. The limiting factor is the
supervision (64 validation points), and we can show that analytically.**

All numbers are analytic population excess risk (lower is better) unless stated.

---

## 1. Pre-flight checks (spec section 16) — 11/11 pass

`sanity_bilevel.py`:

| check | result |
|---|---|
| hypergradient vs finite differences, K=1/10/100 | rel err **5.1e-7 / 1.3e-7 / 1.6e-7** |
| uniform weights == conventional mixing | max abs 7.5e-9 (float32 eps) |
| global rescaling of `w` is a no-op | max abs 7.5e-9 |
| differentiable Adam == reference Adam | max abs 6.0e-8 |
| outer lr = 0 leaves weights unchanged | exact |
| weighted-mean normalisation | exact |
| K-means deterministic and label-free | yes |
| rho_eff / ESS arithmetic | exact |

Two notes that matter for anyone reproducing this:

- **The hypergradient check FAILS in float32** and must be run in float64.
  `dJ/d(logit)` is ~1e-6 against `J ~ O(1)`, so a central difference in float32
  is pure rounding noise — we measured relative errors up to 1e27 before
  switching. A float32 check would wrongly condemn a correct implementation.
- The synthetic term is a **normalised** weighted mean, so a global rescaling of
  `w` is provably a no-op. The degenerate "shrink all synthetic weight" solution
  is excluded *by construction*, not by a regulariser (spec section 8).

---

## 2. Experiment 0: the categorical sandbox sets the ceiling

With a closed-form population minimiser `theta*(w) = (1-lam) p_train + lam m(w)`,
the bilevel optimum is solvable exactly:

> **lam · m\* = p_val − (1−lam) · p_train**     (projected onto the simplex)

Downstream optimisation steers the student to the **validation** distribution,
not to the truth. Consequences, all verified numerically (analytic hypergradient
matches finite differences to 6.75e-10):

| case | TV to p_true, uniform | TV to p_true, bilevel | effective corruption |
|---|---|---|---|
| A. population limit | 0.1500 | **0.00009** | 0.30 -> 0.0002 |
| B. finite real, n=64 | 0.1500 | **0.1094** | 0.30 -> 0.0002 |
| B. finite real, n=256 | 0.1500 | 0.0352 | 0.30 -> 0.0002 |
| C. wrong synthetic frequencies | 0.1500 | **0.0000** | - |
| D. rare legit mode, in p_val | 0.1500 | 0.0001 | 0.30 -> 0.0002 |
| E. rare legit mode **absent from p_val** | 0.1500 | 0.0250 | legit weight -> **0.006** |

1. **Removing hallucinations is the easy part**: effective corruption goes to
   ~0 in every case, even with 64 real points.
2. **Matching the truth is the hard part**: at n=64 the bilevel optimum fits the
   validation sample perfectly (TV 0.00009 to `p_val`) yet sits **0.109 from
   `p_true`** — barely better than uniform's 0.15. It downweights a *legitimate*
   category by 58% purely to chase validation noise. Outer-loop overfitting, in
   closed form.
3. **Case E is the fundamental limit**: a legitimate mode missing from the
   validation sample has its weight driven to ~0. Held-out real loss cannot
   distinguish "hallucinated" from "real but unobserved".

### Pre-registered prediction (recorded before the neural runs)

Expected mode-proportion TV between `p_hat_val` and `p`, 8 equiprobable modes:

| n_val | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|
| E[TV] | 0.182 | **0.131** | 0.093 | 0.066 | 0.033 |

So at `n_val`=64 the attainable mode-TV floor is ~0.13 **even with perfect
optimisation**. Any measured value near it is the supervision limit, not an
algorithmic failure.

---

## 3. Experiment 1: does downstream attribution beat one-step alignment?

Group-level hypergradient AUROC for separating majority-hallucinated from
majority-correct K-means clusters (0.5 = chance). K-means on the raw synthetic
samples is label-free and separates cleanly (clusters span 0-100% purity).

**rho = 0.5, 32 groups:**

| checkpoint | K=1 | K=10 | K=100 |
|---|---|---|---|
| 0 | 0.596 | 0.463 | 0.522 |
| 500 | **0.816** | 0.627 | 0.702 |
| 2000 | 0.647 | 0.714 | **0.804** |
| 10000 | 0.498 | 0.671 | **0.757** |

**Yes — longer horizons are better, and far more stable.** At the final
checkpoint K=1 collapses to chance (0.31-0.50 across settings) while K=100 holds
0.54-0.76. Split-half stability across independent validation batches is
**+0.67 to +0.95 for K=100** versus near-zero or negative for K=1.

So the central hypothesis of this spec is **supported**: multi-step downstream
influence is a real signal where immediate gradient alignment (AUROC 0.46-0.58)
is not. At initialisation every horizon is at chance — the signal only exists
once the student has learned something.

**But the comparison that matters:** a kNN distance to the 64 real points scores
**AUROC 0.997** on the same task. Bilevel attribution is a genuine signal that is
two orders of magnitude weaker than looking at where the points are.

---

## 4. Experiment 2: does weight optimisation reduce effective corruption?

30 runs, 3 seeds, 10k steps, lam=0.5.

| rho | K | groups | rho_eff | w_bad/w_good | ESS frac |
|---|---|---|---|---|---|
| 0.25 | 1 | 32 | 0.25 -> 0.170 | 0.619 | 0.554 |
| 0.25 | 10 | 32 | 0.25 -> **0.151** | 0.533 | 0.720 |
| 0.50 | 1 | 32 | 0.50 -> 0.324 | 0.484 | 0.460 |
| 0.50 | 10 | 16 | 0.50 -> 0.323 | 0.480 | 0.643 |
| 0.50 | 10 | 32 | 0.50 -> 0.303 | 0.439 | 0.611 |
| 0.50 | 10 | 64 | 0.50 -> **0.298** | 0.427 | 0.603 |
| 1.00 | 10 | 32 | 1.00 -> 1.000 | n/a | 0.351 |

**Partially.** Corruption falls by ~40% and bad groups end at roughly half the
weight of good ones — directional, never decisive. The sandbox reached ~0 and the
density filter reaches 0.003-0.0095; bilevel stops at 0.15-0.30. K=10 beats K=1
on every measure, consistent with Experiment 1. ESS stays healthy (0.55-0.80), so
this is selective downweighting, not collapse. At rho=1.0 `rho_eff` correctly
stays 1.0 — there is nothing to re-weight toward — and ESS drops instead.

---

## 5. Experiment 3: does the learned dataset transfer to a FRESH model?

The decisive test. Weights frozen, student discarded, new model trained from
scratch; 3 initialisation seeds.

| rho | K | grp | **learned** | uniform (original) | random (shuffled, matched ESS) |
|---|---|---|---|---|---|
| 0.00 | 10 | 32 | 0.2395 / hal 0.0160 | **0.2306** / 0.0135 | 0.2235 / 0.0140 |
| 0.25 | 1 | 32 | 0.2971 / 0.0826 | 0.3202 / 0.1220 | 0.3550 / 0.1112 |
| 0.25 | 10 | 32 | **0.2631** / 0.0781 | 0.3202 / 0.1220 | 0.3229 / 0.1164 |
| 0.50 | 10 | 32 | **0.2884** / 0.1391 | 0.4973 / 0.2278 | 0.5440 / 0.2188 |
| 0.50 | 10 | 64 | 0.2921 / 0.1394 | 0.4973 / 0.2278 | 0.5565 / 0.2322 |
| 1.00 | 10 | 32 | 1.1682 / 0.4727 | 1.2412 / 0.4935 | 1.3982 / 0.4938 |

**Yes — the dataset itself improved.** At rho=0.5 a fresh student trained on the
learned weights scores 0.2884 against 0.4973 on the original mixture, a **42%
reduction**, with hallucinated mass down 39% (0.2278 -> 0.1391). The improvement
survives discarding the student that produced it.

**The random control is what makes this meaningful.** Shuffled weights with
matched ESS score 0.5440 — *worse* than uniform. So the gain comes from **which**
groups were downweighted, not from the shape of the weight distribution. This was
the control most likely to deflate the result, and it does not.

**At rho=0 the learned weights are slightly harmful** (0.2395 vs 0.2306): with no
corruption to remove, reweighting only injects validation noise. Exactly the
sandbox's case-B pathology.

---

## 6. The verdict against honest baselines

| | rho=0 | rho=0.25 | rho=0.5 | rho=1.0 |
|---|---|---|---|---|
| real-only (64) | 0.2735 | 0.2735 | 0.2735 | 0.2735 |
| **real pooled (128)** | **0.2241** | **0.2241** | **0.2241** | **0.2241** |
| tuned mixing lam=0.1 | 0.2214 | 0.2274 | 0.2436 | 0.2950 |
| bilevel, fresh model | 0.2395 | 0.2631 | 0.2884 | 1.1682 |
| oracle clean mixing | 0.1897 | 0.1850 | 0.1778 | - |
| **kNN-5 density filter** | **0.1758** | **0.1911** | **0.2011** | **0.2241** |

**Bilevel curation never beats pooling the real data**, at any corruption level,
and loses to a kNN density filter by a wide margin everywhere. It beats the
original synthetic mixture decisively, and tuned conservative mixing at rho=0.5
and above — but those are not the bar.

---

## 7. Answers to the eight questions

1. **Can downstream real loss identify harmful synthetic samples/groups?**
   Yes at the group level — AUROC up to 0.82, stability +0.67..+0.95 at K=100.
   Not at a level competitive with spatial density (0.997).
2. **Does longer-horizon attribution beat one-step?** **Yes, clearly.** K=1
   decays to chance by the end of training (0.31-0.50); K=100 holds 0.54-0.80
   and is far more stable. This is the spec's central hypothesis, confirmed.
3. **Does optimising weights reduce effective corruption?** Partially:
   0.25 -> 0.15 and 0.50 -> 0.30 (~40%), versus ~0 for the sandbox and
   0.003-0.0095 for density filtering.
4. **Does the model generate fewer hallucinated modes?** Yes: 0.2278 -> 0.1391
   at rho=0.5 (-39%).
5. **Does independent real test performance improve?** Versus the original
   synthetic mixture yes (-42% at rho=0.5); versus pooled real data, no.
6. **Does the learned dataset transfer to a fresh model?** **Yes** — and it
   beats a matched-ESS random reweighting, so the content of the weights is what
   carries the benefit.
7. **How much useful synthetic knowledge is retained?** Enough that at rho=0.25
   and 0.5 the curated mixture beats the uncurated one by 18% and 42%; but at
   rho=0 curation is net harmful, so it does not cleanly preserve a clean set.
8. **When does it fail?** (a) rho=0, where there is nothing to remove and
   reweighting injects validation noise; (b) rho=1.0, where there is no clean
   synthetic knowledge and the right answer is to abstain — bilevel cannot,
   because fixed-lam normalised weights make "use less synthetic data"
   unrepresentable; (c) whenever a legitimate mode is under-represented in the
   64 validation points (sandbox case E); (d) against any baseline that uses the
   validation points as *training* data instead of as supervision.

---

## 8. Conclusions by epistemic status

### Mathematical (exact)
- `lam·m* = p_val − (1−lam)·p_train`: the bilevel optimum targets the validation
  distribution. Verified to 6.75e-10 against finite differences.
- A global rescaling of `w` is a no-op under normalised weighting.
- Expected mode-TV floor from validation sampling: 0.131 at n_val=64.

### Established empirically
- Multi-step attribution (K=10,100) is substantially better and far more stable
  than one-step (K=1), which decays to chance late in training.
- Bilevel curation reduces effective corruption ~40% and hallucinated mass ~39%.
- **The learned weights transfer to a freshly initialised model**, and beat a
  matched-ESS random reweighting — the dataset improved, not just one trajectory.
- Bilevel curation does not beat pooled real-only training at any corruption
  level, and is far behind a kNN density filter.
- At rho=0 curation is mildly harmful; at rho=1.0 the fixed-lam formulation
  cannot express the correct answer (abstain).

### Not established / open
- Per-sample weights (we only ran group weights; the spec's staged plan says to
  earn that step, and group-level results do not justify it here).
- Cross-draw robustness: everything here is `data_seed=0`, 3 seeds.
- Whether the ~0.13 validation floor is the *binding* constraint: our measured
  gap to pooled-real is larger than that floor alone would explain, so there is
  probably a second limitation (plausibly hypergradient noise) that we have not
  isolated.

---

## 9. Recommendation

The mechanism is real and the fresh-model transfer is a genuine positive result.
But three independent lines now point the same way — gradient alignment at
AUROC~0.5, update verification at 53-69% sign agreement, and bilevel attribution
at AUROC 0.82 — while a kNN distance scores 0.997 and beats every method we have
built. **This 2D benchmark can no longer discriminate between curation
algorithms**, because its corruption is spatially separable and 64 real points
are enough to find it geometrically.

Further algorithmic work should move to a setting where density estimation from
scarce real data is genuinely hard: higher dimension, hallucinations overlapping
the true support, or teacher error that is distributional rather than spatial.
The sandbox result — that supervision from `n_val` points caps achievable
fidelity at ~0.13 TV — should be carried forward as a design constraint on any
such benchmark, since it bounds *every* method that uses held-out real loss.
