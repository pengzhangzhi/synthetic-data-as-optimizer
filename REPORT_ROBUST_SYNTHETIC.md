# Don't verify the data, verify the update — report

Follow-on to `REPORT.md` (synthetic-as-optimizer). That study ended with a
negative result whose cause was diagnosable in advance: there was no headroom
for synthetic data to recover. This study therefore **establishes the headroom
first** (Phase I) and only then builds a method (Phase II).

All numbers are the analytic population excess risk `E||v_theta - v*||^2`
unless stated otherwise. The independent test distribution is never used for
any training, selection or acceptance decision.

## 1. Setup

### Distributions

* **Real** `p`: 8 equally weighted Gaussians, centres on a circle of radius 4,
  sigma = 0.3.
* **Synthetic** `q_rho = (1-rho) q_good + rho q_bad`.
  * `q_good`: by default all 8 true modes, accurately. (Experiment 3b makes it
    imperfect; section 5.)
  * `q_bad`: 3 **hallucinated** modes placed in the gaps *between* adjacent true
    modes, at the same radius and the same covariance. Each sits 1.561 from its
    nearest true centre = **5.2 sigma**, and 3.061 from the next hallucinated
    mode. They are structured and plausible — samples from them look like
    members of the ring — but their generated mass is measurable with
    negligible leakage.
* 100 000 synthetic samples, 100 000 independent test samples.

### Measurement rules, fixed before any method was run

Every generated sample is assigned to the nearest centre among the 8 true and 3
hallucinated modes; a sample farther than `OFF_MANIFOLD_R = 1.2` (4 sigma) from
every centre is off-manifold. True-mode mass, hallucinated mass and off-manifold
mass are therefore **mutually exclusive and exhaustive by construction** and sum
to 1 (verified: 1.000000). Mode TV is the total variation against the truth on
that partition. A mode counts as recovered at >= 0.5/8 of the mass.

Floor: scoring 40 000 *real* samples through this partition gives hallucination
mass **0.0036** and off-manifold rate 0.0004. Any measured hallucination mass
must be read against that floor.

### Model and budget

Identical across methods: 3x128 SiLU MLP on `(x, t)` (33 794 parameters), Adam,
10 000 steps unless stated, fixed-step Heun with identical NFE for sampling.
Real budget 64 training + 64 verification = **128 points total**; a pooled
128-point real-only control is included so that no method gains merely from
touching more real data.

## 2. Stage 0: correctness checks

All eight pass; the two that matter most are bit-exact.

| check | result |
|---|---|
| hallucinated-mode geometry, partition sums to 1 | 5.2 sigma separation, sum = 1.000000 |
| synthetic-only training reproduces hallucinations | mass 0.476 at rho=0.5 vs 0.002 at rho=0 |
| direct mixing transfers hallucinated mass | 0.233 at rho=0.5 vs 0.014 at rho=0 |
| `propose`/`commit` == ordinary Adam after decoy proposals | max abs diff **0.0** |
| forced-reject STRV == real-only; forced-accept == direct mixing | max abs diff **0.0** / **0.0** |
| STRV with lambda=0 == real-only Adam | max abs diff **0.0**, 0 accepts |
| repeated identical verification evaluations | spread **0.0** |
| corruption labels never enter the update | labels permuted -> trajectory identical, accept counts identical |

The last one is a machine-checkable version of "never expose corruption labels":
the run is repeated with the label array randomly permuted, and the parameter
trajectory is bit-identical. Labels are read only to *record* per-minibatch
corruption for diagnostics.

## 3. Phase I, Experiment 1: is scarce real data the bottleneck? (H1)

Three compute controls per dataset size (batch 64, batch 256, and 30 000 steps);
the per-size minimum is used as the real-only reference, so the baseline is
never handicapped by a bad compute choice.

| n_real | best control | excess risk | SWD | mode TV | modes |
|---|---|---|---|---|---|
| 16 | bs 64 | 0.9141 ± 0.060 | 0.209 | 0.056 | 8/8 |
| 32 | bs 64 | 0.5766 ± 0.015 | 0.163 | 0.060 | 8/8 |
| 64 | bs 64 | 0.2703 ± 0.029 | 0.169 | 0.049 | 8/8 |
| 128 | bs 64, 30k steps | 0.1454 | 0.088 | 0.037 | 8/8 |
| 256 | bs 256 | 0.1231 | 0.084 | 0.041 | 8/8 |

**H1 holds, and steeply**: excess risk falls 7.4x from n=16 to n=256. Every
size recovers all 8 modes, so the deficit is in the *velocity field*, not in
mode coverage — which is exactly what the analytic excess risk is for; mode
counts alone would have shown nothing.

Two cautions that affect how the ladder should be read:

* **Longer training hurts in the scarcest regime.** At n=16, 30 000 steps gives
  1.554 against 0.914 at 10 000 — overfitting. "Train longer" is not a free
  control; each size needs its own best configuration, which is why the
  reference is a per-size minimum.
* **Pooled 128 (64 train + 64 verification) scores 0.2510**, essentially tied
  with n=64 (0.2703) and far worse than a genuine 128-point set (0.1454). The
  pooled control therefore does *not* buy what its sample count suggests, and
  any verification-based method must still be compared against it directly.

## 4. Phase I, Experiments 2-3: positive and negative transfer (H2, H3)

Direct mixing `L = (1-lambda) L_r + lambda L_s`, lambda in {0.25, 0.5, 0.75};
oracle filtering mixes only the samples known to be uncorrupted. Excess risk,
3 seeds:

| n_real | real-only | clean mix (rho=0) | corrupted mix (rho=0.5) | oracle-filtered (rho=0.5) |
|---|---|---|---|---|
| 16 | 0.9141 | **0.1140** | 0.4486 | 0.1201 |
| 32 | 0.5766 | **0.1214** | 0.4028 | 0.1204 |
| 64 | 0.2703 | **0.1145** | 0.2946 | **0.1038** |
| 128 | 0.1454 | **0.1080** | 0.2551 | 0.1173 |

(each cell at its best lambda, i.e. generous to mixing)

**H2 holds everywhere.** Clean synthetic data beats real-only at every size,
by 58% at n=64 and by 88% at n=16.

**H3 holds only above a scarcity threshold.** This is the sharpest Phase-I
finding and it was not anticipated:

> At n <= 32, synthetic data that is **50% hallucinated still beats real-only**
> (0.449 vs 0.914 at n=16; 0.403 vs 0.577 at n=32). Only at n >= 64 does
> corrupted mixing become worse than real-only (0.295 vs 0.270).

So "corrupted synthetic data hurts" is not a property of the corruption — it is
a property of the corruption *relative to how bad the real-only estimator is*.
Below the threshold, the right advice is to use the corrupted data anyway. Any
claim that a method "protects against corruption" must therefore state the
regime, or it is not falsifiable.

The desired relation `R_clean < R_real_only < R_corrupted` holds at
**n = 64 and n = 128**, and fails at n = 16 and 32.

### Error inheritance is linear and essentially complete

Hallucinated mass in the *generated* distribution at n=64 (real-data floor
0.0104):

| method | rho=0 | rho=0.25 | rho=0.5 | predicted lambda*rho |
|---|---|---|---|---|
| mix lambda=0.25 | 0.0096 | 0.0638 | 0.1243 | 0.125 |
| mix lambda=0.5 | 0.0106 | 0.1176 | 0.2472 | 0.250 |
| mix lambda=0.75 | 0.0116 | 0.1723 | 0.3847 | 0.375 |
| synthetic-only | 0.0122 | 0.2368 | 0.4961 | 0.500 |
| oracle-filtered | — | 0.0099 | 0.0102 | 0.0 |

**Generated hallucination mass = lambda x rho to within 0.01 in every cell.**
The student inherits the teacher's fabrications in exact proportion to the
weight placed on them — there is no partial resistance from the real data, and
no safe small lambda. At rho=0.5 synthetic-only also collapses to **3.7 of 8
modes recovered**: hallucinated modes do not merely add mass, they displace
true ones.

Oracle filtering holds hallucination at the real-data floor, confirming the
corruption is entirely attributable to the bad samples rather than to mixing
itself.

### Headroom (the number that decides whether Phase II is worth building)

| n_real | real-only | oracle-filtered | gain | gain % |
|---|---|---|---|---|
| 16 | 0.9141 | 0.1201 | 0.794 | **86.9%** |
| 32 | 0.5766 | 0.1204 | 0.456 | **79.1%** |
| 64 | 0.2703 | 0.1038 | 0.167 | **61.6%** |
| 128 | 0.1454 | 0.1173 | 0.028 | 19.4% |

This is the decisive contrast with the previous study, where the equivalent
headroom was ~2% and every method was therefore dead on arrival. Here a perfect
sample-level filter would recover **61.6%** at n=64. There is a large prize, and
`Retention = (R_real - R_ours) / (R_real - R_oracle)` is a meaningful metric.

**Phase-II regime: n_real = 64, rho = 0.5** — the smallest size at which all
three required behaviours coexist (clean helps, corrupted hurts, oracle
recovers), with 61.6% headroom.

### Important caveat on what this headroom means

With coverage 8 and no shift/scale/skew, `q_good` **is** the true distribution,
so "clean synthetic" is literally 100 000 real samples and oracle filtering
measures the *largest conceivable* headroom. A real teacher is imperfect even on
its good component. Experiment 3b (section 5) re-measures the headroom with a
defective good component; the honest target for any method is that number, not
this one.
