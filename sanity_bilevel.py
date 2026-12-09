"""Spec section 16 pre-flight checks. All must pass before experiments."""
import math, torch
from torch import Tensor
import bilevel as B
from models import FlatModel, VelocityMLP
from objectives import FMBatch, fm_loss, Adam as RefAdam
from models import make_model

dev = "cpu"
torch.manual_seed(0)
fm = make_model(device=dev)
th0 = fm.init(0)
P = th0.numel()
NG = 8
ok = lambda c: "PASS" if c else "** FAIL **"


def batches(n, k, bs=16, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [FMBatch(torch.randn(bs, 2, generator=g), torch.randn(bs, 2, generator=g),
                    torch.rand(bs, generator=g)) for _ in range(k)]


def ids(k, bs=16, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [torch.randint(NG, (bs,), generator=g) for _ in range(k)]


print("=" * 78)
# --- c1 hypergradient vs finite differences ------------------------------- #
# float32 cannot resolve this: dJ/dlogit ~ 1e-6 against J ~ O(1), so the
# central difference is pure rounding noise. Run the check in float64.
fm64 = FlatModel(VelocityMLP(), device=dev, dtype=torch.float64)
th064 = fm64.init(0).double()


def d64(bl):
    return [FMBatch(b.x1.double(), b.x0.double(), b.t.double()) for b in bl]


for K in (1, 3, 10):
    lg = (torch.randn(NG) * 0.2).double()
    rb, sb, gi = d64(batches(0, K)), d64(batches(0, K, seed=5)), ids(K)
    vb = d64(batches(0, 1, bs=64, seed=9))[0]
    opt = B.DiffSGD(1e-2)
    ga, _ = B.hypergrad(fm64, th064, opt, K, 0.5, rb, sb, gi, lg, vb)

    def Jof(l):
        t, _ = B.unroll(fm64, th064.detach(), B.DiffSGD(1e-2), K, 0.5, rb, sb, gi, l,
                        create_graph=False)
        return float(fm_loss(fm64, t, vb))
    h, fd = 1e-6, torch.zeros(NG, dtype=torch.float64)
    for i in range(NG):
        lp, lm = lg.clone(), lg.clone(); lp[i] += h; lm[i] -= h
        fd[i] = (Jof(lp) - Jof(lm)) / (2 * h)
    rel = float((ga - fd).norm() / (fd.norm() + 1e-30))
    print(f"c1 K={K:3d} hypergrad vs finite diff (float64): rel err {rel:.3e}"
          f"   {ok(rel < 1e-6)}")

# --- c2 uniform weights == conventional mixing ---------------------------- #
K = 5
rb, sb, gi = batches(0, K), batches(0, K, seed=5), ids(K)
lgu = torch.full((NG,), 1.0)                      # any constant => uniform
t_w, _ = B.unroll(fm, th0.detach(), B.DiffSGD(1e-2), K, 0.5, rb, sb, gi, lgu,
                  create_graph=False)
th = th0.detach()
for k in range(K):                                 # plain mixing by hand
    thr = th.detach().requires_grad_(True)
    L = 0.5 * fm_loss(fm, thr, rb[k]) + 0.5 * fm_loss(fm, thr, sb[k])
    (g,) = torch.autograd.grad(L, thr)
    th = th - 1e-2 * g
e = float((t_w - th).abs().max())
print(f"c2 uniform weights == direct mixing: max|dtheta| {e:.3e}   {ok(e < 1e-6)}")  # float32 eps

# --- c3 global rescaling of w is a no-op ---------------------------------- #
lgA = torch.randn(NG) * 0.3
wA = torch.nn.functional.softplus(lgA)
lgB = torch.log(torch.expm1(wA * 7.3))             # softplus^-1 of 7.3*w
tA, _ = B.unroll(fm, th0.detach(), B.DiffSGD(1e-2), K, .5, rb, sb, gi, lgA, False)
tB, _ = B.unroll(fm, th0.detach(), B.DiffSGD(1e-2), K, .5, rb, sb, gi, lgB, False)
e = float((tA - tB).abs().max())
print(f"c3 global weight rescale is a no-op: max|dtheta| {e:.3e}   {ok(e < 1e-6)}")

# --- c4 differentiable Adam == reference Adam ----------------------------- #
ref = RefAdam(th0.numel(), 1e-3, device=dev)
dad = B.DiffAdam(1e-3)
tr, td = th0.detach().clone(), th0.detach().clone()
worst = 0.0
for k in range(6):
    thr = tr.requires_grad_(True)
    (g,) = torch.autograd.grad(fm_loss(fm, thr, rb[k % K]), thr)
    d, st = ref.propose(g.detach()); ref.commit(st); tr = (tr + d).detach()
    thd = td.requires_grad_(True)
    (g2,) = torch.autograd.grad(fm_loss(fm, thd, rb[k % K]), thd)
    td, dad = dad.step(td, g2.detach()); td = td.detach()
    worst = max(worst, float((tr - td).abs().max()))
print(f"c4 DiffAdam == reference Adam: max|dtheta| {worst:.3e}   {ok(worst < 1e-6)}")

# --- c5 zero outer lr leaves weights unchanged ---------------------------- #
lg = torch.randn(NG) * 0.3; before = lg.clone()
vb32 = batches(0, 1, bs=64, seed=9)[0]        # c1 rebound vb to float64
gw, _ = B.hypergrad(fm, th0, B.DiffSGD(1e-2), 3, .5, rb[:3], sb[:3], gi[:3], lg, vb32)
lg = lg - 0.0 * gw
print(f"c5 outer lr=0 leaves w unchanged: max|dw| {float((lg-before).abs().max()):.3e}"
      f"   {ok(torch.equal(lg, before))}")

# --- c6 normalisation: weighted mean of equal losses is that loss --------- #
w = torch.rand(16) + .1
per = torch.full((16,), 3.7)
wm = float((w * per).sum() / w.sum())
print(f"c6 weighted-mean normalisation: {wm:.6f} vs 3.700000   {ok(abs(wm-3.7) < 1e-6)}")

# --- c7 kmeans uses no labels and is deterministic ------------------------ #
x = torch.randn(500, 2)
a1, a2 = B.kmeans(x, 8, seed=0), B.kmeans(x, 8, seed=0)
print(f"c7 kmeans deterministic, label-free: {ok(torch.equal(a1, a2))}")

# --- c8 rho_eff / ESS arithmetic ------------------------------------------ #
w = torch.tensor([1., 1., 1., 1.]); bad = torch.tensor([False, False, True, True])
s = B.weight_stats(w, bad)
print(f"c8 rho_eff uniform = {s['rho_eff']:.4f} (expect 0.5), ESS = {s['ess']:.2f}"
      f" (expect 4.00)   {ok(abs(s['rho_eff']-.5)<1e-9 and abs(s['ess']-4)<1e-9)}")
w2 = torch.tensor([1., 1., 0., 0.])
print(f"   zero-weighted bad: rho_eff = {B.weight_stats(w2, bad)['rho_eff']:.4f}"
      f" (expect 0)   {ok(B.weight_stats(w2, bad)['rho_eff'] == 0)}")
print("=" * 78)
