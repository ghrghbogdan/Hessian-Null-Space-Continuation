"""
Hessian Null Space Continuation (HNC) on a small RNN - 3-bit flip-flop task.

A compact, self-contained reproduction of Section 3 of
  Huang et al., "Traversing the solution space of neural networks with
  Hessian Null Space Continuation", arXiv:2609.38081 (2026).

What the script does
  1. Trains a 64-unit tanh RNN (the "anchor") and a few extra seeds on the
     3-bit flip-flop (3BFF) memory task.
  2. Builds the full Hessian of the function-matching loss at the anchor
     (which equals the Gauss-Newton matrix G = J^T J / N, see paper App. B)
     and plots its eigenvalue spectrum.
  3. Runs two HNC walks from the anchor:
       - undirected: a random direction inside the flat (null) subspace
       - CKA-steered: follow the gradient of (1 - CKA to the anchor),
         soft-projected onto the flat subspace: d = (I + G/mu)^-1 grad(phi)
     plus an ablation: the same steered walk WITHOUT the projection.
  4. Finds the stable fixed points of the anchor and of the walk endpoints.
  5. Saves figures and a results.json.

Linear-algebra dictionary (3Blue1Brown terms -> this code)
  - theta          : all 4,611 weights flattened into ONE vector.
  - J (Jacobian)   : matrix telling how every output changes when theta moves.
  - G = J^T J / N  : the Hessian of the function-matching loss at the anchor.
                     Its eigenvectors are directions in weight space, its
                     eigenvalues say how much the outputs change along them.
  - null space     : eigenvectors with eigenvalue ~ 0 -> moving the weights
                     there leaves the outputs (almost) unchanged.
  - projection     : keep only the part of a vector that lies in the null space.

Run:  python hnc_rnn.py            (full run, ~30-60 min on a laptop CPU)
      python hnc_rnn.py --quick    (smoke test, a few minutes)
"""

import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.func import jvp, vjp, vmap

torch.set_default_dtype(torch.float64)   # small model -> use double precision

# --------------------------------------------------------------------------
# 1. The task: 3-bit flip-flop
# --------------------------------------------------------------------------
N_BITS, N_HID, T = 3, 64, 100


def make_batch(n_trials, p_flip=0.3, T=T, gen=None, magnitude=1.0):
    """Inputs: on each channel, with prob p_flip a pulse of +1 or -1, else 0.
    Target: the last nonzero input on that channel (the 'remembered' bit).
    A pulse is forced at t=0 so the target is always defined."""
    pulse = torch.rand(n_trials, T, N_BITS, generator=gen) < p_flip
    pulse[:, 0, :] = True
    sign = torch.where(torch.rand(n_trials, T, N_BITS, generator=gen) < 0.5, -1.0, 1.0)
    u = pulse * sign
    y = torch.zeros_like(u)
    last = torch.zeros(n_trials, N_BITS)
    for t in range(T):
        last = torch.where(u[:, t] != 0, u[:, t], last)
        y[:, t] = last
    return u * magnitude, y


# --------------------------------------------------------------------------
# 2. The model: vanilla tanh RNN with ALL weights in one flat vector theta
#    h_t = tanh(W_ih u_t + b_ih + W_hh h_{t-1} + b_hh),  y_t = W_out h_t + b_out
# --------------------------------------------------------------------------
SHAPES = [("W_ih", (N_HID, N_BITS)), ("b_ih", (N_HID,)),
          ("W_hh", (N_HID, N_HID)), ("b_hh", (N_HID,)),
          ("W_out", (N_BITS, N_HID)), ("b_out", (N_BITS,))]
SIZES = [math.prod(s) for _, s in SHAPES]
P = sum(SIZES)                                   # = 4611, same as the paper


def unpack(theta):
    out, i = {}, 0
    for (name, shape), n in zip(SHAPES, SIZES):
        out[name] = theta[i:i + n].view(shape)
        i += n
    return out


def init_theta(seed):
    g = torch.Generator().manual_seed(seed)
    b_ih = 1 / math.sqrt(N_BITS)
    b_out = 1 / math.sqrt(N_HID)
    W_ih = (torch.rand(N_HID, N_BITS, generator=g) * 2 - 1) * b_ih   # Kaiming-uniform-like
    W_hh = torch.linalg.qr(torch.randn(N_HID, N_HID, generator=g))[0]  # orthogonal
    W_out = (torch.rand(N_BITS, N_HID, generator=g) * 2 - 1) * b_out
    z = lambda n: torch.zeros(n)
    return torch.cat([W_ih.flatten(), z(N_HID), W_hh.flatten(), z(N_HID),
                      W_out.flatten(), z(N_BITS)])


def run_rnn(theta, u):
    """Returns hidden states (B,T,H) and outputs (B,T,3)."""
    p = unpack(theta)
    B = u.shape[0]
    h = torch.zeros(B, N_HID, dtype=theta.dtype)
    hs = []
    inp = u @ p["W_ih"].T + p["b_ih"] + p["b_hh"]
    for t in range(u.shape[1]):
        h = torch.tanh(inp[:, t] + h @ p["W_hh"].T)
        hs.append(h)
    H = torch.stack(hs, 1)
    return H, H @ p["W_out"].T + p["b_out"]


def task_mse(theta, u, y):
    return ((run_rnn(theta, u)[1] - y) ** 2).mean()


def bit_accuracy(theta, u, y):
    out = run_rnn(theta, u)[1]
    return (torch.sign(out) == y).double().mean().item()


def train_rnn(seed, steps, log_every=500, target=5e-5):
    """Adam, lr 1e-3, grad clip 1.0, batch 256 (paper App. F.1).
    Training uses PyTorch's fused nn.RNN (same equations, much faster than the
    Python loop); the weights are then copied into the flat vector theta."""
    torch.manual_seed(seed)
    p = unpack(init_theta(seed))
    rnn = torch.nn.RNN(N_BITS, N_HID, nonlinearity="tanh", batch_first=True)
    lin = torch.nn.Linear(N_HID, N_BITS)
    with torch.no_grad():
        rnn.weight_ih_l0.copy_(p["W_ih"]); rnn.bias_ih_l0.copy_(p["b_ih"])
        rnn.weight_hh_l0.copy_(p["W_hh"]); rnn.bias_hh_l0.copy_(p["b_hh"])
        lin.weight.copy_(p["W_out"]); lin.bias.copy_(p["b_out"])
    params = list(rnn.parameters()) + list(lin.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    gen = torch.Generator().manual_seed(1000 + seed)
    below = 0
    for s in range(steps):
        u, y = make_batch(256, gen=gen)
        loss = ((lin(rnn(u)[0]) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        below = below + 1 if loss.item() < target else 0
        if s % log_every == 0:
            print(f"  seed {seed} step {s:5d} loss {loss.item():.2e}", flush=True)
        if below >= 2:
            print(f"  seed {seed} reached target at step {s}", flush=True)
            break
    with torch.no_grad():
        return torch.cat([rnn.weight_ih_l0.flatten(), rnn.bias_ih_l0,
                          rnn.weight_hh_l0.flatten(), rnn.bias_hh_l0,
                          lin.weight.flatten(), lin.bias])


# --------------------------------------------------------------------------
# 3. Function-matching loss and its curvature (Gauss-Newton = Hessian at anchor)
#    L(theta) = 1/2 * mean_{trials,time} || f_theta(x) - f_anchor(x) ||^2
# --------------------------------------------------------------------------
class FunctionMatch:
    def __init__(self, theta0, u_probe):
        self.u = u_probe
        with torch.no_grad():
            self.H0, self.y0 = run_rnn(theta0, u_probe)  # anchor's outputs = targets
        self.N = u_probe.shape[0] * u_probe.shape[1]

    def f(self, theta):
        return run_rnn(theta, self.u)[1]

    def loss(self, theta):
        return 0.5 * ((self.f(theta) - self.y0) ** 2).sum() / self.N

    def grad(self, theta):
        th = theta.detach().requires_grad_(True)
        L = self.loss(th)
        (g,) = torch.autograd.grad(L, th)
        return g, L.item()

    def dense_G(self, theta, chunk=128):
        """Full Jacobian J (outputs x P) by forward-mode AD, then G = J^T J / N."""
        jcol = lambda v: jvp(self.f, (theta,), (v,))[1].reshape(-1)
        cols = []
        for i in range(0, P, chunk):               # J v for every unit vector v
            E = torch.eye(P, dtype=theta.dtype)[i:i + chunk]
            cols.append(vmap(jcol)(E))
        Jt = torch.cat(cols)                       # = J^T, shape (P, outputs)
        return (Jt @ Jt.T) / self.N

    def gn_operator(self, theta):
        """Matrix-free v -> G v  (one JVP then one VJP), never forms G."""
        _, vjp_fn = vjp(self.f, theta)

        def Gv(v):
            _, Jv = jvp(self.f, (theta,), (v,))
            return vjp_fn(Jv)[0] / self.N
        return Gv


def spectrum(G):
    lam, V = torch.linalg.eigh(G)          # ascending, all >= 0 (up to round-off)
    return lam.clamp_min(0), V


# --------------------------------------------------------------------------
# 4. Representational similarity: linear CKA (Kornblith et al., 2019)
# --------------------------------------------------------------------------
def linear_cka(X, Y):
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    num = (Y.T @ X).pow(2).sum()
    return num / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt())


def cka_to_anchor(theta, fm):
    H = run_rnn(theta, fm.u)[0].reshape(-1, N_HID)
    return linear_cka(fm.H0.reshape(-1, N_HID), H)


# --------------------------------------------------------------------------
# 5. HNC walks (paper Alg. 1-3)
# --------------------------------------------------------------------------
def conjugate_gradient(Av, b, iters):
    """Solve A x = b for symmetric positive-definite A, starting at x = 0."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = r @ r
    for _ in range(iters):
        Ap = Av(p)
        a = rs / (p @ Ap)
        x += a * p
        r -= a * Ap
        rs_new = r @ r
        if rs_new.sqrt() < 1e-8 * b.norm():
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


def restore(theta, fm, alpha, m):
    """m gradient-descent steps on the function-matching loss.
    Backtracking: if a step would INCREASE the loss (the curvature here is
    larger than at the anchor, so alpha is too big), halve the step size."""
    for _ in range(m):
        g, L = fm.grad(theta)
        a = alpha
        while True:
            cand = theta - a * g
            with torch.no_grad():
                if fm.loss(cand).item() <= L or a < alpha * 1e-4:
                    break
            a /= 2
        theta = cand
    return theta


def hnc_walk(theta0, fm, check, mode, n_steps, cfg, lam1, log=print):
    """
    mode: 'undirected' | 'cka' | 'cka_noproj'
    check = (u, y): fixed batch whose task MSE decides accept / reject.
    Returns a list of per-step records and the trajectory checkpoints.
    """
    u_chk, y_chk = check
    alpha = 1.0 / lam1                  # GD on a quadratic with top curvature lam1 is stable
    theta = theta0.clone()
    norm0 = theta0.norm().item()
    gen = torch.Generator().manual_seed(cfg["walk_seed"])
    rec, ckpts = [], {0: theta.clone()}

    if mode == "undirected":
        eta, eta_min, eta_max, grow = 1.0, 1e-4, 4.0, 1.1
        rel_thr = cfg["mu_rel_undirected"]
        heading = None
        accepted_since_relin, n_relin = 0, 0

        def relinearize(th, heading):
            # float32 eigendecomposition: several times faster, precise enough
            # for a 1e-3 relative threshold
            lam, V = spectrum(fm.dense_G(th).float())
            lam, V = lam.double(), V.double()
            V0 = V[:, lam < rel_thr * lam[-1]]          # flat eigenvectors
            if heading is None:                         # random direction in V0
                heading = V0 @ torch.randn(V0.shape[1], generator=gen)
            heading = V0 @ (V0.T @ heading)             # re-project on the new V0
            return V0, heading / heading.norm()
        V0, heading = relinearize(theta, heading)
    else:
        eta, eta_min, eta_max, grow = cfg["eta_steered"], 5e-4, cfg["eta_steered"], 1.0
        mu = cfg["mu_rel_steered"] * lam1

    for step in range(1, n_steps + 1):
        t0 = time.time()
        # ---- (1) choose a direction inside the flat subspace --------------
        if mode == "undirected":
            d = heading
        else:
            th = theta.detach().requires_grad_(True)
            phi = 1.0 - cka_to_anchor(th, fm)            # steering objective
            (g,) = torch.autograd.grad(phi, th)
            if step == 1:                                # grad(phi)=0 at the anchor
                g = torch.randn(P, generator=gen)
            if mode == "cka":
                Gv = fm.gn_operator(theta)
                d = conjugate_gradient(lambda v: v + Gv(v) / mu, g, cfg["cg_iters"])
            else:                                        # ablation: no projection
                d = g
            d = d / d.norm()
        # ---- (2) flat step + (3) restore the function --------------------
        cand = restore(theta + eta * d, fm, alpha, cfg["restore_steps"])
        with torch.no_grad():
            mse = task_mse(cand, u_chk, y_chk).item()
        ok = mse <= cfg["loss_ceiling"] or mode == "cka_noproj"
        if ok:
            theta = cand
            eta = min(eta * grow, eta_max)
        else:
            eta = max(eta / 2, eta_min)
        if mode == "undirected":
            if ok:
                accepted_since_relin += 1
            if (not ok or accepted_since_relin >= cfg["relin_every"]) and n_relin < cfg["max_relin"]:
                V0, heading = relinearize(theta, heading)
                accepted_since_relin, n_relin = 0, n_relin + 1
        with torch.no_grad():
            r = dict(step=step, accepted=ok, eta=eta,
                     task_mse=task_mse(theta, u_chk, y_chk).item(),
                     func_loss=fm.loss(theta).item(),
                     cka=cka_to_anchor(theta, fm).item(),
                     rel_dist=((theta - theta0).norm() / norm0).item())
        rec.append(r)
        if step % cfg["ckpt_every"] == 0 or step == n_steps:
            ckpts[step] = theta.clone()
        if step % 25 == 0 or step == 1:
            log(f"  [{mode}] step {step:4d}  mse {r['task_mse']:.2e}  "
                f"1-CKA {1 - r['cka']:.3f}  |dθ|/|θ0| {r['rel_dist']:.3f}  "
                f"eta {eta:.3g}  ({time.time() - t0:.2f}s/step)")
        if mode == "cka_noproj" and r["task_mse"] > 1.0:
            log("  [cka_noproj] function broke, stopping")
            break
    return rec, ckpts


# --------------------------------------------------------------------------
# 6. Fixed points of the input-free dynamics  h -> tanh(W_hh h + b)
# --------------------------------------------------------------------------
def find_fixed_points(theta, H_samples, n_init=512, iters=3000, tol=1e-10, seed=0):
    p = unpack(theta)
    W, b = p["W_hh"], p["b_ih"] + p["b_hh"]
    F = lambda h: torch.tanh(h @ W.T + b)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, H_samples.shape[0], (n_init,), generator=g)
    h = (H_samples[idx] + 0.01 * torch.randn(n_init, N_HID, generator=g)).requires_grad_(True)
    opt = torch.optim.Adam([h], lr=1e-2)
    for i in range(iters):
        q = 0.5 * ((F(h) - h) ** 2).sum(1)
        opt.zero_grad()
        q.sum().backward()
        opt.step()
        if i == iters // 2:
            for gp in opt.param_groups:
                gp["lr"] = 1e-3
    h = h.detach()
    q = 0.5 * ((F(h) - h) ** 2).sum(1)
    h = h[q < tol]
    uniq = []
    for x in h:                                   # deduplicate
        if all((x - y).norm() > 1e-3 for y in uniq):
            uniq.append(x)
    stable = []
    for x in uniq:                                # Jacobian of the map at x
        Jx = (1 - torch.tanh(x @ W.T + b) ** 2)[:, None] * W
        if torch.linalg.eigvals(Jx).abs().max() < 1.0:
            stable.append(x)
    return (torch.stack(stable) if stable else torch.zeros(0, N_HID)), len(uniq)


# --------------------------------------------------------------------------
# 7. Main experiment
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    q = args.quick
    cfg = dict(
        train_steps=800 if q else 15000,
        n_seeds=2 if q else 4,                 # anchor + extra seeds (baseline)
        probe_trials=16 if q else 32,
        walk_steps_undirected=40 if q else 400,
        walk_steps_cka=30 if q else 300,
        walk_steps_noproj=20 if q else 100,
        mu_rel_undirected=1e-3, mu_rel_steered=1e-7,
        eta_steered=0.03, restore_steps=12, loss_ceiling=1e-2,
        relin_every=50, max_relin=10, cg_iters=20 if q else 60,
        ckpt_every=10 if q else 50, walk_seed=0,
    )
    json.dump(cfg, open(f"{args.out}/config.json", "w"), indent=2)
    log_f = open(f"{args.out}/log.txt", "w")

    def log(s):
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    results = {"P": P}

    # ---- train anchor + seeds -------------------------------------------
    log(f"Training {cfg['n_seeds']} RNNs ({P} parameters each)")
    thetas = [train_rnn(s, cfg["train_steps"]) for s in range(cfg["n_seeds"])]
    theta0 = thetas[0]
    u_test, y_test = make_batch(512, gen=torch.Generator().manual_seed(7))
    results["seed_accuracy"] = [bit_accuracy(t, u_test, y_test) for t in thetas]
    results["seed_mse"] = [task_mse(t, u_test, y_test).item() for t in thetas]
    log(f"bit accuracy per seed: {results['seed_accuracy']}")

    u_probe, _ = make_batch(cfg["probe_trials"], gen=torch.Generator().manual_seed(11))
    check = make_batch(128, gen=torch.Generator().manual_seed(13))
    fm = FunctionMatch(theta0, u_probe)
    with torch.no_grad():
        results["seed_cka_to_anchor"] = [cka_to_anchor(t, fm).item() for t in thetas[1:]]
        results["seed_rel_dist"] = [((t - theta0).norm() / theta0.norm()).item() for t in thetas[1:]]
    log(f"CKA anchor vs other seeds: {results['seed_cka_to_anchor']}")

    # ---- Hessian spectrum at the anchor ---------------------------------
    t0 = time.time()
    G0 = fm.dense_G(theta0)
    lam, _ = spectrum(G0)
    lam = lam.flip(0)                                       # descending
    lam1 = lam[0].item()
    pr = (lam.sum() ** 2 / (lam ** 2).sum()).item()         # participation ratio
    mus = np.logspace(-10, 0, 41)
    null_frac = [(lam < m * lam1).double().mean().item() for m in mus]
    log(f"Hessian: lambda_max {lam1:.3g}, participation ratio {pr:.1f} of {P} "
        f"({time.time() - t0:.0f}s)")
    results.update(lambda_max=lam1, participation_ratio=pr,
                   null_dim={f"{m:g}": int((lam < m * lam1).sum()) for m in [1e-7, 1e-5, 1e-3]})
    np.save(f"{args.out}/eigenvalues.npy", lam.numpy())

    # ---- HNC walks ------------------------------------------------------
    walks, ckpts = {}, {}
    for mode, n in [("undirected", cfg["walk_steps_undirected"]),
                    ("cka", cfg["walk_steps_cka"]),
                    ("cka_noproj", cfg["walk_steps_noproj"])]:
        log(f"HNC walk: {mode}")
        t0 = time.time()
        walks[mode], ckpts[mode] = hnc_walk(theta0, fm, check, mode, n, cfg, lam1, log)
        log(f"  done in {time.time() - t0:.0f}s")
    json.dump(walks, open(f"{args.out}/walks.json", "w"))

    # ---- endpoints: held-out function preservation + fixed points -------
    ends = {"anchor": theta0,
            "undirected": ckpts["undirected"][max(ckpts["undirected"])],
            "cka": ckpts["cka"][max(ckpts["cka"])]}
    u_ho, _ = make_batch(256, gen=torch.Generator().manual_seed(17))
    with torch.no_grad():
        y_anchor_ho = run_rnn(theta0, u_ho)[1]
    results["endpoints"] = {}
    fps = {}
    for name, th in ends.items():
        with torch.no_grad():
            out = run_rnn(th, u_ho)[1]
            H = run_rnn(th, u_probe)[0].reshape(-1, N_HID)
        fp, n_all = find_fixed_points(th, H, n_init=128 if q else 512, iters=800 if q else 3000)
        fps[name] = fp
        results["endpoints"][name] = dict(
            bit_accuracy=bit_accuracy(th, u_test, y_test),
            task_mse=task_mse(th, u_test, y_test).item(),
            sign_match_heldout=(torch.sign(out) == torch.sign(y_anchor_ho)).double().mean().item(),
            cka_to_anchor=cka_to_anchor(th, fm).item(),
            rel_dist=((th - theta0).norm() / theta0.norm()).item(),
            n_stable_fixed_points=int(fp.shape[0]),
            n_fixed_points_all=n_all)
        log(f"{name:11s}: {results['endpoints'][name]}")

    # out-of-distribution probe: weaker / stronger pulses (paper App. F.8)
    results["ood_pulse_magnitude"] = {}
    for mag in [0.5, 0.75, 1.0, 1.5, 2.0]:
        u_m, y_m = make_batch(256, gen=torch.Generator().manual_seed(19), magnitude=mag)
        y_m = torch.sign(y_m)
        results["ood_pulse_magnitude"][str(mag)] = {
            n: bit_accuracy(th, u_m, y_m) for n, th in ends.items()}
    log(f"OOD pulse magnitude: {results['ood_pulse_magnitude']}")
    json.dump(results, open(f"{args.out}/results.json", "w"), indent=2)

    # ---- figures --------------------------------------------------------
    make_figures(args.out, lam.numpy(), mus, null_frac, walks, results, ends, fps, u_probe)
    log("done")


# --------------------------------------------------------------------------
# 8. Figures
# --------------------------------------------------------------------------
COL = {"undirected": "#8e5cc2", "cka": "#1f4e9c", "cka_noproj": "#d0703c", "seeds": "#888888"}
LAB = {"undirected": "undirected", "cka": "CKA-steered",
       "cka_noproj": "CKA-steered, no projection (ablation)"}


def make_figures(out, lam, mus, null_frac, walks, results, ends, fps, u_probe):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # Fig 1: Hessian spectrum
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].semilogy(np.arange(1, len(lam) + 1), np.maximum(lam / lam[0], 1e-18), color="#1f4e9c")
    for m in [1e-3, 1e-7]:
        ax[0].axhline(m, ls=":", color="gray", lw=1)
        ax[0].text(len(lam) * 0.02, m * 1.6, f"threshold {m:g}", color="gray", fontsize=8)
    ax[0].set(xlabel="eigenvalue index (sorted)", ylabel="λ_i / λ_max",
              title="Hessian spectrum at the anchor")
    ax[1].semilogx(mus, null_frac, color="#1f4e9c")
    ax[1].set(xlabel="relative flatness threshold μ_rel", ylabel="null fraction",
              title=f"Fraction of flat directions (P = {len(lam)})", ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(f"{out}/fig1_hessian_spectrum.png", dpi=160)
    plt.close(fig)

    # Fig 2: walks
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for m, rec in walks.items():
        s = [r["step"] for r in rec]
        ax[0].semilogy(s, [r["task_mse"] for r in rec], color=COL[m], label=LAB[m])
        ax[1].plot([r["rel_dist"] for r in rec], [1 - r["cka"] for r in rec], color=COL[m])
    ax[0].axhline(1e-2, ls=":", color="gray", lw=1)
    ax[0].text(2, 1.3e-2, "loss ceiling", color="gray", fontsize=8)
    ax[0].set(xlabel="walk step", ylabel="task MSE", title="Behaviour stays the same")
    ax[0].legend(fontsize=8, frameon=False)
    sc = results["seed_cka_to_anchor"]
    sd = results["seed_rel_dist"]
    ax[1].scatter(sd, 1 - np.array(sc), color=COL["seeds"], zorder=3, s=25,
                  label="independently trained seeds")
    ax[1].set(xlabel="‖Δθ‖ / ‖θ₀‖  (distance in weight space)",
              ylabel="1 − CKA to anchor", title="Inside changes")
    ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig2_hnc_walks.png", dpi=160)
    plt.close(fig)

    # Fig 3: hidden-state trajectories + stable fixed points (top-3 PCs)
    names = ["anchor", "undirected", "cka"]
    titles = {"anchor": "anchor", "undirected": "undirected endpoint", "cka": "CKA-steered endpoint"}
    fig = plt.figure(figsize=(11, 3.8))
    with torch.no_grad():
        u8 = u_probe[:8]
        for k, n in enumerate(names):
            H, _ = run_rnn(ends[n], u8)
            Hf = H.reshape(-1, N_HID)
            mean = Hf.mean(0)
            _, _, Vt = torch.linalg.svd(Hf - mean, full_matrices=False)
            pc = Vt[:3].T
            Z = ((H - mean) @ pc).numpy()
            # colour by remembered 3-bit state (8 colours)
            _, y8 = None, None
            state = torch.zeros(u8.shape[0], u8.shape[1], dtype=torch.long)
            last = torch.ones(u8.shape[0], N_BITS)
            for t in range(u8.shape[1]):
                last = torch.where(u8[:, t] != 0, u8[:, t], last)
                state[:, t] = ((last > 0).long() * torch.tensor([4, 2, 1])).sum(1)
            ax = fig.add_subplot(1, 3, k + 1, projection="3d")
            cmap = plt.get_cmap("tab10")
            for i in range(Z.shape[0]):
                for t in range(1, Z.shape[1]):
                    ax.plot(Z[i, t - 1:t + 1, 0], Z[i, t - 1:t + 1, 1], Z[i, t - 1:t + 1, 2],
                            color=cmap(state[i, t].item()), lw=0.6, alpha=0.7)
            fp = fps[n]
            if fp.shape[0]:
                F = ((fp - mean) @ pc).numpy()
                ax.scatter(F[:, 0], F[:, 1], F[:, 2], marker="D", color="k", s=30, depthshade=False)
            r = results["endpoints"][n]
            ax.set_title(f"{titles[n]}\n{r['n_stable_fixed_points']} stable fixed points, "
                         f"CKA {r['cka_to_anchor']:.2f}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.tight_layout()
    fig.savefig(f"{out}/fig3_state_space.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()