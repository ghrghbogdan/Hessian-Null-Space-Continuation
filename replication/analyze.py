"""Analyse the replicated Fig. 2 walks and compare them with the authors' own walks.

    uv run python replication/analyze.py                      # our runs/fig2 vs the paper's walks
    uv run python replication/analyze.py --runs runs/quick    # the smoke test
    uv run python replication/analyze.py --retrained runs/anchors   # also our retrained anchors

For every walk (ours in --runs, the paper's in external/hnc-authors/data/fig2/walks) it measures
the endpoint: function preservation, task accuracy, CKA to the anchor, distance in weight space
and the number of stable fixed points. It also measures the Hessian spectrum of the anchors and
how much independently trained networks differ from each other. Output in --out:

    endpoints.csv        one row per walk
    summary.md           table per arm, ours next to the paper's
    anchors.md           Hessian spectrum of each anchor (lambda_max, participation ratio, ...)
    fig_loss.png         preserved loss along the walks
    fig_cka_distance.png CKA distance vs weight distance along the walks, with trained seeds
    fig_fixed_points.png stable fixed points at the walk endpoints
    fig_spectrum.png     Hessian spectra of the anchors
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / 'external' / 'hnc-authors'
sys.path.insert(0, str(AUTHORS))
try:
    from hnc.tasks import flipflop as F
    from hnc.metrics import linear_cka
except ImportError:
    sys.exit("The authors' code is missing: run 'bash replication/setup.sh' first.")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

TAG = re.compile(r'^a(\d+)_(undirected|flattest|cka|dsa)(?:_k(\d+))?$')
ARMS = ['undirected', 'flattest', 'cka', 'dsa']
ARM_NAME = {'undirected': 'undirected', 'flattest': 'flattest direction',
            'cka': 'CKA-steered', 'dsa': 'DSA-steered'}
COLOR = {'undirected': '#8e5cc2', 'flattest': '#c27bb0', 'cka': '#1f4e9c', 'dsa': '#2a9d8f'}

# Same data as the paper's Fig. 2 notebook: the batch the steered walks preserve, and its
# first 32 trials as the probe on which CKA is measured. Plus held-out trials never used.
X, Y = (t.double() for t in F.make_data(trials=128, time=50))
PROBE = X[:32]
XH, YH = (t.double() for t in F.make_data(seed=2026, trials=256, time=100))


def hidden(theta, x=PROBE):
    with torch.no_grad():
        return F.forward(theta, x, hidden=True)[1].reshape(-1, F.N_HIDDEN)


def cka(a, b):
    return linear_cka(hidden(a), hidden(b)).item()


def n_stable_fixed_points(theta):
    return sum(stable for _, stable in F.fixed_points(theta))


def load_walks(folder, anchors=None):
    walks = {}
    if folder and Path(folder).is_dir():
        for p in sorted(Path(folder).glob('*.pt')):
            m = TAG.match(p.stem)
            if m and (anchors is None or int(m.group(1)) in anchors):
                walks[p.stem] = torch.load(p, weights_only=False, map_location='cpu')
    return walks


def endpoint(tag, w):
    a, arm, k = TAG.match(tag).groups()
    # the paper's walk files keep only the snapshots; the last one is always the endpoint
    th0, th = w['theta0'].double(), w['snapshots'][-1].double()
    with torch.no_grad():
        out0, out = F.forward(th0, X), F.forward(th, X)
        oh0, oh = F.forward(th0, XH), F.forward(th, XH)
    return dict(
        tag=tag, anchor=int(a), arm=arm, replicate='' if k is None else int(k),
        steps=len(w['loss']) - 1, stop_reason=w.get('stop_reason', ''),
        function_loss=((out - out0) ** 2).mean().item(),
        task_mse=((out - Y) ** 2).mean().item(),
        bit_accuracy=(torch.sign(out) == torch.sign(Y)).double().mean().item(),
        heldout_match=(torch.sign(oh) == torch.sign(oh0)).double().mean().item(),
        heldout_accuracy=(torch.sign(oh) == torch.sign(YH)).double().mean().item(),
        cka_to_anchor=cka(th0, th),
        weight_distance=((th - th0).norm() / th0.norm()).item(),
        stable_fixed_points=n_stable_fixed_points(th),
    )


def trajectory(w):
    """Weight distance and CKA distance to the anchor at every saved step of a walk."""
    th0 = w['theta0'].double()
    dist, cdist = [], []
    for s in w['snapshots']:
        s = s.double()
        dist.append(((s - th0).norm() / th0.norm()).item())
        cdist.append(1 - cka(th0, s))
    return dist, cdist


def spectrum(theta, chunk=64):
    """Eigenvalues (descending) of the Hessian of the function-matching loss at the anchor,
    L = mean (f - f0)^2 on the 128-trial batch, where it equals 2 J^T J / N."""
    f = lambda th: F.forward(th, X).reshape(-1)
    column = lambda v: torch.func.jvp(f, (theta,), (v,))[1]
    P = theta.numel()
    I = torch.eye(P)
    Jt = torch.cat([torch.func.vmap(column)(I[i:i + chunk]) for i in range(0, P, chunk)])
    H = 2 * (Jt @ Jt.T) / Jt.shape[1]
    del Jt
    return torch.linalg.eigvalsh(H).flip(0).clamp_min(0)


def spectrum_stats(lam):
    return dict(lambda_max=lam[0].item(),
                participation_ratio=(lam.sum() ** 2 / (lam ** 2).sum()).item(),
                null_frac_1e3=(lam < 1e-3 * lam[0]).double().mean().item(),
                null_frac_1e7=(lam < 1e-7 * lam[0]).double().mean().item())


def load_retrained(path):
    sd = torch.load(path, map_location='cpu')
    return torch.cat([sd[name].reshape(-1) for name, _ in F.SHAPES]).double()


def mean_sd(v):
    v = np.asarray(v, float)
    return f'{v.mean():.3g} ± {v.std():.2g}' if len(v) > 1 else f'{v.mean():.3g}'


def summary_table(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['arm'], r['source'])].append(r)
    lines = ['| Arm | Source | Walks | Steps | Held-out prediction match | CKA to anchor '
             '| Weight distance | Stable fixed points (median, range) |',
             '|---|---|---|---|---|---|---|---|']
    for arm in ARMS:
        for source in ['ours', 'paper']:
            g = groups.get((arm, source))
            if not g:
                continue
            fps = [r['stable_fixed_points'] for r in g]
            lines.append(
                f"| {ARM_NAME[arm]} | {source} | {len(g)} | {int(np.median([r['steps'] for r in g]))} "
                f"| {mean_sd([100 * r['heldout_match'] for r in g])} % "
                f"| {mean_sd([r['cka_to_anchor'] for r in g])} "
                f"| {mean_sd([r['weight_distance'] for r in g])} "
                f"| {int(np.median(fps))} ({min(fps)}–{max(fps)}) |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs/fig2', help='folder with our walks')
    ap.add_argument('--paper', default=str(AUTHORS / 'data' / 'fig2' / 'walks'),
                    help="folder with the authors' walks")
    ap.add_argument('--paper-anchors', default='same',
                    help="'same' (anchors we ran), 'all', or a list such as 0,1")
    ap.add_argument('--retrained', help='folder with retrained anchors (train_anchors.sh)')
    ap.add_argument('--skip-spectrum', action='store_true', help='skip the Hessian spectra (slowest part)')
    ap.add_argument('--out', default='results/replication')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ours = load_walks(ROOT / args.runs if not Path(args.runs).is_absolute() else args.runs)
    if args.paper_anchors == 'all' or (args.paper_anchors == 'same' and not ours):
        anchors = None
    elif args.paper_anchors == 'same':
        anchors = {TAG.match(t).group(1) for t in ours}
        anchors = {int(a) for a in anchors}
    else:
        anchors = {int(a) for a in args.paper_anchors.split(',')}
    paper = load_walks(args.paper, anchors)
    print(f'{len(ours)} of our walks, {len(paper)} of the paper\'s walks')
    if not ours and not paper:
        sys.exit('No walks found.')

    # ---- endpoints ----------------------------------------------------------------
    rows, traj = [], {}
    for source, walks in [('ours', ours), ('paper', paper)]:
        for tag, w in walks.items():
            r = endpoint(tag, w)
            r['source'] = source
            rows.append(r)
            traj[(source, tag)] = trajectory(w)
            print(f"  {source:5s} {tag:16s} steps {r['steps']:4d}  CKA {r['cka_to_anchor']:.3f}  "
                  f"dist {r['weight_distance']:.3f}  FPs {r['stable_fixed_points']}  "
                  f"match {100 * r['heldout_match']:.3f}%", flush=True)
    fields = ['source', 'tag', 'anchor', 'arm', 'replicate', 'steps', 'stop_reason', 'function_loss',
              'task_mse', 'bit_accuracy', 'heldout_match', 'heldout_accuracy', 'cka_to_anchor',
              'weight_distance', 'stable_fixed_points']
    with open(out / 'endpoints.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    # ---- independently trained networks (seeds 5-14, as in the paper's notebook) -------
    trained = {s: F.load_anchor(s) for s in range(5, 15)}
    pairs = [(i, j) for i in trained for j in trained if i < j]
    seed_dist = [((trained[i] - trained[j]).norm() / trained[i].norm()).item() for i, j in pairs]
    seed_cdist = [1 - cka(trained[i], trained[j]) for i, j in pairs]

    with open(out / 'summary.md', 'w') as fh:
        fh.write('# Fig. 2 replication: walk endpoints\n\n')
        fh.write(summary_table(rows) + '\n\n')
        fh.write(f'Independently trained networks (seeds 5–14, {len(pairs)} pairs): '
                 f'CKA {mean_sd([1 - c for c in seed_cdist])}, '
                 f'weight distance {mean_sd(seed_dist)}.\n\n')
        fh.write('CKA is measured on the first 32 trials of the 128-trial, 50-step batch the steered '
                 'walks preserve; prediction match on 256 held-out trials of 100 steps. Values are '
                 'mean ± s.d. over walks.\n')
    print(f'\nwrote {out / "summary.md"}')

    # ---- Hessian spectra of the anchors ---------------------------------------------
    spectra = {}
    if not args.skip_spectrum:
        nets = {f'anchor {a} (authors)': F.load_anchor(a) for a in range(5)}
        if args.retrained:
            for p in sorted(Path(args.retrained).glob('seed_*.pt')):
                nets[f'{p.stem.replace("_", " ")} (retrained)'] = load_retrained(p)
        lines = ['| Network | λ_max | Participation ratio | Flat fraction (μ_rel = 10⁻³) '
                 '| Flat fraction (μ_rel = 10⁻⁷) | Stable fixed points |', '|---|---|---|---|---|---|']
        for name, th in nets.items():
            print(f'spectrum of {name}...', flush=True)
            lam = spectrum(th)
            spectra[name] = lam.numpy()
            s = spectrum_stats(lam)
            lines.append(f"| {name} | {s['lambda_max']:.3g} | {s['participation_ratio']:.1f} "
                         f"| {100 * s['null_frac_1e3']:.1f}% | {100 * s['null_frac_1e7']:.1f}% "
                         f"| {n_stable_fixed_points(th)} |")
        with open(out / 'anchors.md', 'w') as fh:
            fh.write('# Hessian of the function-matching loss at the anchors\n\n' + '\n'.join(lines) + '\n\n'
                     'Computed on the 128-trial, 50-step batch, out of 4,611 parameters. The paper reports '
                     'a participation ratio of 23.2 ± 1.6 and a median λ_max of 10.8; the batch it used '
                     'for these numbers may differ, which changes λ_max.\n')
        print(f'wrote {out / "anchors.md"}')

    # ---- figures ----------------------------------------------------------------------
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    arms = [a for a in ARMS if any(r['arm'] == a for r in rows)]

    fig, axes = plt.subplots(1, len(arms), figsize=(3.2 * len(arms), 2.8), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for source, walks in [('paper', paper), ('ours', ours)]:
            for tag, w in walks.items():
                if TAG.match(tag).group(2) == arm:
                    ax.semilogy(np.maximum(w['loss'], 1e-12), color=COLOR[arm] if source == 'ours' else '0.7',
                                lw=1.4 if source == 'ours' else 0.8, zorder=2 if source == 'ours' else 1)
        ax.axhline(1e-2, ls=':', color='0.4', lw=0.8)
        ax.set(title=ARM_NAME[arm], xlabel='walk step', ylabel='preserved loss')
    fig.suptitle('Preserved loss along the walks (colour: ours, grey: paper; dotted: ceiling)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'fig_loss.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(seed_dist, seed_cdist, s=10, color='0.45', alpha=0.6, lw=0, label='trained seeds', zorder=3)
    for (source, tag), (d, c) in traj.items():
        arm = TAG.match(tag).group(2)
        ax.plot(d, c, color=COLOR[arm], lw=1.6 if source == 'ours' else 0.8,
                alpha=1.0 if source == 'ours' else 0.35, ls='-' if source == 'ours' else '--')
    for arm in arms:
        ax.plot([], [], color=COLOR[arm], label=ARM_NAME[arm])
    ax.plot([], [], color='0.3', ls='--', lw=0.8, label='paper (dashed)')
    ax.set(xlabel='weight distance ‖θ − θ₀‖ / ‖θ₀‖', ylabel='1 − CKA to anchor',
           title='Representation change vs weight change')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'fig_cka_distance.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.3 + 1.2 * len(arms), 3))
    rng = np.random.default_rng(0)
    for i, arm in enumerate(arms):
        for j, source in enumerate(['ours', 'paper']):
            v = [r['stable_fixed_points'] for r in rows if r['arm'] == arm and r['source'] == source]
            if v:
                x = i + (j - 0.5) * 0.35 + rng.uniform(-0.06, 0.06, len(v))
                ax.scatter(x, v, s=22, color=COLOR[arm], alpha=1.0 if source == 'ours' else 0.35,
                           marker='o' if source == 'ours' else 's', lw=0)
    ax.axhline(8, ls=':', color='0.4', lw=0.8)
    ax.set_xticks(range(len(arms)), [ARM_NAME[a] for a in arms], rotation=15)
    ax.set(ylabel='stable fixed points at endpoint', title='Fixed points (● ours, ■ paper; dotted: anchor)')
    fig.tight_layout()
    fig.savefig(out / 'fig_fixed_points.png', dpi=160)
    plt.close(fig)

    if spectra:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for name, lam in spectra.items():
            ax.semilogy(np.maximum(lam / lam[0], 1e-16), lw=1, ls='--' if 'retrained' in name else '-',
                        label=name)
        ax.axhline(1e-3, ls=':', color='0.4', lw=0.8)
        ax.set(xlabel='eigenvalue index', ylabel='λᵢ / λ_max', title='Hessian spectra of the anchors')
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out / 'fig_spectrum.png', dpi=160)
        plt.close(fig)
    print(f'figures in {out}')


if __name__ == '__main__':
    main()
