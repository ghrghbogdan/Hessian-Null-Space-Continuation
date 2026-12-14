"""
Plots from babylm/results/*.json.

Run: uv run python babylm/plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
COLOR = {"eng": "#1f4e9c", "ron": "#d0703c"}
NAME = {"eng": "English", "ron": "Romanian"}


def load(kind):
    files = {lang: RESULTS / f"{lang}_{kind}.json" for lang in COLOR}
    return {lang: json.loads(f.read_text()) for lang, f in files.items() if f.exists()}


def plot_loss(logs):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for lang, r in logs.items():
        steps = [p["step"] for p in r["log"]]
        ax.plot(steps, [p["train"] for p in r["log"]], "--", color=COLOR[lang], label=f"{NAME[lang]} train")
        ax.plot(steps, [p["val"] for p in r["log"]], color=COLOR[lang], label=f"{NAME[lang]} val")
    ax.set(xlabel="step", ylabel="loss (nats per character)", title="Training")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "loss.png", dpi=160)


def plot_multiblimp(results):
    bars = []
    for lang, r in results.items():
        bars.append((f"{NAME[lang]}\nall\n(n={r['n']})", r["overall"], lang))
        bars += [(f"{k}\n(n={v['n']})", v["accuracy"], lang) for k, v in r["phenomena"].items()]
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(bars), 3.8))
    for i, (_, accuracy, lang) in enumerate(bars):
        ax.bar(i, 100 * accuracy, color=COLOR[lang])
        ax.text(i, 100 * accuracy + 1, f"{100 * accuracy:.0f}", ha="center", fontsize=8)
    ax.axhline(50, ls=":", color="gray")
    ax.set_xticks(range(len(bars)), [label for label, _, _ in bars], fontsize=8)
    ax.set(ylabel="accuracy (%)", ylim=(0, 105), title="MultiBLiMP (dotted line: chance)")
    fig.tight_layout()
    fig.savefig(RESULTS / "multiblimp.png", dpi=160)


if __name__ == "__main__":
    plot_loss(load("log"))
    plot_multiblimp(load("multiblimp"))
