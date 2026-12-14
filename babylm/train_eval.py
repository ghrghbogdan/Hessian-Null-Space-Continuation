"""
Trains the GPT on one language, then tests it on MultiBLiMP.

Run: uv run python babylm/train_eval.py --lang ron --steps 5000
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CONTEXT, GPT, CharTokenizer

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
BATCH = 64


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def loss_on(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def random_batch(data, device):
    starts = torch.randint(len(data) - CONTEXT, (BATCH,))
    x = torch.stack([data[s:s + CONTEXT + 1] for s in starts]).to(device)
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def val_loss(model, data, device, max_batches=None):
    """Mean loss over consecutive chunks of the validation text."""
    model.eval()
    n = (len(data) - 1) // CONTEXT
    x = data[:n * CONTEXT].view(n, CONTEXT)
    y = data[1:n * CONTEXT + 1].view(n, CONTEXT)
    total, count = 0.0, 0
    for i in list(range(0, n, BATCH))[:max_batches]:
        xb, yb = x[i:i + BATCH].to(device), y[i:i + BATCH].to(device)
        total += loss_on(model, xb, yb).item() * len(xb)
        count += len(xb)
    model.train()
    return total / count


def train(model, train_data, val_data, steps, device, path):
    """Keeps on disk the model with the lowest validation loss."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    every = max(1, min(250, steps // 10))
    log, best, start = [], math.inf, time.time()
    for step in range(1, steps + 1):
        loss = loss_on(model, *random_batch(train_data, device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % every == 0 or step == steps:
            val = val_loss(model, val_data, device, max_batches=20)
            log.append(dict(step=step, train=loss.item(), val=val))
            print(f"step {step}  train {loss.item():.3f}  val {val:.3f}  "
                  f"{(time.time() - start) / step:.3f} s/step", flush=True)
            if val < best:
                best = val
                torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=device))
    return log, (time.time() - start) / steps


@torch.no_grad()
def sentence_logprob(model, tok, sentence, device):
    """Sum of the log-probabilities of the characters. "\\n" marks the start of the sentence.
    Sentences longer than the context are read with a sliding window."""
    ids = tok.encode("\n" + sentence).to(device)
    total, done = 0.0, 0                        # done = characters scored so far
    while done < len(ids) - 1:
        start = 0 if done == 0 else done - CONTEXT // 2
        window = ids[start:start + CONTEXT + 1]
        logp = F.log_softmax(model(window[None, :-1])[0], dim=-1)
        scores = logp.gather(1, window[1:, None]).squeeze(1)[done - start:]
        total += scores.sum().item()
        done += len(scores)
    return total


def multiblimp(model, tok, lang, device):
    """Correct = the grammatical sentence is more probable than the ungrammatical one."""
    model.eval()
    hits = {}
    with open(DATA / f"multiblimp_{lang}.tsv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            good = sentence_logprob(model, tok, row["sen"], device)
            bad = sentence_logprob(model, tok, row["wrong_sen"], device)
            hits.setdefault(row["phenomenon"], []).append(good > bad)
    everything = [h for group in hits.values() for h in group]
    return dict(overall=sum(everything) / len(everything), n=len(everything),
                phenomena={k: dict(accuracy=sum(v) / len(v), n=len(v)) for k, v in sorted(hits.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["eng", "ron"], required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--device", default=pick_device())
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    torch.manual_seed(0)

    train_text = (DATA / f"{args.lang}_train.txt").read_text(encoding="utf-8")
    val_text = (DATA / f"{args.lang}_val.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(train_text)
    model = GPT(len(tok)).to(args.device)
    print(f"{args.lang}: {len(tok)} characters, {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{args.device}")

    val_data = tok.encode(val_text)
    log, sec = train(model, tok.encode(train_text), val_data, args.steps, args.device,
                     RESULTS / f"{args.lang}_model.pt")
    final = val_loss(model, val_data, args.device)
    print(f"perplexity per character (validation): {math.exp(final):.2f}")
    (RESULTS / f"{args.lang}_log.json").write_text(json.dumps(
        dict(steps=args.steps, seconds_per_step=sec, val_perplexity=math.exp(final), log=log), indent=1))

    result = multiblimp(model, tok, args.lang, args.device)
    print(f"MultiBLiMP: {100 * result['overall']:.1f}% (chance = 50%)", result["phenomena"])
    (RESULTS / f"{args.lang}_multiblimp.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
