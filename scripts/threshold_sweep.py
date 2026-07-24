"""Choose the semantic-cache similarity threshold from data.

The threshold is the single most consequential number in a semantic cache, and
it is a genuine tradeoff:

* too low  -> false hits: a stale or simply wrong answer served confidently for
              a question it was never generated for. There is no error signal
              when this happens, which is what makes it dangerous.
* too high -> the semantic tier never fires and you have paid for vector
              infrastructure to build a slower exact-match cache.

This script builds a labelled pair set from the synthetic intents -- pairs
within an intent are *should-hit*, pairs across intents are *should-miss* --
and reports the confusion matrix at each candidate threshold.

Run:  python scripts/threshold_sweep.py
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from cdp.embed import get_backend
from cdp.synthetic import INTENTS


def build_pairs() -> tuple[list[tuple[str, str]], np.ndarray]:
    """Return (pairs, labels) where label 1 means 'same intent, should hit'."""
    pairs: list[tuple[str, str]] = []
    labels: list[int] = []

    for phrasings in INTENTS.values():
        for a, b in itertools.combinations(phrasings, 2):
            pairs.append((a, b))
            labels.append(1)

    intents = list(INTENTS)
    for i, j in itertools.combinations(range(len(intents)), 2):
        for a in INTENTS[intents[i]]:
            for b in INTENTS[intents[j]]:
                pairs.append((a, b))
                labels.append(0)

    return pairs, np.asarray(labels)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=os.getenv("CDP_EMBEDDINGS", "local"))
    parser.add_argument("--start", type=float, default=0.30)
    parser.add_argument("--stop", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args()

    embedder = get_backend(args.embeddings)
    pairs, labels = build_pairs()

    left = embedder.encode([p[0] for p in pairs])
    right = embedder.encode([p[1] for p in pairs])
    sims = np.sum(left * right, axis=1)

    positives = sims[labels == 1]
    negatives = sims[labels == 0]

    print(f"backend            : {embedder.name}")
    print(f"pairs              : {len(pairs)} ({int(labels.sum())} same-intent)")
    print(f"same-intent  sim   : mean {positives.mean():.3f}  min {positives.min():.3f}")
    print(f"cross-intent sim   : mean {negatives.mean():.3f}  max {negatives.max():.3f}")
    print()
    print(f"{'thresh':>7} {'hit-rate':>9} {'false-hit':>10} {'precision':>10}")
    print("-" * 40)

    best = None
    thresholds = np.arange(args.start, args.stop + 1e-9, args.step)
    for t in thresholds:
        true_hits = int((positives >= t).sum())
        false_hits = int((negatives >= t).sum())
        recall = true_hits / len(positives)
        false_hit_rate = false_hits / len(negatives)
        precision = true_hits / (true_hits + false_hits) if (true_hits + false_hits) else 1.0
        flag = ""
        # Pick the most permissive threshold that still admits no false hits:
        # cache hit rate is an optimisation, serving the wrong customer answer
        # is a correctness bug, so precision is not traded away for recall.
        if false_hits == 0 and (best is None or recall > best[1]):
            best = (float(t), recall)
            flag = "  <- zero false hits"
        print(f"{t:7.2f} {recall:9.3f} {false_hit_rate:10.3f} {precision:10.3f}{flag}")

    print()
    if best:
        print(f"recommended threshold: {best[0]:.2f}  (recall {best[1]:.3f}, no false hits)")
    else:
        print("no threshold in range achieves zero false hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
