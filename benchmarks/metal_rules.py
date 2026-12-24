"""The early-termination rules on Apple's GPU, tuned there: GloVe-100's first 200,000 vectors by cosine, recall
target 0.95 (calibration on test queries 0-999), with stop="auto" and stop="terminus": what calibration keeps for
siann's Metal search and for the CPU's, what each saves against its width alone on the calibration sample (the CPU's distances; the GPU's starting vectors
plus expansions times the degree, the work its rules are tuned on),
and recall@10 on held-out queries (1,000-2,999). Counts only: no timing.

    uv run --group bench python metal_rules.py | tee results/metal_rules_mac.txt
"""
import platform

import siann

import numpy as np
from datasets import load
from provenance import siann_label


def main() -> None:
    print(f"# siann {siann_label()}, {platform.platform()}", flush=True)
    xb, xq = load("glove", 3000)
    xb = np.ascontiguousarray(xb[:200_000], dtype=np.float32)
    cal, held = xq[:1000], xq[1000:3000]
    truth = siann.Index(xb, "cosine").search(held, 10).indices

    def recall(found):
        return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)])
    for stop in ("auto", "terminus"):
        index = siann.Index(xb, "cosine", recall=0.95, kind="graph", calibration_queries=cal, stop=stop)
        s = index.stop
        print(f"stop={stop!r}: CPU {s['rule']} (gamma {s['gamma']}, depth {s['depth']}, patience {s['patience']}), "
              f"ef {s['ef']}; GPU {s['gpu']}", flush=True)
        for which, tried, unit in (("CPU", index._stop_tried, "fewer distances"),
                                   ("GPU", index._stop_tried_gpu, "less work (starting vectors plus expansions x degree)")):
            if tried and tried["kept"]:
                work = tried["tried"][tried["kept"]]["work"]
                print(f"  {which}: {1 - work / tried['fixed_work']:.0%} {unit} than its width alone "
                      f"({work:,.0f} against {tried['fixed_work']:,.0f} per calibration query)", flush=True)
        print(f"  held-out recall@10: GPU {recall(index.search(held, 10, path='gpu-graph').indices):.4f}, "
              f"CPU {recall(index.search(held, 10, path='cpu-graph').indices):.4f}", flush=True)


if __name__ == "__main__":
    main()
