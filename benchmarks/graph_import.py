"""A graph built elsewhere, imported: cuVS's CAGRA graph of SIFT's first 200,000 vectors (64 links per vector, from
cuvs_export.py on a T4, data/sift_200k.cagra) searched by siann's Rust graph search on the CPU as cuVS built it,
pruned to 32 links by siann (_graph_build.prune_links), and cut to its first 32 links; against siann's own graph of
the same vectors (32 links, built here). For each graph, the narrowest search (ef) reaching recall@10 0.95 and 0.99
on 1,000 of SIFT's queries, then recall and queries per second at that ef on 2,000 others: single queries one at a
time, and batches of 100. Every graph searched from float32 rows, each query once.

    uv run --group bench python graph_import.py           # results/graph_import.json and .txt
"""
import json
import time
from pathlib import Path

import siann
from siann import _cuvs
from siann._cpu import GraphIndex
from siann._graph_build import build_links, prune_links

import numpy as np
from datasets import load

K = 10
EFS = (10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512)
TARGETS = (0.95, 0.99)
OUT = Path(__file__).with_name("results")


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def main() -> None:
    g = _cuvs.read_cagra(Path(__file__).parent.parent / "data" / "sift_200k.cagra")
    x = g["vectors"]
    n, d = x.shape
    _, xq = load("sift", 3_000)
    cal, test = xq[:1_000], xq[1_000:3_000]
    exact = siann.Index(x, "l2", device="cpu")
    truth_cal = exact.search(cal, K, path="cpu-exact").indices
    truth_test = exact.search(test, K, path="cpu-exact").indices
    print(f"SIFT's first {n:,} ({d} dimensions); cuVS's graph: {g['degree']} links per vector, metric {g['metric']}",
          flush=True)

    graphs, built = {}, {}
    graphs["cuVS's, 64 links"] = g["links"]
    t = time.perf_counter()
    graphs["cuVS's, pruned to 32 by siann"] = prune_links(x, g["links"], "l2")
    built["cuVS's, pruned to 32 by siann"] = time.perf_counter() - t
    graphs["cuVS's, first 32 links"] = np.ascontiguousarray(g["links"][:, :32])
    t = time.perf_counter()
    graphs["siann's own, 32 links"], _ = build_links(x, "l2")
    built["siann's own, 32 links"] = time.perf_counter() - t
    for name, s in built.items():
        print(f"  {name}: built in {s:.2f} s", flush=True)

    out = {"n": n, "d": d, "built": built, "graphs": {}}
    lines = []
    for name, links in graphs.items():
        gi = GraphIndex(x, np.ascontiguousarray(links, dtype=np.int64), d, "l2")

        def search(q, ef, gi=gi):
            return np.asarray(gi.search(q, K, ef), dtype=np.int64).reshape(len(q), K)

        row = {}
        for target in TARGETS:
            ef = next((e for e in EFS if recall(search(cal, e), truth_cal) >= target), None)
            if ef is None:
                row[str(target)] = None
                lines.append(f"  {name:32s} target {target}: not reached at ef {EFS[-1]}")
                print(lines[-1], flush=True)
                continue
            r = recall(search(test, ef), truth_test)
            search(test[:100], ef)                                           # warm-up
            t = time.perf_counter()
            for q in test[:1_000]:
                search(q[None], ef)
            single = 1_000 / (time.perf_counter() - t)
            t = time.perf_counter()
            for s in range(1_000, 2_000, 100):
                search(test[s:s + 100], ef)
            batch = 1_000 / (time.perf_counter() - t)
            row[str(target)] = {"ef": ef, "recall": r, "single": single, "batch100": batch}
            lines.append(f"  {name:32s} target {target}: ef {ef:4d}, recall {r:.3f}, {single:9,.0f} single queries/s, "
                         f"{batch:9,.0f} in batches of 100")
            print(lines[-1], flush=True)
        out["graphs"][name] = row
    OUT.joinpath("graph_import.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    OUT.joinpath("graph_import.txt").write_text(
        f"SIFT's first {n:,}; cuVS's graph from cuvs_export.py (cuVS 26.06, nn_descent, 64 links); siann "
        f"{siann.__version__}\n" + "".join(f"  {k}: built in {v:.2f} s\n" for k, v in built.items()) +
        "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
