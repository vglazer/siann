"""siann's graph extend, against a rebuild: a graph over SIFT's first 200,000 vectors grown by --rounds merges of
--step vectors each (siann.Index merges 10,000 at a time from 1,000,000 down), each merge linking the new vectors in
(siann._graph_build.extend_links), against a graph built over all of them at once by siann's builder. Two starting
graphs: siann's own, and cuVS's (data/sift_200k.cagra from cuvs_export.py, pruned to 32 links by siann), so the
second grows a graph siann did not build. With --mlxvs (on a Mac with mlxvs), a third: mlxvs's graph, grown once by
mlxvs's own extend (CagraIndex.extend) and once by siann's, from the same graph. For each: the extends' total time against the rebuild's, the vectors no
link reaches, and, searched by siann's Rust graph search on the CPU (float32 rows), the narrowest search (ef)
reaching recall@10 0.95 and 0.99 on 1,000 of SIFT's queries, with recall and queries per second at that ef on
2,000 others (single queries one at a time, batches of 100).

    uv run --group bench python graph_extend.py                # results/graph_extend.json and .txt
    uv run --group bench python graph_extend.py --mlxvs        # results/graph_extend_mlxvs.json and .txt
"""
import argparse
import json
import time
from pathlib import Path

import siann
from siann import _cuvs
from siann._graph_build import build_links, extend_links, prune_links

import engine
import numpy as np
from datasets import load
from provenance import siann_label

K = 10
EFS = (10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512)
TARGETS = (0.95, 0.99)
BASE = 200_000
ROOT = Path(__file__).parent.parent
OUT = Path(__file__).with_name("results")


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def measure(name: str, x: np.ndarray, links: np.ndarray, cal, test, truth_cal, truth_test, say) -> dict:
    gi = engine.graph(x, links, "l2")

    def search(q, ef):
        return gi.rows(engine.f32(q), K, "cpu-graph", ef)

    indeg = np.bincount(links[links >= 0], minlength=len(x))
    row = {"unreached": int((indeg == 0).sum())}
    for target in TARGETS:
        ef = next((e for e in EFS if recall(search(cal, e), truth_cal) >= target), None)
        if ef is None:
            row[str(target)] = None
            say(f"  {name:44s} target {target}: not reached at ef {EFS[-1]}")
            continue
        r = recall(search(test, ef), truth_test)
        search(test[:100], ef)
        t = time.perf_counter()
        for q in test[:1_000]:
            search(q[None], ef)
        single = 1_000 / (time.perf_counter() - t)
        t = time.perf_counter()
        for s in range(1_000, 2_000, 100):
            search(test[s:s + 100], ef)
        batch = 1_000 / (time.perf_counter() - t)
        row[str(target)] = {"ef": ef, "recall": r, "single": single, "batch100": batch}
        say(f"  {name:44s} target {target}: ef {ef:4d}, recall {r:.3f}, {single:8,.0f} single/s, "
            f"{batch:9,.0f} in batches of 100")
    say(f"  {name:44s} vectors no link reaches: {row['unreached']}")
    return row


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=10)
    a.add_argument("--step", type=int, default=10_000)
    a.add_argument("--mlxvs", action="store_true", help="also mlxvs's graph, grown by mlxvs's extend and by siann's")
    a.add_argument("--scan", default="timed", choices=("timed", "auto", "cpu", "cpu-blas", "gpu"),
                   help="the graph build's neighbor scan: timed (the default, as tune=True times it), auto (siann's default rule), cpu, cpu-blas or gpu")
    args = a.parse_args()
    lines = []

    def say(s: str) -> None:
        lines.append(s)
        print(s, flush=True)

    xb, xq = load("sift", 3_000)
    end = BASE + args.rounds * args.step
    x = np.ascontiguousarray(xb[:end])
    cal, test = xq[:1_000], xq[1_000:3_000]
    exact = siann.Index(x, "l2", device="cpu")
    truth_cal = exact.search(cal, K, path="cpu-exact").indices
    truth_test = exact.search(test, K, path="cpu-exact").indices
    say(f"SIFT's first {BASE:,} grown to {end:,} by {args.rounds} merges of {args.step:,}; siann {siann_label()}")
    out = {"base": BASE, "rounds": args.rounds, "step": args.step, "graphs": {}}

    t = time.perf_counter()
    rebuilt, _ = build_links(x, "l2", scan=args.scan)
    rebuild_s = time.perf_counter() - t
    say(f"  rebuilt over {end:,} by siann's builder in {rebuild_s:.2f} s")
    out["rebuild_seconds"] = rebuild_s
    out["graphs"]["rebuilt"] = measure(f"siann's, rebuilt over {end:,}", x, rebuilt, cal, test, truth_cal,
                                       truth_test, say)

    starts = {}
    starts["siann's own"], _ = build_links(x[:BASE], "l2", scan=args.scan)
    g = _cuvs.read_cagra(ROOT / "data" / "sift_200k.cagra")
    assert np.array_equal(g["vectors"], x[:BASE])
    starts["cuVS's, pruned to 32"] = prune_links(x[:BASE], g["links"], "l2")
    grow = dict.fromkeys(starts, "siann")
    if args.mlxvs:
        import mlx.core as mx
        import mlxvs
        built = mlxvs.CagraIndex.build(x[:BASE], graph_degree=32, metric="l2", intermediate_graph_degree=64)
        mx.eval(built._graph)
        starts["mlxvs's, by mlxvs's extend"] = starts["mlxvs's, by siann's extend"] = np.asarray(built._graph)
        grow["mlxvs's, by mlxvs's extend"], grow["mlxvs's, by siann's extend"] = "mlxvs", "siann"
    for name, links in starts.items():
        t, rounds = time.perf_counter(), []
        if grow[name] == "mlxvs":
            index = mlxvs.CagraIndex(mx.array(x[:BASE]), mx.array(np.ascontiguousarray(links, dtype=np.int32)), "l2")
        for r in range(args.rounds):
            s = time.perf_counter()
            if grow[name] == "mlxvs":
                index.extend(x[BASE + r * args.step:BASE + (r + 1) * args.step])
                mx.eval(index._graph)
            else:
                links = extend_links(x[:BASE + (r + 1) * args.step], links, "l2")
            rounds.append(time.perf_counter() - s)
        if grow[name] == "mlxvs":
            links = np.asarray(index._graph)
        total = time.perf_counter() - t
        say(f"  {name}: extended by {args.rounds} merges in {total:.2f} s ({min(rounds):.2f}-{max(rounds):.2f} s each)")
        row = measure(f"{name}, extended to {end:,}", x, links, cal, test, truth_cal, truth_test, say)
        row["extend_seconds"] = rounds
        out["graphs"][name] = row
    OUT.joinpath(f"graph_extend{'_mlxvs' if args.mlxvs else ''}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    OUT.joinpath(f"graph_extend{'_mlxvs' if args.mlxvs else ''}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
