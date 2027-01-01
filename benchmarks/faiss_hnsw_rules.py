"""FAISS's own search of an HNSW graph against siann's search of the same graph, on the CPU: the engine alone (siann
without a rule, at FAISS's width, returns exactly FAISS's results) and Adaptive Beam Search alone (siann with the rule
against siann without it, at matched held-out recall), FAISS's search having no such rule.

Per case (--cases, the HNSW cases of `graph_rules.py`: FAISS's graph, M 16 with efConstruction 200 or M 32 with
efConstruction 40 as `mac_faiss.py` builds it, built in a process of its own, and siann's index of it, calibrated with every option, both saved under --dir and reused): FAISS's efSearch
calibrated as usual, the smallest width whose recall@10 on queries 0-999 reaches 0.95; siann's search without a rule
at that width (`search(ef=..., stop="none")`, checked to return FAISS's results); siann's search with Adaptive Beam
Search as its calibration tuned it (gamma, at its cap); and FAISS at the smallest width reaching Adaptive Beam Search's
held-out recall, so that the rule is always compared at equal recall. Where `graph_rules.py` saved siann's own CAGRA
graph of the same data under --dir, siann's search of it (the width alone, and Adaptive Beam Search as calibrated) is
timed in the same rounds: one engine on the two graph families. With --float32-rows, siann's search reads float32
rows as FAISS's does (`storage="float32"`, and the graph's float16 copies from 256 dimensions switched off, an
internal setting), so that the engines compare on the same memory; siann's CAGRA graph is then left out. Recall@10 on the held-out queries (1,000-9,999)
is the share of the true 10 nearest (siann's exact search) returned.

Timing, interleaved (`timing.interleaved`) in one process: every round runs every candidate on the same held-out
queries (other queries each round), the order reversed every other round; the median, lowest and highest of
--rounds rounds; batch sizes 1 (300 queries, one call each) and 1,000 (one call); each library on all cores, by its
defaults. FAISS's OpenMP runtime and PyTorch's cannot both start in one process on macOS: the run refuses to go on
if PyTorch is loaded (siann's CPU search does not load it). Each finished case is written to
`results/faiss_hnsw_rules<suffix>.json` at once; a rerun resumes after the cases written (--force starts over).

    uv run --group bench python faiss_hnsw_rules.py --dir ../data/graph_rules
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import siann

import faiss
import numpy as np
from datasets import load
from graph_rules import CASES, TARGET, build, recall
from provenance import siann_record
from timing import interleaved

K = 10
RESULTS = Path(__file__).resolve().parent / "results"
SINGLE, BATCH = 300, 1000
WIDEST = 1024
HNSW_CASES = sorted(c for c, (_, _, g) in CASES.items() if g.startswith("hnsw"))


def no_torch(where: str) -> None:
    if "torch" in sys.modules:
        raise SystemExit(f"PyTorch is loaded ({where}): FAISS's OpenMP runtime cannot share the process with it")


def smallest_width(f, q: np.ndarray, truth: np.ndarray, want: float) -> int | None:
    """FAISS's smallest efSearch up to WIDEST whose mean recall@10 on `q` reaches `want` (bisection)."""
    def rec(ef):
        f.hnsw.efSearch = ef
        return float(recall(f.search(q, K)[1], truth).mean())
    if rec(WIDEST) < want:
        return None
    lo, hi = K, WIDEST
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if rec(mid) >= want else (mid + 1, hi)
    return lo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--cases", nargs="+", default=["hnsw32-sift", "hnsw32-glove", "hnsw32-nytimes"], choices=HNSW_CASES)
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--base", type=int, help="only the first BASE base vectors: a smoke test, not a result")
    p.add_argument("--float32-rows", action="store_true", help="siann reads float32 rows, as FAISS does")
    a = p.parse_args()
    no_torch("at the start")
    out = RESULTS / f"faiss_hnsw_rules{a.suffix}.json"
    result = {**siann_record(), "faiss": faiss.__version__, "machine": platform.platform(),
              "target": TARGET, "cases": {}}
    if out.exists() and not a.force:
        result = json.loads(out.read_text(encoding="utf-8"))
        print(f"resuming {out}: {', '.join(result['cases']) or 'no cases'} done", flush=True)
    a.dir.mkdir(parents=True, exist_ok=True)
    for name in a.cases:
        if name in result["cases"]:
            continue
        dataset, metric, _ = CASES[name]
        xb, xq = load(dataset, 10_000)
        if a.base:
            xb = xb[:a.base]
        index, built = build(name, xb, xq, a.dir, "float32" if a.float32_rows else "auto")
        del xb
        if a.float32_rows:
            index._ivf.graph.cpu_rows = "float32"          # internal: no float16 copies of the rows
            assert index._storage == "float32" and index._ivf.graph.cpu_rows == "float32"
        rows = "bytes" if index._storage == "uint8" else index._ivf.graph.cpu_rows
        print(f"{name}: siann's graph search reads {rows} rows, FAISS's float32", flush=True)
        f = faiss.read_index(str(a.dir / f"{name}.faiss"))
        no_torch(f"after building {name}")
        # FAISS searches the vectors as built: cosine's queries as unit vectors, as siann searches them
        fq = xq / np.linalg.norm(xq, axis=1, keepdims=True) if metric == "cosine" else xq
        fq = np.ascontiguousarray(fq, dtype=np.float32)
        tune_q, held_q, held_fq = xq[:1000], xq[1000:], fq[1000:]
        t_truth = index.search(tune_q, K, path="cpu-exact").indices
        h_truth = index.search(held_q, K, path="cpu-exact").indices
        width = smallest_width(f, fq[:1000], t_truth, TARGET)
        if width is None:
            print(f"{name}: FAISS's search does not reach {TARGET} within efSearch {WIDEST}", flush=True)
            continue
        f.hnsw.efSearch = width
        faiss_ids = f.search(held_fq, K)[1]
        siann_ids = index.search(held_q, K, ef=width, path="cpu-graph", stop="none").indices
        same = float(np.mean([np.array_equal(x, y) for x, y in zip(faiss_ids, siann_ids, strict=True)]))
        tried = index._stop_tried
        abs_ = tried["tried"].get("distance")
        if abs_ is None:
            print(f"{name}: Adaptive Beam Search did not reach the target within ef {tried['cap']}", flush=True)
            continue
        cap, gamma = tried["cap"], abs_["gamma"]
        rule = index.search(held_q, K, ef=cap, path="cpu-graph", stop={"gamma": gamma}).indices
        r_rule = float(recall(rule, h_truth).mean())
        r_width = float(recall(faiss_ids, h_truth).mean())
        match = smallest_width(f, held_fq, h_truth, r_rule)
        print(f"{name}: FAISS efSearch {width} (held out recall {r_width:.4f}); siann at that width returns FAISS's "
              f"results for {same:.1%} of queries; Adaptive Beam Search gamma {gamma:.4f} at ef {cap}: held out "
              f"recall {r_rule:.4f}; FAISS reaches it at efSearch {match}", flush=True)
        cagra_path = a.dir / f"{dataset}.siann"
        cagra = (siann.Index.load(cagra_path) if cagra_path.exists() and dataset in CASES and not a.float32_rows
                 else None)
        if cagra is not None:
            ct = cagra._stop_tried
            c_width, c_cap = ct["width"], ct["cap"]
            c_gamma = ct["tried"]["distance"]["gamma"] if ct["tried"].get("distance") else None
            c_plain = float(recall(cagra.search(held_q, K, ef=c_width, path="cpu-graph", stop="none").indices,
                                   h_truth).mean())
            c_rule = None if c_gamma is None else float(recall(cagra.search(
                held_q, K, ef=c_cap, path="cpu-graph", stop={"gamma": c_gamma}).indices, h_truth).mean())
            print(f"  siann's CAGRA graph of {dataset}: width {c_width} (held out recall {c_plain:.4f}); Adaptive Beam "
                  f"Search gamma {c_gamma} at ef {c_cap}: {c_rule}", flush=True)
        case = {"dataset": dataset, "metric": metric, "n": index.n, "siann_rows": rows, "faiss_width": width,
                "faiss_recall": r_width,
                "same_results": same, "cap": cap, "gamma": gamma, "rule_recall": r_rule,
                "faiss_width_matching_rule": match, "build_seconds": built,
                "cagra": None if cagra is None else {"width": c_width, "recall": c_plain, "cap": c_cap,
                                                     "gamma": c_gamma, "rule_recall": c_rule}}

        def faiss_fn(ef, batch):
            n = SINGLE if batch == 1 else BATCH

            def run(r):
                start = (max(r, 0) * n) % max(1, len(held_fq) - n + 1)
                q = held_fq[start:start + n]
                f.hnsw.efSearch = ef
                t = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        f.search(q[i:i + 1], K)
                else:
                    f.search(q, K)
                return len(q) / (time.perf_counter() - t)
            return run

        def siann_fn(ef, stop, batch, ix=index):
            n = SINGLE if batch == 1 else BATCH

            def run(r):
                start = (max(r, 0) * n) % max(1, len(held_q) - n + 1)
                q = held_q[start:start + n]
                t = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        ix.search(q[i:i + 1], K, ef=ef, path="cpu-graph", stop=stop)
                else:
                    ix.search(q, K, ef=ef, path="cpu-graph", stop=stop)
                return len(q) / (time.perf_counter() - t)
            return run

        case["timing"] = {}
        for batch in (1, BATCH):
            cands = {f"FAISS, efSearch {width}": faiss_fn(width, batch),
                     f"siann, width {width}, no rule": siann_fn(width, "none", batch),
                     f"siann, Adaptive Beam Search, cap {cap}": siann_fn(cap, {"gamma": gamma}, batch)}
            if match is not None and match != width:
                cands[f"FAISS, efSearch {match}"] = faiss_fn(match, batch)
            if cagra is not None:
                cands[f"siann, CAGRA graph, width {c_width}, no rule"] = siann_fn(c_width, "none", batch, cagra)
                if c_gamma is not None:
                    cands[f"siann, CAGRA graph, Adaptive Beam Search, cap {c_cap}"] = siann_fn(
                        c_cap, {"gamma": c_gamma}, batch, cagra)
            got = interleaved(cands, rounds=a.rounds)
            case["timing"][str(batch)] = {c: {"median": s.median, "low": s.low, "high": s.high,
                                              "rounds": list(s.values)} for c, s in got.items()}
            fa = got[f"FAISS, efSearch {width}"].median
            fm = got[f"FAISS, efSearch {match}"].median if match is not None and match != width else fa
            plain = got[f"siann, width {width}, no rule"].median
            ruled = got[f"siann, Adaptive Beam Search, cap {cap}"].median
            case["timing"][str(batch)]["ratios"] = {"engine": plain / fa, "rule": ruled / plain,
                                                    "siann_with_rule_vs_faiss_matched": ruled / fm}
            print(f"  batch {batch}: queries per second, median of {a.rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for c, s in got.items():
                print(f"    {c:44s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]", flush=True)
            print(f"    engine (siann / FAISS, same width, same results) x{plain / fa:.3f}; rule (Adaptive Beam Search"
                  f" / none) x{ruled / plain:.3f}; siann with the rule / FAISS at matched recall x{ruled / fm:.3f}",
                  flush=True)
        no_torch(f"after timing {name}")
        result["cases"][name] = case
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"  saved to {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
