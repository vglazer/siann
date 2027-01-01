"""siann against FAISS on the CPU, one factor at a time: graph search, at recall 0.95, on one machine.

A ratio of two libraries' speeds mixes the engine, the graph, the storage, the stopping rule and how well each was
built and tuned; this script times them apart, all candidates of a dataset in the same interleaved rounds, each
row varying one factor and holding the rest equal:

- **End to end** (labeled as such): siann as it runs by default (its own CAGRA graph, its storage, the stopping rule
  its calibration kept, at its calibrated width) against FAISS's fastest HNSW among M 16 and 32, efConstruction 40
  and 200, float32 and compressed storage (bytes on SIFT, float16 elsewhere: `IndexHNSWSQ`), each at the smallest
  efSearch reaching siann's held-out recall; FAISS's fastest configuration built --builds times (its multithreaded
  builds differ), the median over builds reported.
- **Engine:** FAISS's search of its fastest float32 graph against siann's search of the same graph (`from_hnsw`),
  both reading float32 rows, at FAISS's width (the same results up to ties and rounding).
- **Rule:** siann's search with Adaptive Beam Search (as its calibration tuned it) against without, at matched
  held-out recall, on siann's CAGRA graph and on that HNSW graph.
- **Graph:** siann's search of its CAGRA graph against of the HNSW graph, the same storage (siann's choice for both),
  at matched held-out recall, without a rule.
- **Compression:** siann's search of its CAGRA graph reading float32 rows against reading its own choice (bytes on
  SIFT, float16 copies from 256 dimensions), at the same width; datasets where siann reads float32 anyway have none.

Recall@10 is the share of the true 10 nearest (siann's exact search) returned, on the held-out queries (1,000-9,999;
GIST's 1,000-1,999); widths are tuned on queries 0-999 and matched on the held-out ones (the smallest width whose
held-out recall reaches the other's). siann's graphs are built with `graph_knn_scan="cpu"`, the same graph each time,
so one build is siann's whole build variance; siann's saved indexes from `graph_rules.py` under --dir are reused.
FAISS builds in a process of its own; its OpenMP runtime and PyTorch's cannot share a process on macOS, and the run
refuses to go on if PyTorch is loaded. Timing as `timing.interleaved`: --rounds rounds, every candidate on the same
held-out queries each round (others each round), the order reversed every other round; the median, lowest and
highest; batches of 1 (300 queries, one call each) and 1,000. Each library on all cores, by its defaults. One
results file per dataset, `results/faiss_factored_<dataset><suffix>.json`, written when the dataset is done and not
overwritten (--force).

    uv run --group bench python faiss_factored.py --dir ../data/graph_rules
"""
import argparse
import json
import platform
import subprocess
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
CONFIGS = [(m, efc, st) for m in (16, 32) for efc in (40, 200) for st in ("float32", "compressed")]

FAISS_BUILD = """
import sys, numpy as np, faiss
xb = np.load(sys.argv[1], mmap_mode="r")
m, efc, storage, d = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], xb.shape[1]
if storage == "float32":
    f = faiss.IndexHNSWFlat(d, m, faiss.METRIC_L2)
else:
    qt = faiss.ScalarQuantizer.QT_8bit_direct if storage == "bytes" else faiss.ScalarQuantizer.QT_fp16
    f = faiss.IndexHNSWSQ(d, qt, m, faiss.METRIC_L2)
    f.train(np.ascontiguousarray(xb[:100_000], dtype=np.float32))
f.hnsw.efConstruction = efc
t = __import__("time").perf_counter()
f.add(np.ascontiguousarray(xb, dtype=np.float32))
print(__import__("time").perf_counter() - t)
faiss.write_index(f, sys.argv[2])
"""


def no_torch(where: str) -> None:
    if "torch" in sys.modules:
        raise SystemExit(f"PyTorch is loaded ({where}): FAISS's OpenMP runtime cannot share the process with it")


def smallest(rec, want: float, lo: int = K, hi: int = WIDEST) -> int | None:
    """The smallest width in [lo, hi] whose recall (`rec(width)`) reaches `want` (bisection), None if none does."""
    if rec(hi) < want:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if rec(mid) >= want else (mid + 1, hi)
    return lo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["sift", "glove", "nytimes"],
                   choices=["sift", "glove", "nytimes", "gist"])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--builds", type=int, default=3, help="builds of FAISS's fastest configuration")
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--base", type=int, help="only the first BASE base vectors: a smoke test, not a result")
    a = p.parse_args()
    no_torch("at the start")
    a.dir.mkdir(parents=True, exist_ok=True)
    for dataset in a.datasets:
        out = RESULTS / f"faiss_factored_{dataset}{a.suffix}.json"
        if out.exists() and not a.force:
            print(f"{out} exists: {dataset} skipped (--force recomputes)", flush=True)
            continue
        metric = CASES[dataset][1]
        xb, xq = load(dataset, 10_000)
        if a.base:
            xb = xb[:a.base]
        tag = f"{dataset}{'' if not a.base else f'-{a.base}'}"
        held_q = xq[1000:]
        unit = (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)) if metric == "cosine" else (lambda v: v)
        fq = np.ascontiguousarray(unit(xq), dtype=np.float32)
        tune_fq, held_fq = fq[:1000], fq[1000:]
        res = {**siann_record(), "faiss": faiss.__version__, "machine": platform.platform(),
               "dataset": dataset, "metric": metric, "target": TARGET, "held_out": len(held_q)}

        # siann's CAGRA graph, as it runs by default (graph_rules.py's saved index, or built the same way)
        cagra, _ = build(dataset, xb, xq, a.dir)
        h_truth = cagra.search(held_q, K, path="cpu-exact").indices
        t_truth = cagra.search(xq[:1000], K, path="cpu-exact").indices
        tried = cagra._stop_tried
        c_width, c_cap = tried["width"], tried["cap"]
        c_gamma = tried["tried"]["distance"]["gamma"] if tried["tried"].get("distance") else None
        own = cagra.stop                                     # the rule calibration kept, at its width (a cap)

        def s_rec(ix, ef, stop, q=held_q, truth=h_truth):
            return float(recall(ix.search(q, K, ef=ef, path="cpu-graph", stop=stop).indices, truth).mean())

        own_settings = ({k: own[k] for k in ("gamma", "patience", "depth") if own[k] is not None}
                        | (own["decay"] or {})) or "none"
        r_e2e = s_rec(cagra, own["ef"], own_settings)
        print(f"{dataset}: siann's CAGRA graph: width {c_width}, kept {own['rule']} (ef {own['ef']}): held-out "
              f"recall {r_e2e:.4f}", flush=True)

        # FAISS's HNSWs: every configuration once, then its fastest built again
        xvec = a.dir / f"{tag}-vectors.npy"
        np.save(xvec, unit(xb))
        compressed = "bytes" if dataset == "sift" else "float16"

        def faiss_build(m, efc, st, b):
            storage = compressed if st == "compressed" else "float32"
            file = a.dir / f"{tag}-hnsw-m{m}-efc{efc}-{storage}-b{b}.faiss"
            seconds = None
            if not file.exists():
                run = subprocess.run([sys.executable, "-c", FAISS_BUILD, str(xvec), str(file), str(m), str(efc),
                                      storage], check=True, capture_output=True, text=True, encoding="utf-8")
                seconds = float(run.stdout.strip().splitlines()[-1])
            return faiss.read_index(str(file)), file, seconds

        def f_rec(f, ef, q=held_fq, truth=h_truth):
            f.hnsw.efSearch = ef
            return float(recall(f.search(q, K)[1], truth).mean())

        def f_rate(f, ef, n=BATCH, reps=3):
            f.hnsw.efSearch = ef
            q = held_fq[:n]
            best = 0.0
            for _ in range(reps):
                t = time.perf_counter()
                f.search(q, K)
                best = max(best, n / (time.perf_counter() - t))
            return best

        configs = {}
        for m, efc, st in CONFIGS:
            f, file, secs = faiss_build(m, efc, st, 0)
            w = smallest(lambda ef, f=f: f_rec(f, ef), r_e2e)
            configs[(m, efc, st)] = {"faiss": f, "file": file, "width": w, "build_seconds": secs,
                                     "rate": None if w is None else f_rate(f, w)}
            print(f"  FAISS HNSW M {m}, efConstruction {efc}, {st}: "
                  f"{f'built in {secs:.0f} s' if secs else 'loaded'}; efSearch for siann's recall: {w}"
                  f"{'' if w is None else f', {configs[(m, efc, st)]['rate']:,.0f} queries/s (selection)'}",
                  flush=True)
        no_torch("after FAISS's builds")
        usable = {c: v for c, v in configs.items() if v["width"] is not None}
        best = max(usable, key=lambda c: usable[c]["rate"])
        best32 = max((c for c in usable if c[2] == "float32"), key=lambda c: usable[c]["rate"])
        e2e_builds = [usable[best]["faiss"]] + [faiss_build(*best, b)[0] for b in range(1, a.builds)]
        e2e_widths = [smallest(lambda ef, f=f: f_rec(f, ef), r_e2e) for f in e2e_builds]
        xvec.unlink()
        res["faiss_configs"] = {f"M{c[0]}-efc{c[1]}-{c[2]}": {k: v[k] for k in ("width", "build_seconds", "rate")}
                                for c, v in configs.items()}
        res["faiss_fastest"], res["faiss_fastest_float32"] = list(best), list(best32)
        res["faiss_fastest_widths"] = e2e_widths

        # siann on FAISS's fastest float32 graph: float32 rows (engine), and its own storage choice (graph row)
        g_file = usable[best32]["file"]
        f32 = usable[best32]["faiss"]
        hn32 = siann.Index.from_hnsw(g_file, metric, TARGET, calibration_queries=xq[:1000], stop="auto",
                                     storage="float32")
        hn32._ivf.graph.cpu_rows = "float32"                # internal: no float16 copies, as FAISS reads
        hnauto = siann.Index.from_hnsw(g_file, metric, TARGET, calibration_queries=xq[:1000], stop="auto")
        no_torch("after siann's imports")
        fw = smallest(lambda ef: f_rec(f32, ef, tune_fq, t_truth), TARGET)
        f32.hnsw.efSearch = fw
        faiss_ids = f32.search(held_fq, K)[1]
        siann_ids = hn32.search(held_q, K, ef=fw, path="cpu-graph", stop="none").indices
        same = float(np.mean([np.array_equal(x, y) for x, y in zip(faiss_ids, siann_ids, strict=True)]))
        h_gamma = hn32._stop_tried["tried"]["distance"]["gamma"] if hn32._stop_tried["tried"].get("distance") else None
        h_cap = hn32._stop_tried["cap"]
        r_h_rule = None if h_gamma is None else s_rec(hn32, h_cap, {"gamma": h_gamma})
        fw_rule = None if r_h_rule is None else smallest(lambda ef: f_rec(f32, ef), r_h_rule)
        # rule on CAGRA: the width alone matching Adaptive Beam Search's held-out recall
        r_c_rule = None if c_gamma is None else s_rec(cagra, c_cap, {"gamma": c_gamma})
        cw_rule = None if r_c_rule is None else smallest(lambda ef: s_rec(cagra, ef, "none"), r_c_rule, c_width)
        # graph: CAGRA at its width against the HNSW graph (siann's storage) at the width matching its recall
        r_c_plain = s_rec(cagra, c_width, "none")
        hw_graph = smallest(lambda ef: s_rec(hnauto, ef, "none"), r_c_plain)
        # compression: CAGRA reading float32 rows, where siann reads otherwise
        rows = "bytes" if cagra._storage == "uint8" else cagra._ivf.graph.cpu_rows
        cagra32 = None
        if rows != "float32":
            cagra32, _ = build(dataset, xb, xq, a.dir, "float32")
            cagra32._ivf.graph.cpu_rows = "float32"
        del xb
        res.update({"siann_cagra": {"width": c_width, "cap": c_cap, "kept": own, "e2e_recall": r_e2e, "rows": rows,
                                    "gamma": c_gamma, "rule_recall": r_c_rule, "plain_recall": r_c_plain,
                                    "width_matching_rule": cw_rule},
                    "engine": {"graph": list(best32), "faiss_width": fw, "same_results": same,
                               "rule_gamma": h_gamma, "rule_cap": h_cap, "rule_recall": r_h_rule,
                               "faiss_width_matching_rule": fw_rule},
                    "graph": {"hnsw_width_matching_cagra": hw_graph}})
        print(f"  engine: FAISS's float32 graph M {best32[0]}, efConstruction {best32[1]}: efSearch {fw}, siann "
              f"returns its results for {same:.1%}; rule on it: recall {r_h_rule}, FAISS matches at {fw_rule}",
              flush=True)
        print(f"  rule on CAGRA: recall {r_c_rule}, the width alone matches at {cw_rule}; graph: CAGRA width "
              f"{c_width} (recall {r_c_plain:.4f}), HNSW matches at {hw_graph}; siann reads {rows}", flush=True)

        def f_fn(f, ef, batch):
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

        def s_fn(ix, ef, stop, batch):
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

        res["timing"] = {}
        for batch in (1, BATCH):
            c = {"siann, as by default": s_fn(cagra, own["ef"], own_settings, batch)}
            for i, (f, w) in enumerate(zip(e2e_builds, e2e_widths, strict=True)):
                if w is not None:
                    c[f"FAISS fastest, build {i}"] = f_fn(f, w, batch)
            c["engine: FAISS"] = f_fn(f32, fw, batch)
            c["engine: siann"] = s_fn(hn32, fw, "none", batch)
            if fw_rule is not None:
                c["rule on HNSW: FAISS matched"] = f_fn(f32, fw_rule, batch)
                c["rule on HNSW: siann with the rule"] = s_fn(hn32, h_cap, {"gamma": h_gamma}, batch)
            if cw_rule is not None:
                c["rule on CAGRA: without"] = s_fn(cagra, cw_rule, "none", batch)
                c["rule on CAGRA: with"] = s_fn(cagra, c_cap, {"gamma": c_gamma}, batch)
            c["graph: CAGRA"] = s_fn(cagra, c_width, "none", batch)
            if hw_graph is not None:
                c["graph: HNSW"] = s_fn(hnauto, hw_graph, "none", batch)
            if cagra32 is not None:
                c["compression: float32 rows"] = s_fn(cagra32, c_width, "none", batch)
            got = interleaved(c, rounds=a.rounds)
            t = {k: {"median": s.median, "low": s.low, "high": s.high, "rounds": list(s.values)} for k, s in got.items()}
            med = {k: s.median for k, s in got.items()}
            fastest = [v for k, v in med.items() if k.startswith("FAISS fastest")]
            ratios = {"end_to_end": med["siann, as by default"] / float(np.median(fastest)),
                      "engine": med["engine: siann"] / med["engine: FAISS"]}
            if fw_rule is not None:
                ratios["siann_with_rule_vs_faiss_on_hnsw"] = (med["rule on HNSW: siann with the rule"]
                                                              / med["rule on HNSW: FAISS matched"])
                ratios["rule_on_hnsw"] = med["rule on HNSW: siann with the rule"] / med["engine: siann"]
            if cw_rule is not None:
                ratios["rule_on_cagra"] = med["rule on CAGRA: with"] / med["rule on CAGRA: without"]
            if hw_graph is not None:
                ratios["graph_cagra_vs_hnsw"] = med["graph: CAGRA"] / med["graph: HNSW"]
            if cagra32 is not None:
                ratios["compression"] = med["graph: CAGRA"] / med["compression: float32 rows"]
            t["ratios"] = ratios
            res["timing"][str(batch)] = t
            print(f"  batch {batch}: queries per second, median of {a.rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for k, s in got.items():
                print(f"    {k:40s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]", flush=True)
            print("    " + "; ".join(f"{k} x{v:.3f}" for k, v in ratios.items()), flush=True)
        no_torch(f"after timing {dataset}")
        out.write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"  saved to {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
