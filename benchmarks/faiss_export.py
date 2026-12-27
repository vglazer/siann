"""HNSW graphs built by FAISS alone (no siann) and saved as FAISS saves them (``faiss.write_index``), for siann's
reader of FAISS's files: over the cuVS fixtures' vectors (python/tests/cuvs_files/fixture_x.npy, 2,000 Gaussian
vectors of 32 dimensions), written to python/tests/faiss_files:

- hnsw_l2.faiss, hnsw_ip.faiss, hnsw_l1.faiss, hnsw_linf.faiss: ``IndexHNSWFlat`` (M 12, efConstruction 64) by L2,
  inner product, L1 and L-infinity over all 2,000,
  with FAISS's own searches of them in hnsw_search.npz (400 Gaussian queries, seed 1; the 10 nearest found and the
  distances computed at efSearch 10, 24 and 80), which siann's search must reproduce;
- flat.faiss (``IndexFlatL2``) and sq.faiss (``IndexHNSWSQ``, 8 bits), over the first 100: files siann refuses;
- hnsw_l2_faiss<version>.faiss: the L2 graph over the first 500, one per FAISS version that wrote it, so that the
  reader is tested on files from more than one version;
- hnsw_cagra_l2_faiss<version>.faiss: an ``IndexHNSWCagra`` (FAISS 1.9 on) over the first 500, searched from layer 0
  alone (``base_level_only``), one per FAISS version (1.9-1.11 write it as "IHNc", 1.12 on as "IHc2");
- hnsw_idmap_l2.faiss: an ``IndexHNSWFlat`` over the first 500 inside an ``IndexIDMap``, ids 1,000,000 + 7 i;
- cagra_fp16.faiss: an ``IndexHNSWCagra`` at float16 over the first 100 (FAISS 1.12 on), which siann refuses.

Run once with the current FAISS (all files), and with older ones for their version files alone:

    uv run --group bench python faiss_export.py --all
    uv run --group bench python faiss_export.py --metrics l1,linf     # those graphs alone, merged into hnsw_search.npz
    uv run --no-project --python 3.11 --with faiss-cpu==1.7.4 --with "numpy<2" python faiss_export.py
    uv run --no-project --python 3.11 --with faiss-cpu==1.10.0 --with "numpy<2" python faiss_export.py
"""
import argparse
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "python" / "tests" / "faiss_files"
EFS = (10, 24, 80)
METRICS = {"l2": faiss.METRIC_L2, "ip": faiss.METRIC_INNER_PRODUCT, "l1": faiss.METRIC_L1, "linf": faiss.METRIC_Linf}


def hnsw(x: np.ndarray, metric: int) -> faiss.IndexHNSWFlat:
    f = faiss.IndexHNSWFlat(x.shape[1], 12, metric)
    f.hnsw.efConstruction = 64
    f.add(x)
    return f


def write(f, name: str) -> None:
    faiss.write_index(f, str(OUT / name))
    print(f"  {name}: {(OUT / name).stat().st_size:,} bytes", flush=True)


def searched(x: np.ndarray, q: np.ndarray, names: list[str], found: dict) -> None:
    """hnsw_<name>.faiss for each metric named, and FAISS's searches of it added to hnsw_search.npz."""
    for name in names:
        f = hnsw(x, METRICS[name])
        write(f, f"hnsw_{name}.faiss")
        for ef in EFS:
            f.hnsw.efSearch = ef
            faiss.cvar.hnsw_stats.reset()
            found[f"{name}_ids{ef}"] = f.search(q, 10)[1].astype(np.int32)
            found[f"{name}_ndis{ef}"] = np.array(faiss.cvar.hnsw_stats.ndis)
    np.savez_compressed(OUT / "hnsw_search.npz", **found)
    print(f"  hnsw_search.npz: {(OUT / 'hnsw_search.npz').stat().st_size:,} bytes", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true", help="every file, not only this FAISS version's")
    p.add_argument("--metrics", help="only these graphs (comma-separated), their searches merged into hnsw_search.npz")
    a = p.parse_args()
    faiss.omp_set_num_threads(1)                   # the same graph on every run
    x = np.load(ROOT / "python" / "tests" / "cuvs_files" / "fixture_x.npy")
    OUT.mkdir(exist_ok=True)
    print(f"FAISS {faiss.__version__}: {len(x):,} x {x.shape[1]}", flush=True)
    q = np.random.default_rng(1).standard_normal((400, x.shape[1]), dtype=np.float32)
    if a.metrics:
        found = dict(np.load(OUT / "hnsw_search.npz"))
        assert np.array_equal(found["queries"], q)
        searched(x, q, a.metrics.split(","), found)
        return
    write(hnsw(x[:500], faiss.METRIC_L2), f"hnsw_l2_faiss{faiss.__version__}.faiss")
    if hasattr(faiss, "IndexHNSWCagra"):                       # FAISS 1.9 on
        c = faiss.IndexHNSWCagra(x.shape[1], 12, faiss.METRIC_L2)
        c.hnsw.efConstruction = 64
        c.add(x[:500])
        c.base_level_only = True
        write(c, f"hnsw_cagra_l2_faiss{faiss.__version__}.faiss")
    if not a.all:
        return
    searched(x, q, list(METRICS), {"queries": q})
    flat = faiss.IndexFlatL2(x.shape[1])
    flat.add(x[:100])
    write(flat, "flat.faiss")
    idmap = faiss.IndexIDMap(hnsw(np.zeros((0, x.shape[1]), dtype=np.float32), faiss.METRIC_L2))
    idmap.add_with_ids(x[:500], 1_000_000 + 7 * np.arange(500, dtype=np.int64))
    write(idmap, "hnsw_idmap_l2.faiss")
    half = faiss.IndexHNSWCagra(x.shape[1], 12, faiss.METRIC_L2, faiss.Float16)
    half.add(x[:100])
    write(half, "cagra_fp16.faiss")
    sq = faiss.IndexHNSWSQ(x.shape[1], faiss.ScalarQuantizer.QT_8bit, 12)
    sq.train(x[:100])
    sq.add(x[:100])
    write(sq, "sq.faiss")


if __name__ == "__main__":
    main()
