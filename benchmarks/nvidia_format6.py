"""cuVS's CAGRA file format 6 (cuVS 26.08 on) against a real cuVS: a newer cuVS than the one installed (Kaggle's image
has 26.06, format 5) installed into a folder of its own (pip install --target; Kaggle's Python cannot make virtual
environments), its copy of NumPy left out so that the system's serves, and the checks run in a Python that finds that
folder first (so the rest of the session keeps its cuVS); there:

- cuVS reads siann's files: graphs siann built, written by index.to_cagra in this cuVS's format (6), loaded by
  cuvs.neighbors.cagra.load and searched by cuVS (the links as loaded against siann's; recall@10), by L2, inner
  product and cosine, and an index with ids (cuVS's search returning them as source indices);
- siann reads cuVS's files: graphs cuVS builds and saves (cagra.save, with and without the vectors), read by
  siann.read_cagra (the links and the vectors against cuVS's own) and imported by Index.from_cagra; the files are
  zipped into cuvs_format6.zip (siann's fixtures for format 6).

Where no newer cuVS installs for this machine's CUDA, it says NOT TESTED and exits without an error. Each check runs on
its own (nvidia_files.check); the script exits with an error where one failed.

    python nvidia_format6.py            # on an NVIDIA GPU (Kaggle, Colab)
"""
import argparse
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

TARGET = "cuvs-newer"
# cuVS's harmless messages on Kaggle, left out of the output (its logger's level is set only from C++): the shared
# memory policy the container refuses, and a dataset-size note from building its own graphs; GPUDirect Storage's
# fallback warning is avoided instead (KVIKIO_COMPAT_MODE: KvikIO reads files the ordinary way from the start)
QUIET = ("get_mempolicy: Operation not permitted", "does not match the index dimension (0)", "GDS is unavailable",
         "Further GDS fallback warnings are suppressed")          # the newer cuVS, installed into a folder of its own (Kaggle's Python has no venv)
WANT = "26.08"


def outer() -> int:
    """Installs a newer cuVS into TARGET and runs the checks with it found first."""
    try:
        import torch
        cuda = torch.version.cuda
    except ImportError:
        cuda = None
    if not cuda:
        print("NOT TESTED: no CUDA build of PyTorch here", flush=True)
        return 0
    major = cuda.split(".")[0]
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", TARGET,
                            f"cuvs-cu{major}>={WANT}"], check=False, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        print(f"NOT TESTED: cuvs-cu{major}>={WANT} did not install within 10 minutes", flush=True)
        return 0
    if r.returncode != 0:
        print(f"NOT TESTED: cuvs-cu{major}>={WANT} did not install: "
              + (r.stderr.strip().splitlines() or ["?"])[-1], flush=True)
        return 0
    import glob
    import shutil
    for stale in glob.glob(os.path.join(TARGET, "numpy*")):      # the system's NumPy serves (PyTorch's, siann's)
        shutil.rmtree(stale, ignore_errors=True)
    target = os.path.abspath(TARGET)
    # its native libraries where the loader looks (pip --target leaves them where cuVS's own loading misses them)
    libs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(target, "**", "*.so*"), recursive=True)})
    env = dict(os.environ, KVIKIO_COMPAT_MODE="ON",
               PYTHONPATH=os.pathsep.join(filter(None, [target, os.environ.get("PYTHONPATH")])),
               LD_LIBRARY_PATH=os.pathsep.join(filter(None, [*libs, os.environ.get("LD_LIBRARY_PATH")])))
    with subprocess.Popen([sys.executable, "-u", __file__, "--inner"], env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            if not any(q in line for q in QUIET):
                print(line, end="", flush=True)
    return p.returncode


def inner() -> int:
    """The checks, with the newer cuVS found first (TARGET on PYTHONPATH)."""
    import siann
    from siann._cuvs import cuvs_version, format_for

    from nvidia_files import FAILED, K, check, cuvs_search, recall
    version = cuvs_version()
    fmt = format_for(version)
    print(f"siann {siann.__version__}; cuVS {version}, its format {fmt}", flush=True)
    if version is None:                            # installed but not importing: say why, as a failure
        import traceback
        try:
            import cupy  # noqa: F401
            from cuvs.neighbors import cagra  # noqa: F401
        except Exception:  # noqa: BLE001 (its reason is the report)
            traceback.print_exc()
        print("FAILED: the newer cuVS does not import (above)", flush=True)
        return 1
    if fmt < 6:
        print(f"NOT TESTED: cuVS {version} writes format {fmt}, not 6", flush=True)
        return 0
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(2)
    g = rng.standard_normal((20_000, 32), dtype=np.float32)
    gq = rng.standard_normal((300, 32), dtype=np.float32)

    for metric in ("l2", "ip", "cosine"):
        @check(f"cuVS {version} reads siann's {metric} graph (format 6)")
        def _():
            import cupy as cp
            index = siann.Index(g, metric, recall=0.95, kind="graph", calibration_queries=gq[:200], device="cpu")
            path = os.path.join(tmp, f"siann_{metric}.cagra")
            wrote = index.to_cagra(path, version=fmt)
            truth = siann.Index(g, metric).search(gq[200:], K).indices
            width = max(index._ivf.graph.ef, 32)
            found, loaded = cuvs_search(path, gq[200:], width, metric)
            links = index._ivf.graph.links()
            same = np.array_equal(links, cp.asnumpy(cp.asarray(loaded.graph)).astype(np.int64).astype(np.int32))
            print(f"cuVS reads siann's {metric} graph (format {wrote['version']}, degree {wrote['degree']}): links "
                  f"{'as siann wrote them' if same else 'DIFFERENT'}; cuVS's search at width {width}: recall@10 "
                  f"{recall(found, truth):.3f}", flush=True)
            if not same:
                raise AssertionError("cuVS's links differ from siann's")

    @check(f"cuVS {version} returns siann's ids (format 6)")
    def _():
        ids = 2_000_000 + 3 * np.arange(len(g), dtype=np.int64)
        index = siann.Index(np.empty((0, g.shape[1]), np.float32), "l2", recall=0.95, kind="graph",
                            calibration_queries=gq[:200], device="cpu")
        index.add(g, ids=ids)
        path = os.path.join(tmp, "siann_ids.cagra")
        index.to_cagra(path, version=fmt)
        found, _ = cuvs_search(path, gq[200:], 64, "l2")
        ok = bool(np.isin(found, ids).all())
        print(f"cuVS returns siann's ids: all among the ids {ok}", flush=True)
        if not ok:
            raise AssertionError("cuVS returned other ids")

    files = []
    for metric, name in (("l2", "sqeuclidean"), ("ip", "inner_product"), ("cosine", "cosine")):
        @check(f"siann reads cuVS {version}'s {metric} files (format 6)")
        def _():
            import cupy as cp
            from cuvs.neighbors import cagra
            x = rng.standard_normal((2_000, 32), dtype=np.float32)
            built = cagra.build(cagra.IndexParams(metric=name), cp.asarray(x))
            cuvs_links = cp.asnumpy(cp.asarray(built.graph)).astype(np.int64)
            for data in (True, False):
                path = os.path.join(tmp, f"cuvs6_{name}_{'data' if data else 'nodata'}.cagra")
                cagra.save(path, built, include_dataset=data)
                files.append(path)
                read = siann.read_cagra(path)
                same = np.array_equal(read.links.astype(np.int64), cuvs_links)
                vectors = read.vectors is not None and np.array_equal(read.vectors, x)
                print(f"siann reads {os.path.basename(path)} ({os.path.getsize(path):,} bytes): links "
                      f"{'as cuVS built them' if same else 'DIFFERENT'}, vectors "
                      f"{'as given' if vectors else 'absent' if read.vectors is None else 'DIFFERENT'}", flush=True)
                if not same or (data and not vectors):
                    raise AssertionError("siann read other links or vectors than cuVS saved")
                index = siann.Index.from_cagra(path, metric, 0.9, xb=None if data else x, device="cpu")
                print(f"  imported: {index._ivf.graph.links().shape[1]} links per vector", flush=True)
            np.save(os.path.join(tmp, f"cuvs6_{name}_x.npy"), x)
            files.append(os.path.join(tmp, f"cuvs6_{name}_x.npy"))

    if files:
        with zipfile.ZipFile("cuvs_format6.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, os.path.basename(f))
        print(f"cuvs_format6.zip: {len(files)} files: download it from the notebook's output", flush=True)
    return 1 if FAILED else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    raise SystemExit(inner() if a.inner else outer())


if __name__ == "__main__":
    main()
