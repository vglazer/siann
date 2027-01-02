"""Writes benchmarks/notebooks/nvidia_cuda_dbpedia.ipynb, for Kaggle's T4 x2: DBpedia's part of nvidia_cuda
(make_notebook_nvidia_cuda.py), each build timed in a process of its own. Both builds at once do not fit a T4's memory
(each index keeps a float32 copy of the 990,000 x 1,536 rows for exact search, 5.67 GiB; the session of 2027-01-01 ran
out at the second): build 1 and build 2 of cuVS's graph are each calibrated and timed alone, the width alone against
the rule calibration keeps, interleaved within the build. No CPU work beyond reading the data (--gpu-only).

    python make_notebook_nvidia_cuda_dbpedia.py --siann-test 4.3.1.dev64 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_cuda import DATA, SCRIPTS
from make_notebook_nvidia_release import SELF_CHECK, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
BUILDS = ("/tmp/cuvs_graphs1", "/tmp/cuvs_graphs2")


def steps(version: str, sha: str) -> Steps:
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {version!r}", 1)
    assert install != INSTALL
    s = Steps(25 * 60)
    s.md(f"""
# DBpedia's early-termination rules in siann's CUDA graph search, one build per process

siann {version}. Run on Kaggle (GPU T4 x2, internet on), then Run all: about 17 minutes (DBpedia's download, split and
two cuVS builds about 5, as in the sessions of 2027-01-01; each build's calibration and timing about 4, its build 1
calibrated in 110 s there). Each build of cuVS's graph is calibrated (recall target 0.95, the GPU's search alone) and
timed in a process of its own, the width alone against the rule calibration keeps, interleaved by batch size.
""")
    s.shell("Which GPUs", 0, "nvidia-smi --query-gpu=index,name,memory.total --format=csv && free -g")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=version, sha=sha))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    for i, out in enumerate(BUILDS, 1):
        s.shell(f"DBpedia: cuVS's graph, build {i}", 5 if i == 1 else 1,
                f"python -u cuvs_graphs.py dbpedia --data {DATA} --out {out}")
    for i, out in enumerate(BUILDS, 1):
        s.shell(f"DBpedia, build {i} alone: the width alone against the rule calibration keeps, CUDA", 4,
                f"mkdir -p /kaggle/working/cuda_timing && CUDA_VISIBLE_DEVICES=0 SIANN_DATA={DATA} "
                f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u metal_rules_timing.py --gpu-only "
                f"--dataset dbpedia --cuvs {out}/dbpedia-cosine.cagra "
                f"| tee /kaggle/working/cuda_timing/dbpedia-cosine-build{i}.txt")
    s.summary()
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    s = steps(a.siann_test, a.sha)
    out = HERE / "notebooks" / "nvidia_cuda_dbpedia.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
