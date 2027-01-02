"""Writes benchmarks/notebooks/nvidia_cuda.ipynb, for Kaggle's T4 x2: the early-termination rules timed in siann's
CUDA graph search on CAGRA graphs NVIDIA's cuVS built, and cuVS's own search saved query by query on those graphs.

siann from TestPyPI (--siann-test, a development build of the commit --sha). cuvs_graphs.py builds each dataset's
graph with cuVS's defaults (out-degree 64) over the study's rows, twice for the datasets timed (one build per T4, the
second into /tmp: only the first is downloaded), the first with cuVS's single-CTA search of 1,000 queries saved at
several list sizes (``--searches``). Then metal_rules_timing.py (device-neutral: it searches through siann's GPU
graph search, which on NVIDIA is the CUDA kernel) times, per dataset, the width alone against the rule calibration
keeps at the GPU's own width, both builds, in interleaved rounds by batch size, on the first T4. The output to keep is
/kaggle/working/cuvs_graphs (the graphs, their manifests and cuVS's searches) and /kaggle/working/cuda_timing.

    python make_notebook_nvidia_cuda.py --siann-test 5.0.0.dev60 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("cuvs_export.py", "prepare_dbpedia.py", "cuvs_graphs.py", "datasets.py", "provenance.py", "timing.py",
           "metal_rules_timing.py")
DATA = "/tmp/cuvs-data"                  # downloads, outside the output; datasets.py reads them through SIANN_DATA
OUT1, OUT2 = "/kaggle/working/cuvs_graphs", "/tmp/cuvs_graphs2"
# the datasets timed, in the order the story needs them (largest saving first, DBpedia, the largest, last), each with
# its graph's name and minutes estimated (metal_rules_timing.py's Mac runs, 1-4 minutes a graph; --gpu-only: no CPU
# calibration, so Kaggle's slower CPU matters little; the T4 unmeasured for this, so padded)
TIMED = {"nytimes": ("nytimes-cosine", 3), "glove": ("glove-cosine", 4), "gist": ("gist-l2", 5),
         "sift": ("sift-l2", 3), "dbpedia": ("dbpedia-cosine", 6)}
BATCHES = {"gist": " --batches 1 100 1000"}   # GIST has 2,000 queries, 1,000 of them held out


def steps(version: str, sha: str) -> Steps:
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {version!r}", 1)
    assert install != INSTALL
    s = Steps(45 * 60)
    s.md(f"""
# The early-termination rules in siann's CUDA graph search, on cuVS's CAGRA graphs

siann {version}. Run on Kaggle (GPU T4 x2, internet on), then Run all: about 40 minutes (the downloads and cuVS's
builds measured in the session of 2027-01-01, 6 minutes, padded; each timing from its Mac run, padded: unmeasured on
a T4). No CPU work beyond reading the data: calibration tunes the GPU's search alone, and the true neighbors come from
siann's exact search on the GPU (metal_rules_timing.py --gpu-only). cuVS builds each dataset's graph with its defaults over the study's rows (checked by hash),
saves it, and saves its own single-CTA search of 1,000 queries; the datasets timed get a second build on the other
T4. siann then reads both builds (`Index.from_cagra`), calibrates each (recall target 0.95), and times the width alone
against the rule it keeps, on the first T4, interleaved by batch size. If Run all stops partway, run the resume cell.
""")
    s.shell("Which GPUs", 0, "nvidia-smi --query-gpu=index,name,memory.total --format=csv && free -g && "
            "df -h /tmp /kaggle/working")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=version, sha=sha))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.parallel("cuVS's graphs of five datasets with its searches saved, side by side", 4,
               [(d, f"python -u cuvs_graphs.py {d} --data {DATA} --out {OUT1} --searches")
                for d in ("gist", "music100", "glove", "sift", "nytimes")])
    s.shell("DBpedia's graph alone (the largest download and memory)", 5,
            f"python -u cuvs_graphs.py dbpedia --data {DATA} --out {OUT1} --searches")
    s.parallel("A second build of each dataset timed, side by side (into /tmp: not downloaded)", 4,
               [(d, f"python -u cuvs_graphs.py {d} --data {DATA} --out {OUT2}") for d in TIMED])
    for d, (graph, minutes) in TIMED.items():
        s.shell(f"{d}: the width alone against the rule calibration keeps, CUDA, both builds", minutes,
                f"mkdir -p /kaggle/working/cuda_timing && CUDA_VISIBLE_DEVICES=0 SIANN_DATA={DATA} "
                f"python -u metal_rules_timing.py --gpu-only --dataset {d} --cuvs {OUT1}/{graph}.cagra {OUT2}/{graph}.cagra"
                f"{BATCHES.get(d, '')} | tee /kaggle/working/cuda_timing/{graph}.txt")
    s.shell("What was saved", 0, f"ls -l {OUT1} /kaggle/working/cuda_timing")
    s.summary()
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 5.0.0.dev60")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    s = steps(a.siann_test, a.sha)
    out = HERE / "notebooks" / "nvidia_cuda.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
