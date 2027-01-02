"""Writes benchmarks/notebooks/nvidia_cuda.ipynb, for Kaggle's T4 x2: siann's GPU graph search timed on CAGRA graphs
NVIDIA's cuVS built, every question from one session (gpu_timing.py): the rule calibration keeps against the width
alone, siann's CUDA search against its Triton search (both forced, interleaved), and both against cuVS's own search of
the same graph at matched recall.

siann from TestPyPI (--siann-test, a development build of the commit --sha). cuvs_graphs.py builds each dataset's graph
twice with cuVS's defaults (out-degree 64) over the study's rows, both into /tmp (the graphs are not downloaded). Then
one step per dataset, in the order the story needs them, runs gpu_timing.py over both builds, in one process where both
fit the GPU's memory and one process per build where they do not (gpu_timing.builds_per_process: DBpedia and GIST on a
T4), each writing its JSON to /kaggle/working/gpu_timing as it finishes: the output to keep. No CPU work beyond reading
the data (gpu_timing.py calibrates the GPU's search alone and finds the true neighbors by siann's exact search on the
GPU).

    python make_notebook_nvidia_cuda.py --siann-test 4.3.1.dev65 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from cuvs_graphs import EXPECTED
from gpu_timing import builds_per_process
from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("cuvs_export.py", "prepare_dbpedia.py", "cuvs_graphs.py", "datasets.py", "provenance.py", "timing.py",
           "metal_rules_timing.py", "gpu_timing.py", "cuda_probe.py")
DATA = "/tmp/cuvs-data"                  # downloads, outside the output; datasets.py reads them through SIANN_DATA
BUILDS = ("/tmp/cuvs_graphs1", "/tmp/cuvs_graphs2")
OUT = "/kaggle/working/gpu_timing"
T4_BYTES = int(14.56 * 2 ** 30)         # torch.cuda's total memory of a T4 (2027-01-01)
# gpu_timing.py's dataset -> (cuVS's graph, cuvs_graphs.py's dataset, rows x dimensions, minutes estimated). The
# minutes: the session of 2027-01-01 timed two candidates a build in 1-4 minutes a dataset; here about 12 (three widths
# and the rule in CUDA, the width and the rule in Triton, cuVS's two searches at three list sizes), Triton's speed at
# wide beams unmeasured since its kernel changed: padded
TIMED = {"nytimes": ("nytimes-cosine", "nytimes", 8), "glove": ("glove-cosine", "glove", 10),
         "dbpedia": ("dbpedia-cosine", "dbpedia", 12), "gist": ("gist-l2", "gist", 10),
         "music100-ip-as-l2": ("music100-ip-as-l2", "music100", 6), "music100": ("music100-ip", "music100", 6),
         "sift": ("sift-l2", "sift", 5)}


def shape(dataset: str) -> tuple[int, int]:
    n, d = EXPECTED[TIMED[dataset][1]][0]
    return (n, d + 1) if dataset == "music100-ip-as-l2" else (n, d)   # inner product as L2 adds a coordinate


PROBE_MINUTES = 2                        # cuda_probe.py on one build: an estimate, not yet measured
SWEEP_MINUTES = 4                        # its sweep over seven dimensions: an estimate, not yet measured


def steps(version: str, sha: str, datasets: list[str] | None = None, probe: bool = False) -> Steps:
    """The notebook's steps; ``datasets`` (names of TIMED) restricts them, for a rerun of some (their graphs alone built);
    ``probe`` adds the CUDA kernel's probes (cuda_probe.py) to each dataset's first build and its sweep over dimensions
    at the end."""
    timed = {d: v for d, v in TIMED.items() if datasets is None or d in datasets}
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {version!r}", 1)
    assert install != INSTALL
    minutes = 14 + sum(m for _, _, m in timed.values()) + (len(timed) * PROBE_MINUTES + SWEEP_MINUTES if probe else 0)
    s = Steps((minutes + 10) * 60)
    s.md(f"""
# siann's GPU graph search on cuVS's CAGRA graphs: the rules, its CUDA and Triton searches, and cuVS's search

siann {version}. Run on Kaggle (GPU T4 x2, internet on), then Run all: about {minutes} minutes (installing 3;
downloads and cuVS's builds about 10, as in the sessions of 2027-01-01; each dataset's timing estimated and padded:
Triton's speed at wide beams is unmeasured since its kernel changed). Each dataset is a step of its own, writing its JSON
as it finishes, so a failure costs that dataset alone. If Run all stops partway, run the resume cell.
""")
    s.shell("Which GPUs", 0, "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv && free -g && "
            "df -h /tmp /kaggle/working")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=version, sha=sha))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    wanted = {d for _, d, _ in timed.values()}
    data = sorted(wanted - {"dbpedia"})
    if data:
        s.parallel("cuVS's graphs of the smaller datasets, build 1, side by side", 4,
                   [(d, f"python -u cuvs_graphs.py {d} --data {DATA} --out {BUILDS[0]}") for d in data])
    if "dbpedia" in wanted:
        s.shell("DBpedia's graph, build 1 (the largest download)", 5,
                f"python -u cuvs_graphs.py dbpedia --data {DATA} --out {BUILDS[0]}")
    s.parallel("Every dataset's build 2, side by side", 2,
               [(d, f"python -u cuvs_graphs.py {d} --data {DATA} --out {BUILDS[1]}") for d in sorted(wanted)])
    for dataset, (graph, _, m) in timed.items():
        n, d = shape(dataset)
        files = [f"{b}/{graph}.cagra" for b in BUILDS]
        groups = [files] if builds_per_process(n, d, T4_BYTES) == 2 else [[f] for f in files]
        for i, group in enumerate(groups, 1):
            part = "" if len(groups) == 1 else f"-build{i}"
            title = (f"{dataset}: the rules, CUDA against Triton, against cuVS"
                     + ("" if len(groups) == 1 else f" (build {i} alone: both do not fit the GPU's memory)"))
            probing = probe and i == 1
            s.shell(title + (" (and the CUDA kernel's probes)" if probing else ""),
                    (m if len(groups) == 1 else (m + 1) // 2) + (PROBE_MINUTES if probing else 0),
                    f"mkdir -p {OUT} && CUDA_VISIBLE_DEVICES=0 SIANN_DATA={DATA} "
                    f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u gpu_timing.py --dataset {dataset} "
                    f"--cuvs {' '.join(group)} --out {OUT}/{graph}{part}.json"
                    + (f" --probe {OUT}/{graph}-probe.json" if probing else ""))
    if probe:
        s.shell("The CUDA kernel's probes over dimensions 32 to 1,536 (random vectors, a random graph)", SWEEP_MINUTES,
                f"mkdir -p {OUT} && CUDA_VISIBLE_DEVICES=0 python -u cuda_probe.py --sweep --out {OUT}/probe-sweep.json")
    s.shell("What was saved", 0, f"ls -l {OUT}")
    s.summary()
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.3.1.dev65")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    p.add_argument("--datasets", nargs="+", choices=tuple(TIMED), help="only these (a rerun of some)")
    p.add_argument("--probe", action="store_true", help="also the CUDA kernel's probes (cuda_probe.py)")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    s = steps(a.siann_test, a.sha, a.datasets, a.probe)
    out = HERE / "notebooks" / "nvidia_cuda.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
