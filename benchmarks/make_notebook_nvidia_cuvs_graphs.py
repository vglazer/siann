"""Writes benchmarks/notebooks/nvidia_cuvs_graphs.ipynb, for Kaggle's T4 x2: CAGRA graphs built by cuVS alone (no
siann installed), with cuVS's defaults, over exactly the vectors of cagra-structure's study graphs (cuvs_graphs.py,
embedded here with the helpers it imports, so that the notebook and the scripts cannot drift apart), for siann to
search beside FAISS's HNSW graphs. The output to keep is /kaggle/working/cuvs_graphs (a .cagra file and a .json
manifest per graph, about 1.5 GB in all).

    python make_notebook_nvidia_cuvs_graphs.py
"""
import json
from pathlib import Path

from notebook_cells import Steps, notebook

HERE = Path(__file__).parent

HEADER = """
# cuVS's CAGRA graphs of the study's datasets

Run on Kaggle (GPU T4 x2, internet on), Run all: about 25 minutes (estimated; see below). siann is not installed.
Each job fetches one dataset (ann-benchmarks; Music-100 from Yandex Disk; DBpedia's Parquet files from Hugging Face,
split as siann's prepare_dbpedia.py splits them), refuses it unless its rows' SHA-256 equals the study's, has cuVS
build its CAGRA graph with its default parameters (out-degree 64; cosine as L2 on normalized rows, inner product, and
Music-100 mapped to L2), checks cuVS's own search against its brute force, and saves the graph without the vectors in
cuVS's own format (26.06's, format 5) with a JSON manifest. Steps are ordered short before long: the five smaller
datasets side by side on both GPUs, then DBpedia alone (the largest download, memory and disk).

**Estimates:** downloads at about 100 MB/s (ann-benchmarks on Kaggle, 2026-12-25): GIST 3.6 GB about 40 s;
Yandex Disk and Hugging Face unmeasured on Kaggle (20 s for Music-100's 400 MB from the Mac; DBpedia 9.5 GB padded
to 5 minutes); cuVS's build of SIFT1M at 64 links 11 s on a T4, the others scaled by rows x dimensions and padded;
reading and splitting on Kaggle's slow CPU (about 4x the Mac) padded. **Risks not in siann's platform notes:**
Kaggle's RAM and /tmp size (DBpedia's split holds about 18 GB of rows at its peak, its files 15.6 GB on disk until
the Parquet files are deleted); Yandex's API from Kaggle. A failed dataset fails its job alone.
"""


def main() -> None:
    s = Steps()
    s.md(HEADER)
    s.shell("Which GPUs and cuVS", 0, "nvidia-smi --query-gpu=index,name,memory.total --format=csv && "
            "python -c 'import cuvs, cupy; print(\"cuVS\", cuvs.__version__, \"CuPy\", cupy.__version__)' && "
            "free -g && df -h /tmp /kaggle/working")
    for name in ("cuvs_export.py", "prepare_dbpedia.py", "cuvs_graphs.py"):
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.parallel("Five datasets, side by side", 10,
               [(d, f"python -u cuvs_graphs.py {d} --data /tmp/cuvs-data")
                for d in ("gist", "music100", "glove", "sift", "nytimes")])
    s.shell("DBpedia alone", 15, "python -u cuvs_graphs.py dbpedia --data /tmp/cuvs-data")
    s.shell("What was saved", 0, "ls -l /kaggle/working/cuvs_graphs && cat /kaggle/working/cuvs_graphs/*.json")
    out = HERE / "notebooks" / "nvidia_cuvs_graphs.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
