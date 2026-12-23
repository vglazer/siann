"""Writes benchmarks/colab/nvidia_release.ipynb, for Kaggle with a T4 GPU (or Colab): a release candidate's NVIDIA
checks and measurements, in order of what the release needs, each step reporting as it goes so that a session cut
short keeps what finished. siann from TestPyPI (--siann-test, a development build such as 4.0.0.dev3), FAISS's GPU
package and cuVS (where missing); then:

1. siann's tests that need an NVIDIA GPU or cuVS (test_torch_nvidia.py, test_cuvs.py, test_cuvs_entries.py), from
   the repository at the build's commit (--sha);
2. siann's graphs carried to cuVS and FAISS, read and searched there (nvidia_files.py);
3. graphs cuVS writes itself, for siann's test fixtures (cuvs_export.py; cuvs_export.zip, to download);
4. Triton at 32 and 64 links, and with the rules against without, timed (nvidia_degree_rules.py);
5. cuVS's graph searched by cuVS and by siann, from cuVS's starting nodes, timed (nvidia_three_way.py);
6. optional: 4 and 5 on GloVe-100 too, and siann's whole test suite.

The scripts are embedded, so that the notebook and the scripts cannot drift apart.

    python make_colab_nvidia_release.py --siann-test 4.0.0.dev3 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from colab_cells import Steps, notebook
from make_colab_nvidia import INSTALL
from make_colab_nvidia_all import CUVS

HERE = Path(__file__).parent
SCRIPTS = ("timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py", "nvidia_three_way.py", "nvidia_files.py",
           "cuvs_export.py")
TESTS = ("test_torch_nvidia.py", "test_cuvs.py", "test_cuvs_entries.py")

TESTS_FETCH = '''
# siann's tests and their fixtures, from the repository at the build's commit
import io
import tarfile
import urllib.request

SHA = {sha!r}
with urllib.request.urlopen(f"https://codeload.github.com/vglazer/siann/tar.gz/{{SHA}}", timeout=120) as r:
    data = r.read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    members = [m for m in t.getmembers() if "/python/tests/" in m.name]
    try:
        t.extractall("siann-src", members=members, filter="data")
    except TypeError:                         # a Python without tarfile's filters (before 3.12)
        t.extractall("siann-src", members=members)
tests = next(Path("siann-src").iterdir()) / "python" / "tests"
print(f"siann's tests at {{SHA[:12]}}: {{len(list(tests.glob('test_*.py')))}} files in {{tests}}", flush=True)
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev3")
    p.add_argument("--sha", required=True, help="the commit it was built from (its tests are run)")
    a = p.parse_args()
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL
    s = Steps(60 * 60)
    s.md(f"""
# siann {a.siann_test} on an NVIDIA GPU: tests, files carried to cuVS and FAISS, degree, rules, cuVS

Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all. The required steps take about 35 minutes;
the optional ones at the end about 30 more. Each step prints as it goes: copy the whole output back, and download
`cuvs_export.zip` (step "cuVS's own files") from the output panel.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + 'pip("h5py", "pytest")\n' + CUVS)
    s.code("Fetch siann's tests", 0, TESTS_FETCH.format(sha=a.sha))
    s.shell("siann's NVIDIA tests", 5, "python -m pytest -q -p no:cacheprovider "
            + " ".join(f"siann-src/*/python/tests/{t}" for t in TESTS))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("siann's graphs read by cuVS and FAISS", 4, "python -u nvidia_files.py --n 200000")
    s.shell("cuVS's own files, for siann's fixtures", 5, "python -u cuvs_export.py --n 200000")
    s.shell("Triton at 32 and 64 links, with and without the rules (SIFT1M)", 8,
            "python -u nvidia_degree_rules.py --n 1000000 --budget 720")
    s.shell("cuVS's graph: cuVS's search against siann's (SIFT1M)", 6,
            "python -u nvidia_three_way.py --n 1000000 --budget 600")
    s.shell("Triton at 32 and 64 links, with and without the rules (GloVe-100)", 12,
            "python -u nvidia_degree_rules.py --dataset glove --n 1200000 --budget 900", optional=True)
    s.shell("cuVS's graph: cuVS's search against siann's (GloVe-100)", 10,
            "python -u nvidia_three_way.py --dataset glove --n 1200000 --budget 900", optional=True)
    s.shell("siann's whole test suite", 15, "python -m pytest -q -p no:cacheprovider siann-src/*/python/tests",
            optional=True)
    out = HERE / "colab" / "nvidia_release.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
