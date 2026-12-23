"""Writes benchmarks/colab/nvidia_release.ipynb, for Kaggle with a T4 GPU (or Colab): a release candidate's NVIDIA
checks and measurements, in order of what the release needs, each step reporting as it goes so that a session cut
short keeps what finished. siann from TestPyPI (--siann-test, a development build such as 4.0.0.dev3), FAISS's GPU
package and cuVS (where missing); then:

1. siann's tests that need an NVIDIA GPU or cuVS (test_torch_nvidia.py, test_cuvs.py, test_cuvs_entries.py), from
   the repository at the build's commit (--sha), fetched whole (the tests read its docs, examples and benchmarks);
2. siann's graphs carried to cuVS and FAISS, read and searched there (nvidia_files.py);
3. graphs cuVS writes itself, for siann's test fixtures (cuvs_export.py; cuvs_export.zip, to download);
4. Triton at 32 and 64 links, and with the rules against without, timed (nvidia_degree_rules.py);
5. cuVS's graph searched by cuVS and by siann, from cuVS's starting nodes, timed (nvidia_three_way.py);
6. 4 and 5 on GloVe-100 too, and siann's whole test suite.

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

SELF_CHECK = '''
# this notebook is for siann {version}, built from {sha:.12}: an older copy (or one edited by hand) stops here
if siann.__version__ != {version!r}:
    raise RuntimeError(f"this notebook expects siann {version} and got {{siann.__version__}}: import the notebook "
                       "again (benchmarks/colab/nvidia_release.ipynb at the commit it was generated from)")
print("siann {version} as this notebook expects (built from {sha:.12})", flush=True)
'''

TESTS_FETCH = '''
# siann's repository at the build's commit: its tests, and the files they read (docs, examples, benchmarks)
import io
import tarfile
import urllib.request

SHA = {sha!r}
with urllib.request.urlopen(f"https://codeload.github.com/vglazer/siann/tar.gz/{{SHA}}", timeout=120) as r:
    data = r.read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    try:
        t.extractall("siann-src", filter="data")
    except TypeError:                         # a Python without tarfile's filters (before 3.12)
        t.extractall("siann-src")
tests = next(Path("siann-src").iterdir()) / "python" / "tests"
print(f"siann's repository at {{SHA[:12]}}: {{len(list(tests.glob('test_*.py')))}} test files in {{tests}}", flush=True)
'''


def check_build(version: str, sha: str) -> None:
    """Refuses to write a notebook for a build that does not exist: the version must be on TestPyPI with a Linux
    x86-64 wheel (what Kaggle installs), and the commit on GitHub, given in full (the notebook fetches its tests)."""
    import urllib.error
    import urllib.request
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise SystemExit(f"--sha must be a full commit (40 hex digits), not {sha!r}")
    try:
        with urllib.request.urlopen(f"https://test.pypi.org/pypi/siann/{version}/json", timeout=30) as r:
            files = [f["filename"] for f in json.load(r)["urls"]]
    except urllib.error.HTTPError as e:
        raise SystemExit(f"siann {version} is not on TestPyPI ({e.code}): build it first (release.yml, wheels "
                         "linux-x86_64)") from e
    if not any("manylinux" in f and "x86_64" in f for f in files):
        raise SystemExit(f"siann {version} on TestPyPI has no Linux x86-64 wheel: {files}")
    try:
        urllib.request.urlopen(f"https://api.github.com/repos/vglazer/siann/commits/{sha}", timeout=30).close()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"commit {sha} is not on GitHub ({e.code}): push it first") from e


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev3")
    p.add_argument("--sha", required=True, help="the commit it was built from (its tests are run)")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL
    s = Steps(60 * 60)
    s.md(f"""
# siann {a.siann_test} on an NVIDIA GPU: tests, files carried to cuVS and FAISS, degree, rules, cuVS

Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all: about 65 minutes, every step needed. Each step prints as it goes: copy the whole output back, and download
`cuvs_export.zip` (step "cuVS's own files") from the output panel.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + 'pip("h5py", "pytest")\n' + CUVS + SELF_CHECK.format(
        version=a.siann_test, sha=a.sha))
    s.code("Fetch siann's repository at the build's commit", 0, TESTS_FETCH.format(sha=a.sha))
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
            "python -u nvidia_degree_rules.py --dataset glove --n 1200000 --budget 900")
    s.shell("cuVS's graph: cuVS's search against siann's (GloVe-100)", 10,
            "python -u nvidia_three_way.py --dataset glove --n 1200000 --budget 900")
    s.shell("siann's whole test suite", 15, "python -m pytest -q -p no:cacheprovider siann-src/*/python/tests")
    s.summary()
    out = HERE / "colab" / "nvidia_release.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
