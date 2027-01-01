"""Writes benchmarks/notebooks/nvidia_release.ipynb, for Kaggle with a T4 GPU (or Colab): a release candidate's NVIDIA
checks and measurements, in order of what the release needs, each step reporting as it goes so that a session cut
short keeps what finished. siann from TestPyPI (--siann-test, a development build such as 4.0.0.dev3), FAISS's GPU
package and cuVS (where missing); then:

1. siann's tests that need an NVIDIA GPU or cuVS (test_torch_nvidia.py, test_cuvs.py, test_cuvs_entries.py), then
   its whole test suite, from the repository at the build's commit (--sha), fetched whole (the tests read its docs,
   examples and benchmarks; the whole suite runs after the release's short checks);
2. siann's graphs carried to cuVS and FAISS, read and searched there (nvidia_files.py);
3. the early-termination rules on Triton, timed, where calibration keeps one: GloVe-100 (nvidia_degree_rules.py;
   SIFT1M, which keeps none, was timed on 2026-12-23, nvidia_release_t4.txt);
4. cuVS's graph searched by cuVS and by siann, from cuVS's starting nodes, timed, on SIFT1M and GloVe-100
   (nvidia_three_way.py);
5. cuVS's file format 6 against a real cuVS (26.08 on), installed apart from the session's (nvidia_format6.py;
   cuvs_format6.zip, siann's fixtures for it, to download).
A last step lists every step's outcome.

The scripts are embedded, so that the notebook and the scripts cannot drift apart.

    python make_notebook_nvidia_release.py --siann-test 4.0.0.dev3 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py", "nvidia_three_way.py",
           "nvidia_files.py", "nvidia_format6.py")
TESTS = ("test_torch_nvidia.py", "test_cuda_graph.py", "test_cuvs.py", "test_cuvs_entries.py")

SELF_CHECK = '''
# this notebook is for siann {version}, built from {sha:.12}: an older copy (or one edited by hand) stops here
if siann.__version__ != {version!r}:
    raise RuntimeError(f"this notebook expects siann {version} and got {{siann.__version__}}: import the notebook "
                       "again (benchmarks/notebooks/nvidia_release.ipynb at the commit it was generated from)")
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
    """Refuses to write a notebook for a build that does not exist, or that is not the commit's: the version must be
    on TestPyPI with a Linux x86-64 wheel (what Kaggle installs), the commit on GitHub, given in full (the notebook
    fetches its tests), and the build made from that commit (release.yml's run of that number)."""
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
    # and the build is that commit's: its number is the release workflow's run number (VERSION.devRUN, release.yml),
    # whose run says what it built (2026-12-26: a notebook was generated for dev40, built from ec20ebe, with 2a1fae5's
    # tests, because TestPyPI's "latest version" lagged behind dev41)
    run = int(version.rsplit("dev", 1)[1]) if "dev" in version else None
    if run is not None:
        url = "https://api.github.com/repos/vglazer/siann/actions/workflows/release.yml/runs?per_page=100"
        with urllib.request.urlopen(url, timeout=30) as r:
            runs = {x["run_number"]: x["head_sha"] for x in json.load(r)["workflow_runs"]}
        if run not in runs:
            raise SystemExit(f"no release.yml run number {run} among the last 100 runs: cannot tell what siann "
                             f"{version} was built from")
        if runs[run] != sha:
            raise SystemExit(f"siann {version} was built from {runs[run][:12]}, not {sha[:12]}: give that build's "
                             "commit, or the build of this commit")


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
# siann {a.siann_test} on an NVIDIA GPU: tests, files carried to cuVS and FAISS, the rules timed, cuVS, format 6

Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all: about 45-50 minutes (at most about 70:
the timed steps stop themselves within their budgets), every step needed, in order of what a session cut short would
lose. Each step prints as it goes, and the last one lists every step's outcome: copy the whole output back, and
download `cuvs_format6.zip` (step "cuVS's format 6") from the output panel where that step made it.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(
        version=a.siann_test, sha=a.sha))
    s.code("Fetch siann's repository at the build's commit", 0, TESTS_FETCH.format(sha=a.sha))
    s.shell("siann's NVIDIA tests", 2, "python -m pytest -v -p no:cacheprovider "
            + " ".join(f"siann-src/*/python/tests/{t}" for t in TESTS))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    # in order of what a session cut short would lose: the release's short checks first, then its long ones, then
    # the paper's measurements
    s.shell("siann's graphs read by cuVS and FAISS", 3, "python -u nvidia_files.py --n 200000")
    s.shell("cuVS's format 6, against a newer cuVS installed apart", 4, "python -u nvidia_format6.py")
    s.shell("The rules on Triton, timed (GloVe-100)", 10,
            "python -u nvidia_degree_rules.py --dataset glove --n 1200000 --budget 1200")
    # the quickstart in a process of its own: in the suite's process it ran out of GPU memory while pytest held 11 GiB
    # of the T4's (2026-12-24)
    s.shell("siann's whole test suite, the quickstart apart", 12, "python -m pytest -v -p no:cacheprovider "
            "siann-src/*/python/tests -k 'not test_quickstart_runs'")
    s.shell("The quickstart, in a process of its own", 2, "python -m pytest -v -p no:cacheprovider "
            "siann-src/*/python/tests/test_quickstart.py::test_quickstart_runs")
    s.shell("cuVS's graph: cuVS's search against siann's (SIFT1M)", 5,
            "python -u nvidia_three_way.py --n 1000000 --budget 600")
    s.shell("cuVS's graph: cuVS's search against siann's (GloVe-100)", 8,
            "python -u nvidia_three_way.py --dataset glove --n 1200000 --budget 900")
    s.summary()
    out = HERE / "notebooks" / "nvidia_release.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
