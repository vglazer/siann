"""The tests' one rule for FAISS (DEVELOPMENT.md, "Tests and linting"): FAISS's computations (searching, adding,
training, building an index) run in a process of their own, as test_hnsw.py's ``faiss_search`` runs them. They start
FAISS's OpenMP runtime, which aborts the whole test run on macOS when PyTorch's has started in the same process (other
tests start it). Reading a FAISS file or index's structure starts neither and may stay in the test's process.

Checked on every platform, though only macOS aborts: a test function that names ``faiss`` (outside strings, so a
script run in a subprocess passes) may not call one of these methods or build a FAISS index."""
import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
COMPUTE = {"search", "range_search", "search_and_reconstruct", "add", "add_with_ids", "train", "search_preassigned"}


def offenses(source: str, name: str) -> list[str]:
    found = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(isinstance(n, ast.Name) and n.id == "faiss" for n in ast.walk(fn)):
            continue
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            attr, owner = call.func.attr, call.func.value
            builds = isinstance(owner, ast.Name) and owner.id == "faiss" and attr.startswith("Index")
            if attr in COMPUTE or builds:
                found.append(f"{name}:{call.lineno} {fn.name}: faiss {'builds an index' if builds else attr}")
    return found


def test_faiss_computes_only_in_a_process_of_its_own():
    found = [o for p in sorted(TESTS.glob("test_*.py")) for o in offenses(p.read_text(encoding="utf-8"), p.name)]
    assert not found, ("FAISS computing in the test's process (run it in a subprocess, as test_hnsw.py's faiss_search "
                       "does): " + "; ".join(found))


def test_the_check_finds_what_it_should():
    in_process = "def test_x():\n    import faiss\n    f = faiss.read_index('a')\n    f.search(q, 10)\n"
    built = "def test_y():\n    import faiss\n    faiss.IndexHNSWFlat(8, 16)\n"
    script = 'SCRIPT = """\nimport faiss\nfaiss.read_index(p).search(q, 1)\n"""\ndef test_z():\n    run(SCRIPT)\n'
    reading = "def test_w():\n    import faiss\n    faiss.vector_to_array(faiss.read_index('a').id_map)\n"
    assert offenses(in_process, "t") == ["t:4 test_x: faiss search"]
    assert offenses(built, "t") == ["t:3 test_y: faiss builds an index"]
    assert offenses(script, "t") == [] and offenses(reading, "t") == []
