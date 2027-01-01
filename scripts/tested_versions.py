"""PLATFORMS.md's table of the versions siann supports, beside the versions installing it accepts, written from the
files that set them, so that the table cannot drift: benchmarks/platforms.json (the one version set every run of
siann's uses: the Mac, the container, CI, the Kaggle and Colab notebooks), uv.lock (every other package, at its exact
version) and pyproject.toml (what installing siann accepts). python/tests/test_platforms.py fails where the table
is not what this writes.

    python scripts/tested_versions.py          # rewrite the table in PLATFORMS.md
"""
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- tested versions: scripts/tested_versions.py writes this table; edit the files it reads -->"
END = "<!-- end of tested versions -->"


def _floor(requirements: list[str], name: str) -> str:
    for r in requirements:
        m = re.match(rf"{re.escape(name)}\s*>=\s*([\w.]+)", r)
        if m:
            return f"{m.group(1)} or later"
    raise ValueError(f"pyproject.toml has no floor for {name}")


def table(root: Path = ROOT) -> str:
    platform = json.loads((root / "benchmarks" / "platforms.json").read_text(encoding="utf-8"))
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"]: p.get("version") for p in lock["package"]}
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps, extras = project["dependencies"], project["optional-dependencies"]
    rust_floor = re.search(r'^rust-version = "([\d.]+)"',
                           (root / "crates" / "siann" / "Cargo.toml").read_text(encoding="utf-8"), re.MULTILINE).group(1)
    cuda = platform["torch_cuda"].removeprefix("cu")
    rows = [
        ("Python", f"{platform['python']}; 3.12 and 3.14 for the wheels' basic functions",
         project["requires-python"].replace(">=", "") + " or later"),
        ("NumPy", locked["numpy"], _floor(deps, "numpy")),
        ("MLX (Apple's GPU)", locked["mlx"], _floor(deps, "mlx")),
        ("PyTorch (NVIDIA GPUs; Apple's GPU through MPS)",
         f"{platform['torch']} (on NVIDIA its CUDA {cuda[:-1]}.{cuda[-1]} build)", _floor(extras["torch"], "torch")),
        ("Triton (siann's NVIDIA kernels)", f"{platform['triton']} (the one PyTorch {platform['torch']} pins)",
         "the one PyTorch pins"),
        ("JAX, TorchTPU (Google's TPUs)", f"{platform['jax']}, {platform['torch_tpu']}",
         f"{_floor(extras['tpu'], 'jax')}, {_floor(extras['tpu'], 'torch_tpu')}"),
        ("cuVS (the NVIDIA plug-in)", platform["cuvs"], "one whose CAGRA files are format 5 or 6 (PLUGINS)"),
        ("Rust (building from source)", platform["rust"], f"{rust_floor} or later"),
    ]
    lines = ["| | Supported | Installable (beyond Supported: untested) |", "| --- | --- | --- |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join([START, *lines, END])


def current(readme: str) -> str:
    s, e = readme.index(START), readme.index(END) + len(END)
    return readme[s:e]


def main() -> None:
    path = ROOT / "PLATFORMS.md"
    readme = path.read_text(encoding="utf-8")
    new = readme.replace(current(readme), table())
    if new != readme:
        path.write_text(new, encoding="utf-8")
    print("PLATFORMS.md: the versions table " + ("rewritten" if new != readme else "already current"))


if __name__ == "__main__":
    sys.exit(main())
