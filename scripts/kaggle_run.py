"""Runs one of siann's generated notebooks on Kaggle and brings its output back: pushed to your account as a private
notebook on a T4 with internet (Kaggle's CLI, `kaggle kernels push`), its status reported every 30 seconds with the
time of day while it runs, its log downloaded and printed when it ends, in order. Needs Kaggle's CLI and your API
token (~/.kaggle); the notebook's run counts against your GPU quota.

    python scripts/kaggle_run.py benchmarks/notebooks/nvidia_check.ipynb [--limit MINUTES] [--queue MINUTES]

The run stops being followed after --limit minutes (Kaggle keeps running it; `kaggle kernels status` tells more). A
run still queued after --queue minutes is deleted (`kaggle kernels delete`: Kaggle's CLI has no stop, and a queued run
uses no GPU time), so that it can be run by hand instead. Every output the run leaves (its log, the notebook's step
logs, results files) is kept in kaggle-output/<notebook>/ beside the notebooks' folder (git-ignored)."""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def kaggle(*args: str) -> str:
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", check=False)
    if r.returncode:
        raise SystemExit(f"kaggle {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("notebook", type=Path)
    p.add_argument("--limit", type=float, default=60, help="minutes to follow the run")
    p.add_argument("--queue", type=float, default=30, help="minutes it may wait queued before it is deleted")
    a = p.parse_args()
    user = re.search(r"username:\s*(\S+)", kaggle("config", "view")).group(1)
    slug = "siann-" + a.notebook.stem.replace("_", "-")
    ref = f"{user}/{slug}"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / a.notebook.name).write_bytes(a.notebook.read_bytes())
        (Path(d) / "kernel-metadata.json").write_text(json.dumps({
            "id": ref, "title": slug, "code_file": a.notebook.name, "language": "python", "kernel_type": "notebook",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}), encoding="utf-8")
        print(f"{stamp()} pushing {a.notebook} as {ref}: {kaggle('kernels', 'push', '-p', d).strip()}", flush=True)
    start, status, began = time.time(), "", None
    while time.time() - start < a.limit * 60:
        time.sleep(30)
        status = kaggle("kernels", "status", ref).strip()
        print(f"{stamp()} {(time.time() - start) / 60:.1f} min: {status}", flush=True)
        if began is None and not re.search(r"queued", status, re.IGNORECASE):
            began = time.time()
            print(f"{stamp()} started after {(began - start) / 60:.1f} min in the queue", flush=True)
        if began is None and time.time() - start > a.queue * 60:
            kaggle("kernels", "delete", "-y", ref)
            print(f"{stamp()} still queued after {a.queue:g} min: deleted {ref}; run the notebook by hand", flush=True)
            sys.exit(3)
        if re.search(r"complete|error|cancel", status, re.IGNORECASE):
            break
    else:
        print(f"{stamp()} still running after {a.limit} min; it goes on on Kaggle: kaggle kernels status {ref}", flush=True)
        sys.exit(2)
    out = a.notebook.resolve().parent.parent / "kaggle-output" / a.notebook.stem
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", ref, "-p", str(out), "-o", "-q")
    print(f"{stamp()} outputs kept in {out}: {sorted(f.name for f in out.iterdir())}", flush=True)
    logs = sorted(out.glob("*.log"))
    for log in logs:
        try:                                       # Kaggle's log: a JSON list of {"stream_name", "time", "data"}
            for entry in json.loads(log.read_text(encoding="utf-8")):
                sys.stdout.write(entry.get("data", ""))
        except json.JSONDecodeError:
            sys.stdout.write(log.read_text(encoding="utf-8", errors="replace"))
    sys.stdout.flush()
    sys.exit(0 if re.search(r"complete", status, re.IGNORECASE) else 1)


if __name__ == "__main__":
    main()
