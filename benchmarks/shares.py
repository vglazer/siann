"""A script's independent units spread over a session's GPUs (Kaggle's two T4s): each job takes a share
(``--share I/N``: every N-th unit from the I-th, so that long and short units spread evenly), saves its results to a
file of its own (jobs side by side never share a file), and a last step merges the shares, failing if one is missing.
notebook_cells.Steps.shares makes the jobs, one per GPU through notebook_run.run_jobs, and the merge step.

Timing is different: the two GPUs are two devices, so a comparison never puts one candidate on one GPU and another on
the other (the cards' difference would read as the candidates'). Each share times every candidate, interleaved in its
own rounds (timing.interleaved), and the results stay per GPU: ``merge_timing`` fails where a share lacks a
candidate, and groups the rest by GPU, to be reported per GPU or pooled only once they agree.

    from shares import mine, save, merge
    for unit in mine(UNITS, args.share): ...; save("coverage", args.share, results)
    results = merge("coverage", 2)
"""
import json
import os
from pathlib import Path

WORK = Path("shares")


def parse(share: str) -> tuple[int, int]:
    """``"I/N"`` as (I, N), 1 <= I <= N."""
    try:
        i, n = (int(part) for part in share.split("/"))
    except ValueError:
        raise ValueError(f"a share is I/N, such as 1/2: not {share!r}") from None
    if not 1 <= i <= n:
        raise ValueError(f"share {share}: I must be from 1 to N")
    return i, n


def mine(units: list, share: str) -> list:
    """This share's units: every N-th from the I-th."""
    i, n = parse(share)
    return units[i - 1::n]


def gpu() -> str:
    """The GPU this job is pinned to (notebook_run.run_jobs sets CUDA_VISIBLE_DEVICES), or "all"."""
    return os.environ.get("CUDA_VISIBLE_DEVICES") or "all"


def _path(name: str, i: int, n: int) -> Path:
    return WORK / f"{name}.{i}-of-{n}.json"


def save(name: str, share: str, results: list[dict]) -> None:
    """This share's results, in a file of its own, with the GPU it ran on."""
    i, n = parse(share)
    WORK.mkdir(exist_ok=True)
    _path(name, i, n).write_text(json.dumps({"share": share, "gpu": gpu(), "results": results}, indent=1),
                                 encoding="utf-8")


def _shares(name: str, n: int) -> list[dict]:
    missing = [i for i in range(1, n + 1) if not _path(name, i, n).exists()]
    if missing:
        raise SystemExit(f"{name}: no results from share {', '.join(f'{i}/{n}' for i in missing)} (did its job finish?)")
    return [json.loads(_path(name, i, n).read_text(encoding="utf-8")) for i in range(1, n + 1)]


def merge(name: str, n: int) -> list[dict]:
    """Every share's results, in share order, each tagged with its GPU; exits naming any share missing."""
    return [{**r, "gpu": s["gpu"]} for s in _shares(name, n) for r in s["results"]]


def merge_timing(name: str, n: int, candidates: list[str], key: str = "candidate") -> dict[str, list[dict]]:
    """Timing results by GPU; exits where a share lacks a candidate (it would compare candidates across devices)."""
    by_gpu: dict[str, list[dict]] = {}
    for s in _shares(name, n):
        timed = {r[key] for r in s["results"]}
        if set(candidates) - timed:
            raise SystemExit(f"{name}: share {s['share']} (GPU {s['gpu']}) did not time "
                             f"{', '.join(sorted(set(candidates) - timed))}: each share times every candidate")
        by_gpu.setdefault(s["gpu"], []).extend(s["results"])
    return by_gpu
