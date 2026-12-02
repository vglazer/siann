"""Graphs built by mlxvs alone (no siann) and saved as mlxvs saves them (``mlxvs.CagraIndex.save``), for siann's
import of outside graphs: over the cuVS fixtures' vectors (python/tests/cuvs_files/fixture_x.npy, 2,000 Gaussian
vectors of 32 dimensions), by L2 (32 links, float32), inner product (32 links, stored as float16) and cosine
(64 links, so that siann prunes them), written to python/tests/mlxvs_files. Each file's arrays and metadata are
printed. On a Mac with mlxvs (Apple silicon).

    uv run --group bench python mlxvs_export.py
"""
import json
import struct
from pathlib import Path

import mlxvs
import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "python" / "tests" / "mlxvs_files"
CASES = (("mlxvs_l2.safetensors", "l2", 32, "float32"),
         ("mlxvs_ip_float16.safetensors", "inner_product", 32, "float16"),
         ("mlxvs_cosine_64.safetensors", "cosine", 64, "float32"))


def main() -> None:
    x = np.load(ROOT / "python" / "tests" / "cuvs_files" / "fixture_x.npy")
    OUT.mkdir(exist_ok=True)
    print(f"mlxvs {getattr(mlxvs, '__version__', '?')}: {len(x):,} x {x.shape[1]}")
    for name, metric, degree, dtype in CASES:
        index = mlxvs.CagraIndex.build(x, graph_degree=degree, metric=metric, intermediate_graph_degree=2 * degree,
                                       dtype=dtype)
        path = OUT / name
        index.save(str(path))
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        print(f"  {name}: {path.stat().st_size:,} bytes; {header.pop('__metadata__')}; "
              + ", ".join(f"{k} {v['dtype']} {v['shape']}" for k, v in header.items()))


if __name__ == "__main__":
    main()
