"""siann's command line: ``python -m siann convert SOURCE TARGET`` carries a graph between FAISS's and cuVS's formats
(siann.convert)."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m siann", description="siann's command line")
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("convert", help="carry a graph between FAISS's and cuVS's formats, without an index",
                            description="Converts a FAISS HNSW file or a cuVS CAGRA file to either format "
                                        "(siann.convert): no recall target, no calibration.")
    c.add_argument("source", help="a FAISS HNSW file or a cuVS CAGRA file")
    c.add_argument("target", help="the file to write (.faiss or .index: FAISS's; .cagra: cuVS's; else --to)")
    c.add_argument("--to", choices=("faiss", "cagra"), help="the format to write, where the name does not say")
    c.add_argument("--degree", type=int, help="prune the graph to this many links per vector (16, 32, 64, 128)")
    c.add_argument("--xb", help="the vectors (a .npy file, in the graph's order), for a cuVS file saved without them")
    c.add_argument("--version", type=int, help="cuVS's format to write (4, 5 or 6; default 6)")
    c.add_argument("--ef-search", type=int, help="FAISS's search width to write (default: the source's, else 16)")
    c.add_argument("--dtype", choices=("float32", "float16", "int8", "uint8"),
                   help="the vectors' type to write (default: the source's where the target holds it, else float32)")
    a = parser.parse_args(argv)
    import numpy as np

    from ._convert import convert
    try:
        out = convert(a.source, a.target, to=a.to, graph_degree=a.degree,
                      xb=None if a.xb is None else np.load(a.xb, mmap_mode="r"), version=a.version,
                      ef_search=a.ef_search, dtype=a.dtype)
    except (ValueError, TypeError, OSError) as e:
        print(f"siann convert: {e}", file=sys.stderr)
        return 1
    for key, value in out.items():
        if value is not None:
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
