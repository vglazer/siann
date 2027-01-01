# API reference

*Part of the [siann documentation](README.md#documentation). Generated from the docstrings.*

The [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb) shows each of
these in use, and [IMPLEMENTATION](IMPLEMENTATION.md) how siann makes the choices they describe.

**What the API is.** The names below, which `siann` exports (`siann.__all__`), and the arguments and
attributes they document, are siann's API: from 1.0 they change only with a new major version. siann's modules
(`siann.graph_metal`, `siann._cpu` and the rest) are internal and may change in any release. The Rust crate's API
is what [its documentation](https://docs.rs/siann) shows.

## Building and searching

::: siann.Index

::: siann.SearchResult

::: siann.Plan

::: siann.GraphStats

::: siann.GraphTrace

::: siann.METRICS

## Graphs built elsewhere

::: siann.read_cagra

::: siann.CagraGraph

::: siann.convert

## The GPU

::: siann.gpu_available
