"""siann's CAGRA-graph search on NVIDIA GPUs in CUDA: the Metal kernel's design (siann._metal.graph_search)
translated line for line, one warp of 32 threads per query (a block), its best ``width`` candidates kept sorted in
shared memory, a table of computed indices (open addressing, atomic compare-and-swap), each expansion's links 32 at
a time merged in by a bitonic sort across the lanes; the early-termination rules checked before each expansion as
siann's CPU search checks them. Compiled at run time through NVRTC (CuPy's RawModule), so no CUDA code is built into
siann's wheels. Simdgroup operations become warp operations (shuffles, ``__any_sync``), threadgroup memory shared
memory, ``simdgroup_barrier`` ``__syncwarp``. Its threadgroup form only: a search whose kept set and table do not fit
(``graph_metal.wide``) is refused. Takes the same arguments as siann.triton_graph.search."""
from __future__ import annotations

import contextlib
import functools
import warnings

from siann import graph_metal as gm

import numpy as np

COMBINE = {
    "l1": "__device__ __forceinline__ float combine(float a, float q, float x) { return a + fabsf(q - x); }\n",
    "l2": "__device__ __forceinline__ float combine(float a, float q, float x) { float e = q - x; return a + e * e; }\n",
    "linf": "__device__ __forceinline__ float combine(float a, float q, float x) { return fmaxf(a, fabsf(q - x)); }\n",
    "ip": "__device__ __forceinline__ float combine(float a, float q, float x) { return a - q * x; }\n",
}
# the stored rows: float32, float16 (read as its bits and converted), uint8
X_TYPES = {
    "float32": "typedef float xt;\n__device__ __forceinline__ float xf(xt v) { return v; }\n",
    "float16": ("typedef unsigned short xt;\n__device__ __forceinline__ float xf(xt v) "
                "{ float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(v)); return f; }\n"),
    "uint8": "typedef unsigned char xt;\n__device__ __forceinline__ float xf(xt v) { return (float)v; }\n",
}

_HEADER = r"""
#define FULL 0xffffffffu
#define INF __int_as_float(0x7f800000)
__device__ __forceinline__ unsigned wsum(unsigned v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float wsumf(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ unsigned wmin(unsigned v) {
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(FULL, v, o));
    return v;
}
"""

_SEEN = r"""
        if (seen + 32 > HS / 4 * 3) {
            for (unsigned h = tid; h < HS; h += 32) hs[h] = -1;
            __syncwarp();
            for (unsigned i = tid; i < W; i += 32) {
                int v = ki[cur][i];
                if (kd[cur][i] < INF) {
                    unsigned h = ((unsigned)v * 2654435761u) & (HS - 1);
                    while (true) {
                        int e = atomicCAS(&hs[h], -1, v);
                        if (e == -1 || e == v) break;
                        h = (h + 1) & (HS - 1);
                    }
                }
            }
            __syncwarp();
            seen = W;
        }
        if (c >= 0) {
            unsigned h = ((unsigned)c * 2654435761u) & (HS - 1);
            while (true) {
                int e = atomicCAS(&hs[h], -1, c);
                if (e == -1) break;
                if (e == c) { c = -1; break; }                     // computed before, or by another lane now
                h = (h + 1) & (HS - 1);
            }
        }
        { unsigned fresh = wsum(c >= 0 ? 1u : 0u); seen += fresh; ndist += fresh; }
        __syncwarp();
"""

_DIST = r"""
        float cd = INF;
        if (c >= 0) {
            float a = 0.0f;
            const xt *row = x + (size_t)c * XS;
            for (unsigned d = 0; d < D; ++d) a = combine(a, qs[d], xf(row[d]));
            cd = a + 0.0f;
        }
"""

_MERGE = r"""
        {
        float wd = kd[cur][W - 1];
        int wi = ki[cur][W - 1];
        bool ok = c >= 0 && (cd < wd || (cd == wd && c < wi));
        unsigned nok = wsum(ok ? 1u : 0u);
        if (counting && PAT > 0) {
            if (TAUB == 0u) {
                unsigned R = min(max(DEPTH, (unsigned)K), W);
                float rd = kd[cur][R - 1];
                int ri = ki[cur][R - 1];
                if (__any_sync(FULL, ok && (cd < rd || (cd == rd && c < ri)))) util += 1.0f;
            } else {
                unsigned r = 0;
                if (ok) {
                    unsigned lo = 0, hi = W;
                    while (lo < hi) {
                        unsigned m = (lo + hi) / 2;
                        if (kd[cur][m] < cd || (kd[cur][m] == cd && ki[cur][m] < c)) lo = m + 1; else hi = m;
                    }
                    r = lo;
                }
                unsigned okv = ok ? 1u : 0u;
                for (unsigned o = 0; o < 32; ++o) {
                    float od = __shfl_sync(FULL, cd, o);
                    int oi = __shfl_sync(FULL, c, o);
                    unsigned ook = __shfl_sync(FULL, okv, o);
                    if (o < tid && ook != 0u && (od < cd || (od == cd && oi < c))) ++r;
                }
                float wgt = ok && r < W ? expf(-powf((float)r / __uint_as_float(TAUB), __uint_as_float(BETAB))) : 0.0f;
                util += wsumf(wgt);
            }
        }
        if (nok > 0) {
        float sd = ok ? cd : INF;
        int si = ok ? c : 0x7FFFFF00 + (int)tid;
        for (unsigned size = 2; size <= 32; size <<= 1) {
            for (unsigned stride = size / 2; stride > 0; stride >>= 1) {
                float od = __shfl_xor_sync(FULL, sd, stride);
                int oi = __shfl_xor_sync(FULL, si, stride);
                bool other_less = od < sd || (od == sd && oi < si);
                bool up = (tid & size) == 0, lower = (tid & stride) == 0;
                if (lower == up ? other_less : !other_less) { sd = od; si = oi; }
            }
        }
        cs_d[tid] = sd;
        cs_i[tid] = si;
        __syncwarp();
        unsigned nxt = 1 - cur;
        if (tid < nok) {
            unsigned lo = 0, hi = W;
            while (lo < hi) {
                unsigned m = (lo + hi) / 2;
                if (kd[cur][m] < sd || (kd[cur][m] == sd && ki[cur][m] < si)) lo = m + 1; else hi = m;
            }
            if (lo + tid < W) { kd[nxt][lo + tid] = sd; ki[nxt][lo + tid] = si; kf[nxt][lo + tid] = 0; }
        }
        for (unsigned i = tid; i < W; i += 32) {
            float di = kd[cur][i];
            int ii = ki[cur][i];
            unsigned lo = 0, hi = nok;
            while (lo < hi) {
                unsigned m = (lo + hi) / 2;
                if (cs_d[m] < di || (cs_d[m] == di && cs_i[m] < ii)) lo = m + 1; else hi = m;
            }
            if (i + lo < W) { kd[nxt][i + lo] = di; ki[nxt][i + lo] = ii; kf[nxt][i + lo] = kf[cur][i]; }
        }
        __syncwarp();
        cur = nxt;
        }
        }
"""

_HEAD = r"""
extern "C" __global__ void graph_beam(const float *q, const xt *x, const int *links, const int *entries, int *out,
                                      unsigned *work, unsigned Q, unsigned W, unsigned ITERS, unsigned E,
                                      unsigned KR, unsigned STOPB, unsigned PAT, unsigned DEPTH, unsigned TAUB,
                                      unsigned BETAB, unsigned EPSB) {
    const unsigned l = blockIdx.x, tid = threadIdx.x;
    if (l >= Q) return;
    __shared__ float kd[2][WMAX];
    __shared__ int ki[2][WMAX];
    __shared__ unsigned char kf[2][WMAX];
    __shared__ float cs_d[32];
    __shared__ int cs_i[32];
    __shared__ int hs[HS];
    __shared__ float qs[D];
    unsigned cur = 0, seen = 0;
    unsigned hops = 0, ndist = 0, stalled = 0;
    bool counting = false;
    float util = 0.0f;
    for (unsigned d = tid; d < D; d += 32) qs[d] = q[(size_t)l * D + d];
    for (unsigned i = tid; i < W; i += 32) { kd[0][i] = INF; ki[0][i] = 0x7FFFFFFF; kf[0][i] = 1; }
    for (unsigned h = tid; h < HS; h += 32) hs[h] = -1;
    __syncwarp();
    for (unsigned e0 = 0; e0 < E; e0 += 32) {
        int c = e0 + tid < E ? entries[e0 + tid] : -1;
"""

_STEP = r"""
    }
    for (unsigned it = 0; it < ITERS; ++it) {
        unsigned first = W;
        for (unsigned i = tid; i < W; i += 32) if (kf[cur][i] == 0 && kd[cur][i] < INF) { first = i; break; }
        first = wmin(first);
        if (first >= W) break;
        if (PAT > 0 && stalled >= PAT) break;
        if (STOPB != 0u && KR <= W) {
            float kth = kd[cur][KR - 1];
            if (kth < INF && kth > 0.0f && kd[cur][first] > __uint_as_float(STOPB) * kth) break;
        }
        counting = true;
        util = 0.0f;
        ++hops;
        int parent = ki[cur][first];
        __syncwarp();
        if (tid == 0) kf[cur][first] = 1;
        __syncwarp();
        for (unsigned g0 = 0; g0 < DEG; g0 += 32) {
        int c = g0 + tid < DEG ? links[(size_t)parent * DEG + g0 + tid] : -1;
"""

_TAIL = r"""
        }
        if (PAT > 0) stalled = util > (TAUB == 0u ? 0.5f : __uint_as_float(EPSB)) ? 0 : stalled + 1;
    }
    for (unsigned a = tid; a < K; a += 32) out[(size_t)l * K + a] = kd[cur][a] < INF ? ki[cur][a] : -1;
    if (tid == 0) { work[l * 2] = hops; work[l * 2 + 1] = ndist; }
}
"""


def source(metric: str, x_type: str, d: int, k: int, wmax: int, hs: int, deg: int, xs: int | None = None) -> str:
    """The kernel's CUDA source for these compile-time sizes (as the Metal kernel's template arguments); ``xs`` the
    stored rows' stride (their coordinates, ``d`` and any padding: the NVIDIA rows are padded for the Triton kernel,
    siann.triton_graph.device_rows), ``d`` by default."""
    defines = (f"#define D {d}u\n#define XS {d if xs is None else xs}u\n#define K {k}\n#define WMAX {wmax}\n"
               f"#define HS {hs}u\n#define DEG {deg}u\n")
    body = _HEAD + _SEEN + _DIST + _MERGE + _STEP + _SEEN + _DIST + _MERGE + _TAIL
    return defines + X_TYPES[x_type] + COMBINE[metric] + _HEADER + body


@functools.cache
def _kernel(metric: str, x_type: str, d: int, k: int, wmax: int, hs: int, deg: int, xs: int):
    import cupy as cp
    with _cupy_quiet():
        return cp.RawModule(code=source(metric, x_type, d, k, wmax, hs, deg, xs),
                            options=("--std=c++14",)).get_function("graph_beam")


@contextlib.contextmanager
def _cupy_quiet():
    """CuPy's compile cache opens its files without naming an encoding (CuPy 14.0.1): the EncodingWarning is CuPy's,
    not siann's, though Python attributes it to this module (the nearest Python frame). Compiling happens at the first
    launch too, so both are wrapped."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EncodingWarning)
        yield


def _x_type(x) -> str:
    return {"torch.float32": "float32", "torch.float16": "float16", "torch.uint8": "uint8"}[str(x.dtype)]


def fits(width: int, d: int) -> bool:
    """Whether this kernel searches ``width`` wide at ``d`` dimensions: its kept set and table in shared memory
    (the Metal kernel's threadgroup form; graph_metal.wide)."""
    return not gm.wide(width, d)


def search(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, count: int | None = None,
           rules: tuple | None = None, work: bool = False):
    """Each query's k nearest rows of x found (int64, nearest first; -1 where fewer), ``width`` candidates wide over
    ``links`` (n x degree int32, torch on CUDA) from ``ent`` (int32: graph_metal.entries, or cuVS's starts, more
    than the width, the nearest ``width`` kept); ``rules`` as siann's CPU core takes them; ``work``: also each
    query's expansions and distances computed, (nq, 2) int64. As siann.triton_graph.search."""
    nq, d = q.shape
    deg = int(links.shape[1])
    gm._check(width, k, deg, d)
    if gm.wide(width, d):
        raise ValueError(f"width {width} at {d} dimensions does not fit in shared memory (this kernel's form only)")
    if int(x.shape[1]) < d:
        raise ValueError(f"the rows have {int(x.shape[1])} coordinates, the queries {d}")
    import cupy as cp
    import torch
    if nq == 0:
        empty = np.empty((0, k), dtype=np.int64)
        return (empty, np.empty((0, 2), dtype=np.int64)) if work else empty
    w = gm.wmax(width)
    h = gm.hs(w, d)
    kern = _kernel(metric, _x_type(x), d, k, w, h, deg, int(x.shape[1]))
    qt = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(x.device)
    out = torch.empty(nq * k, dtype=torch.int32, device=x.device)
    done = torch.empty(nq * 2, dtype=torch.int32, device=x.device)
    e = ent if ent.dtype == torch.int32 else ent.to(torch.int32)
    u = np.uint32
    sizes = gm.rule_sizes(k, rules)
    args = [cp.from_dlpack(t) for t in (qt, x, links, e, out, done)]
    args += [u(nq), u(width), u(10 * w), u(width if count is None else count), *(u(s) for s in sizes)]
    torch.cuda.synchronize()                             # PyTorch's copies done before CuPy's stream reads them
    with _cupy_quiet():
        kern((nq,), (32,), tuple(args))
    cp.cuda.get_current_stream().synchronize()
    found = out.cpu().numpy().astype(np.int64).reshape(nq, k)
    return (found, done.cpu().numpy().astype(np.int64).reshape(nq, 2)) if work else found
