"""The Metal kernels, written once for both GPU backends.

Each kernel is a body of Metal statements plus how it names its thread positions. For MLX
(`mx.fast.metal_kernel`) the positions are MLX's built-in names; for PyTorch (`torch.mps.compile_shader`)
they are declared in the kernel's signature. The bodies are the same text for both, so the two backends
run the same arithmetic in the same order.

Sizes that only bound loops (how many queries, vectors in a row, probes) are read at run time from a
small `sz` buffer, so a new batch size does not compile a new kernel. Sizes that set the length of an
array in registers or threadgroup memory (k, threads per query) or that a loop is better unrolled for
(the dimension, D) are compile-time constants: MLX template arguments, PyTorch `constexpr` constants.
"""

# How each metric folds one coordinate pair (q, x) into a running distance a, as a Metal header.
# Inner product ("ip") is negated, so that, as for the distances, smaller is nearer.
COMBINE = {
    "l1": "inline float combine(float a, float q, float x) { return a + metal::abs(q - x); }\n",
    "l2": "inline float combine(float a, float q, float x) { float e = q - x; return a + e * e; }\n",
    "linf": "inline float combine(float a, float q, float x) { return metal::max(a, metal::abs(q - x)); }\n",
    "ip": "inline float combine(float a, float q, float x) { return a - q * x; }\n",
}

# The insertions below shift a sorted best-K array held in registers. Unrolled, each step indexes those arrays at
# a position known only at run time, and the Metal compiler's time and memory grow steeply with K: past K = 20 some
# kernels (by metric) took minutes and tens of GB to compile. Above K = 16 the insertion loop is therefore not
# unrolled; at 16 and below it is, as the list-major scan is faster so. K is a compile-time constant, so only one
# of the two loops is compiled.


def _by_k(loop: str) -> str:
    """The insertion ``loop`` (a while statement, at its indentation), unrolled by the compiler for K up to 16 and
    not above."""
    ind = loop[:len(loop) - len(loop.lstrip())]
    body = loop.strip("\n")
    inner = "\n".join("    " + line for line in body.split("\n"))
    return (f"{ind}if (K <= 16) {{\n{inner}\n{ind}}} else {{\n{ind}    _Pragma(\"clang loop unroll(disable)\")\n"
            f"{inner}\n{ind}}}\n")


_KEEP_BEST = """
    float best[K];
    int where[K];
    for (int a = 0; a < int(K); ++a) { best[a] = INFINITY; where[a] = -1; }
"""
_INSERT = """
        if (v < best[K - 1]) {
            int p = int(K) - 1;
""" + _by_k("""            while (p > 0 && best[p - 1] > v) { best[p] = best[p - 1]; where[p] = where[p - 1]; --p; }""") + """            best[p] = v;
            where[p] = int(j);
        }
"""
_WRITE = """
    for (int a = 0; a < int(K); ++a) {
        out_val[(i * T + t) * K + a] = best[a];
        out_idx[(i * T + t) * K + a] = where[a];
    }
"""

# Thread positions, by layout: (MLX prologue, PyTorch signature attributes, PyTorch prologue).
POSITIONS = {
    # a 2-D grid: x the thread within a query (t), y the query (i)
    "grid": ("    uint t = thread_position_in_grid.x;\n    uint i = thread_position_in_grid.y;\n",
             "uint2 pos [[thread_position_in_grid]]",
             "    uint t = pos.x, i = pos.y;\n"),
    # 2-D threadgroups of 16 x 16 threads over a tiled matrix
    "tile": (("    uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
              "    uint gx = threadgroup_position_in_grid.x, gy = threadgroup_position_in_grid.y;\n"),
             "uint2 tpos [[thread_position_in_threadgroup]], uint2 gpos [[threadgroup_position_in_grid]]",
             "    uint tx = tpos.x, ty = tpos.y, gx = gpos.x, gy = gpos.y;\n"),
    # 1-D threadgroups: l the group, tid the thread within it
    "group": ("    uint l = threadgroup_position_in_grid.x;\n    uint tid = thread_position_in_threadgroup.x;\n",
              "uint l [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]",
              ""),
}


class Kernel:
    """A kernel's text for both backends. ``inputs`` and ``outputs`` are (name, Metal element type);
    ``sizes`` are the run-time sizes, read from ``sz`` in that order."""

    def __init__(self, name: str, inputs, outputs, sizes, positions: str, body: str):
        self.name, self.inputs, self.outputs, self.sizes = name, inputs, outputs, sizes
        self.positions, self.body = positions, body

    def _sizes(self) -> str:
        return "".join(f"    const uint {s} = sz[{n}];\n" for n, s in enumerate(self.sizes))

    def mlx_source(self) -> str:
        return POSITIONS[self.positions][0] + self._sizes() + self.body

    def torch_source(self) -> str:
        params = [f"device const {t}* {n}" for n, t in self.inputs] + ["device const uint* sz"]
        params += [f"device {t}* {n}" for n, t in self.outputs] + [POSITIONS[self.positions][1]]
        return (f"kernel void {self.name}({', '.join(params)}) {{\n" + POSITIONS[self.positions][2]
                + self._sizes() + self.body + "}\n")


# The k smallest entries of each of Q rows of N, first stage: each of T threads per row keeps the best K
# of a strided slice in registers.
SELECT = Kernel("select_k", [("dist", "float")], [("out_val", "float"), ("out_idx", "int")], ("N", "Q"), "grid", """
    if (t >= T || i >= Q) return;
""" + _KEEP_BEST + """
    for (uint j = t; j < N; j += T) {
        float v = dist[i * N + j];
""" + _INSERT + """
    }
""" + _WRITE)

# The same first stage for an IVF's candidates: each entry's position in the lists (`idx`, -1 for none) names
# its row (`rows`, read only when two distances are equal, and for the K written); ties are broken by row, as the
# CPU's IVF breaks them, and the rows are written (INT_MAX where a thread found fewer than K).
SELECT_BY_ROW = Kernel("select_k_by_row", [("dist", "float"), ("idx", "int"), ("rows", "int")],
                       [("out_val", "float"), ("out_row", "int")], ("N", "Q"), "grid", """
    if (t >= T || i >= Q) return;
    float best[K];
    int where[K];
    for (int a = 0; a < int(K); ++a) { best[a] = INFINITY; where[a] = -1; }
    for (uint j = t; j < N; j += T) {
        float v = dist[i * N + j];
        if (v > best[K - 1]) continue;
        int p = idx[i * N + j];
        if (p < 0) continue;
        if (v < best[K - 1] || (where[K - 1] >= 0 && rows[p] < rows[where[K - 1]])) {
            int s = int(K) - 1;
""" + _by_k("""            while (s > 0 && (best[s - 1] > v || (best[s - 1] == v && rows[where[s - 1]] > rows[p]))) {
                best[s] = best[s - 1]; where[s] = where[s - 1]; --s;
            }""") + """            best[s] = v;
            where[s] = p;
        }
    }
    for (int a = 0; a < int(K); ++a) {
        out_val[(i * T + t) * K + a] = best[a];
        out_row[(i * T + t) * K + a] = where[a] >= 0 ? rows[where[a]] : 0x7FFFFFFF;
    }
""")

# A tiled L1 (or L-infinity) distance matrix, like a matrix multiply: each threadgroup of 16 x 16 threads
# computes a 64 x 64 block of distances (4 x 4 per thread, in registers), staging 16 dimensions of 64
# queries and 64 base vectors at a time in threadgroup memory, so each base vector is read once per 64
# queries. Padding is zero in both, a difference of 0 that changes neither metric.
TILED = Kernel("tiled", [("q", "float"), ("x", "float")], [("out", "float")], ("N", "Q"), "tile", """
    const uint B = 64, S = 16, R = 4;
    threadgroup float qs[B][S + 1];
    threadgroup float xs[B][S + 1];
    uint col0 = gx * B, row0 = gy * B;
    uint lane = ty * 16 + tx;
    float acc[R][R];
    for (uint a = 0; a < R; ++a) for (uint b = 0; b < R; ++b) acc[a][b] = 0.0f;
    for (uint d0 = 0; d0 < D; d0 += S) {
        for (uint e = lane; e < B * S; e += 256) {
            uint r = e / S, c = e % S;
            uint qi = row0 + r, xi = col0 + r, dd = d0 + c;
            qs[r][c] = (qi < Q && dd < D) ? q[qi * D + dd] : 0.0f;
            xs[r][c] = (xi < N && dd < D) ? x[xi * D + dd] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < S; ++c) {
            float qv[R], xv[R];
            for (uint a = 0; a < R; ++a) { qv[a] = qs[ty * R + a][c]; xv[a] = xs[tx * R + a][c]; }
            for (uint a = 0; a < R; ++a) for (uint b = 0; b < R; ++b) acc[a][b] = combine(acc[a][b], qv[a], xv[b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint a = 0; a < R; ++a) for (uint b = 0; b < R; ++b) {
        uint qi = row0 + ty * R + a, xi = col0 + tx * R + b;
        if (qi < Q && xi < N) out[qi * N + xi] = acc[a][b];
    }
""")

# An IVF scan's best K: positions in the lists (`where`), ordered by distance and, on equal distances, by row of
# the base (`rows`, read only when two distances are equal), as the CPU's IVF orders them, so that which of several
# tied vectors is kept does not depend on the order of the scan.
_IVF_KEEP = _KEEP_BEST
_IVF_INSERT = """
            if (v < best[K - 1] || (v == best[K - 1] && where[K - 1] >= 0 && rows[j] < rows[where[K - 1]])) {
                int s = int(K) - 1;
""" + _by_k("""                while (s > 0 && (best[s - 1] > v || (best[s - 1] == v && rows[where[s - 1]] > rows[j]))) {
                    best[s] = best[s - 1]; where[s] = where[s - 1]; --s;
                }""") + """                best[s] = v;
                where[s] = j;
            }
"""

_SCAN_LOOP = _IVF_KEEP + """
    for (uint p = 0; p < P; ++p) {
        int l = probes[i * P + p];
        for (int j = offsets[l] + int(t); j < offsets[l + 1]; j += int(T)) {
            float v = 0.0f;
            for (uint d = 0; d < D; ++d) { v = combine(v, q[i * D + d], x[uint(j) * D + d]); }
""" + _IVF_INSERT + """
        }
    }
"""


def _ivf_inputs(x_type: str):
    return [("q", "float"), ("x", x_type), ("offsets", "int"), ("probes", "int"), ("rows", "int")]


def scan(x_type: str) -> Kernel:
    """The query-major IVF scan: T threads per query walk its P probed lists, each keeping its best K."""
    return Kernel("ivf_scan", _ivf_inputs(x_type), [("out_val", "float"), ("out_idx", "int")], ("Q", "P"), "grid",
                  "    if (t >= T || i >= Q) return;\n" + _SCAN_LOOP + _WRITE)


def scan_merged(x_type: str) -> Kernel:
    """The query-major scan with the merge inside the kernel: each query's T threads form one threadgroup
    (T a power of two up to 256); each thread's sorted best K goes to threadgroup memory, and the lists are
    merged pairwise in log2(T) steps (on equal distances, the lower row first; an empty slot last), so only K
    results per query are written."""
    return Kernel("ivf_scan_merged", _ivf_inputs(x_type), [("out_val", "float"), ("out_idx", "int")], ("Q", "P"),
                  "grid", _SCAN_LOOP + """
    threadgroup float tv[T * K];
    threadgroup int ti[T * K];
    for (int a = 0; a < int(K); ++a) { tv[t * K + a] = best[a]; ti[t * K + a] = where[a]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = T / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            float mv[K];
            int mi[K];
            uint a0 = t * K, b0 = (t + stride) * K;
            int ia = 0, ib = 0;
            for (int c = 0; c < int(K); ++c) {
                float va = tv[a0 + ia], vb = tv[b0 + ib];
                int pa = ti[a0 + ia], pb = ti[b0 + ib];
                bool left = va < vb || (va == vb && (pb < 0 || (pa >= 0 && rows[pa] < rows[pb])));
                if (left) { mv[c] = va; mi[c] = pa; ++ia; }
                else { mv[c] = vb; mi[c] = pb; ++ib; }
            }
            for (int c = 0; c < int(K); ++c) { tv[a0 + c] = mv[c]; ti[a0 + c] = mi[c]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        for (int a = 0; a < int(K); ++a) { out_val[i * K + a] = tv[a]; out_idx[i * K + a] = ti[a]; }
    }
""")


def list_scan(x_type: str) -> Kernel:
    """The list-major IVF scan: one threadgroup per list, QB of the queries probing it at a time. 256 threads
    = QB queries x LANES lanes; the queries and XB of the list's vectors at a time are staged through
    threadgroup memory S dimensions at a time, so each list vector is read once per QB queries. Each thread
    keeps the best K for its query (on equal distances, the lower row); the output is per (query, probe slot,
    lane)."""
    return Kernel("ivf_list_scan",
                  [("q", "float"), ("x", x_type), ("offsets", "int"), ("pair_ids", "int"), ("list_first", "int"),
                   ("list_count", "int"), ("rows", "int")],
                  [("out_val", "float"), ("out_idx", "int")], ("P",), "group", """
    const uint QB = 16, LANES = 16, XB = 64, S = 16, R = XB / LANES;
    threadgroup float qs[QB][S + 1];
    threadgroup float xs[XB][S + 1];
    uint qa = tid / LANES, lane = tid % LANES;
    int x0 = offsets[l], x1 = offsets[l + 1];
    int first = list_first[l], total = list_count[l];
    for (int c0 = 0; c0 < total; c0 += int(QB)) {
    int start = first + c0, count = min(int(QB), total - c0);
    bool active = int(qa) < count;
    int pair = active ? pair_ids[start + int(qa)] : 0;
""" + _IVF_KEEP + """
    for (int base = x0; base < x1; base += int(XB)) {
        float acc[R];
        for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
        for (uint d0 = 0; d0 < D; d0 += S) {
            for (uint e = tid; e < QB * S; e += 256) {
                uint r = e / S, c = e % S;
                qs[r][c] = (int(r) < count && d0 + c < D) ? q[uint(pair_ids[start + int(r)] / int(P)) * D + d0 + c] : 0.0f;
            }
            for (uint e = tid; e < XB * S; e += 256) {
                uint r = e / S, c = e % S;
                int j = base + int(r);
                xs[r][c] = (j < x1 && d0 + c < D) ? x[uint(j) * D + d0 + c] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < S; ++c) {
                float qv = qs[qa][c];
                for (uint r = 0; r < R; ++r) acc[r] = combine(acc[r], qv, xs[lane + r * LANES][c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < R; ++r) {
            int j = base + int(lane + r * LANES);
            float v = acc[r];
            if (active && j < x1) {
""" + _IVF_INSERT + """
            }
        }
    }
    if (active) {
        for (int a = 0; a < int(K); ++a) {
            out_val[(uint(pair) * LANES + lane) * K + a] = best[a];
            out_idx[(uint(pair) * LANES + lane) * K + a] = where[a];
        }
    }
    }
""")


# How each metric combines the 32 lanes' partial distances of one vector (graph_search's spread form), as a
# Metal header.
LANES = {
    "l1": "inline float lanes(float a) { return metal::simd_sum(a); }\n",
    "l2": "inline float lanes(float a) { return metal::simd_sum(a); }\n",
    "linf": "inline float lanes(float a) { return metal::simd_max(a); }\n",
    "ip": "inline float lanes(float a) { return metal::simd_sum(a); }\n",
}

# The distances of the 32 candidates the lanes hold (c, -1 for none) to the query, spread: one candidate at a
# time, its coordinates spread over the lanes (lane t reads t, t + 32, ...) and summed across them. The reads are
# adjacent, but each candidate waits on a reduction: on an M3 Max 0.29-0.57x _GRAPH_DIST's speed on SIFT1M
# (benchmarks/metal_graph.py --spread).
_GRAPH_DIST_SPREAD = """
        float cd = INFINITY;
        for (uint j = 0; j < 32; ++j) {
            int cj = simd_shuffle(c, j);
            if (cj < 0) continue;                                  // the same for every lane
            float a = 0.0f;
            for (uint r = 0; r < QR; ++r) {
                uint d = tid + r * 32;
                if (d < D) a = combine(a, qr[r], float(x[uint(cj) * D + d]));
            }
            a = lanes(a);
            if (tid == j) cd = a + 0.0f;                          // -0.0 as +0.0: equal distances tie
        }
"""

# The lanes' candidates (cd, c; c < 0 for none, never one already kept) merged into the kept set, which stays
# sorted by (distance, index). Those no nearer than the worst kept are dropped; the rest are sorted across the
# lanes (bitonic, by shuffles) and staged in threadgroup memory; a candidate's place is the kept entries before
# it (a binary search) plus its rank, a kept entry's is its own plus the candidates before it (a binary search
# of the staged ones); those past W drop out.
_GRAPH_MERGE = """
        {
        float wd = kd[cur][W - 1];
        int wi = ki[cur][W - 1];
        bool ok = c >= 0 && (cd < wd || (cd == wd && c < wi));
        uint nok = simd_sum(ok ? 1u : 0u);
        if (counting && PAT > 0) {                                // Terminus: this expansion's progress
            if (TAUB == 0u) {                                     // a step: a node entering the depth nearest
                uint R = metal::min(metal::max(DEPTH, uint(K)), W);
                float rd = kd[cur][R - 1];
                int ri = ki[cur][R - 1];
                if (simd_any(ok && (cd < rd || (cd == rd && c < ri)))) util += 1.0f;
            } else {                                              // decaying weights, by the rank each enters at
                uint r = 0;
                if (ok) {
                    uint lo = 0, hi = W;
                    while (lo < hi) {
                        uint m = (lo + hi) / 2;
                        if (kd[cur][m] < cd || (kd[cur][m] == cd && ki[cur][m] < c)) lo = m + 1; else hi = m;
                    }
                    r = lo;
                }
                uint okv = ok ? 1u : 0u;
                for (uint o = 0; o < 32; ++o) {                   // and the lanes before it, inserted before it
                    float od = simd_shuffle(cd, ushort(o));
                    int oi = simd_shuffle(c, ushort(o));
                    uint ook = simd_shuffle(okv, ushort(o));
                    if (o < tid && ook != 0u && (od < cd || (od == cd && oi < c))) ++r;
                }
                float wgt = ok && r < W
                    ? metal::exp(-metal::pow(float(r) / as_type<float>(TAUB), as_type<float>(BETAB))) : 0.0f;
                util += simd_sum(wgt);
            }
        }
        if (nok > 0) {
        float sd = ok ? cd : INFINITY;
        int si = ok ? c : 0x7FFFFF00 + int(tid);                  // unique keys: the sort has no ties
        for (uint size = 2; size <= 32; size <<= 1) {
            for (uint stride = size / 2; stride > 0; stride >>= 1) {
                float od = simd_shuffle_xor(sd, stride);
                int oi = simd_shuffle_xor(si, stride);
                bool other_less = od < sd || (od == sd && oi < si);
                bool up = (tid & size) == 0, lower = (tid & stride) == 0;
                if (lower == up ? other_less : !other_less) { sd = od; si = oi; }
            }
        }
        cs_d[tid] = sd;
        cs_i[tid] = si;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint nxt = 1 - cur;
        if (tid < nok) {
            uint lo = 0, hi = W;
            while (lo < hi) {
                uint m = (lo + hi) / 2;
                if (kd[cur][m] < sd || (kd[cur][m] == sd && ki[cur][m] < si)) lo = m + 1; else hi = m;
            }
            if (lo + tid < W) { kd[nxt][lo + tid] = sd; ki[nxt][lo + tid] = si; kf[nxt][lo + tid] = 0; }
        }
        for (uint i = tid; i < W; i += 32) {
            float di = kd[cur][i];
            int ii = ki[cur][i];
            uint lo = 0, hi = nok;
            while (lo < hi) {
                uint m = (lo + hi) / 2;
                if (cs_d[m] < di || (cs_d[m] == di && cs_i[m] < ii)) lo = m + 1; else hi = m;
            }
            if (i + lo < W) { kd[nxt][i + lo] = di; ki[nxt][i + lo] = ii; kf[nxt][i + lo] = kf[cur][i]; }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
        }
        }
"""

# Whether the lanes' candidates were computed before (dropped then) or are new (recorded now): an open-addressing
# table of indices in threadgroup memory (HS slots, -1 for empty), filled by atomic compare-and-swap, so that
# lanes holding the same index record it once. A vector computed before is either kept or can never get in again
# (once the kept set is full its worst only improves), so dropping it changes nothing. The table is cleared and
# refilled with the kept indices when three quarters full.
_GRAPH_SEEN = """
        if (seen + 32 > HS / 4 * 3) {
            for (uint h = tid; h < HS; h += 32) atomic_store_explicit(&hs[h], -1, memory_order_relaxed);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < W; i += 32) {
                int v = ki[cur][i];
                if (kd[cur][i] < INFINITY) {
                    uint h = (uint(v) * 2654435761u) & (HS - 1);
                    while (true) {
                        int e = -1;
                        if (atomic_compare_exchange_weak_explicit(&hs[h], &e, v, memory_order_relaxed,
                                                                  memory_order_relaxed) || e == v) break;
                        if (e != -1) h = (h + 1) & (HS - 1);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            seen = W;
        }
        if (c >= 0) {
            uint h = (uint(c) * 2654435761u) & (HS - 1);
            while (true) {
                int e = -1;
                if (atomic_compare_exchange_weak_explicit(&hs[h], &e, c, memory_order_relaxed, memory_order_relaxed)) break;
                if (e == c) { c = -1; break; }                      // computed before, or by another lane now
                if (e != -1) h = (h + 1) & (HS - 1);
            }
        }
        { uint fresh = simd_sum(c >= 0 ? 1u : 0u); seen += fresh; ndist += fresh; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
"""


# The distances of the 32 candidates the lanes hold (c, -1 for none) to the query: each lane computes its own
# candidate's over every coordinate (the query in threadgroup memory), with no reduction across lanes.
_GRAPH_DIST = """
        float cd = INFINITY;
        if (c >= 0) {
            float a = 0.0f;
            for (uint d = 0; d < D; ++d) a = combine(a, qs[d], float(x[uint(c) * D + d]));
            cd = a + 0.0f;
        }
"""


# The kernel's form for beams wider than threadgroup memory holds (graph_search's ``wide``): the kept set and the table
# of computed indices in device memory, each query's own slice of scratch buffers passed as outputs (the kernel
# initializes them), and the query read where it lies; only the 32 candidates being merged stay in threadgroup
# memory. Slower per access, but any width up to MAX_WIDTH at any dimension.
_WIDE = (
    ("    threadgroup float kd[2][WMAX];\n",
     "    device float (*kd)[WMAX] = (device float (*)[WMAX])(kept_d + l * 2 * WMAX);\n"),
    ("    threadgroup int ki[2][WMAX];\n",
     "    device int (*ki)[WMAX] = (device int (*)[WMAX])(kept_i + l * 2 * WMAX);\n"),
    ("    threadgroup uchar kf[2][WMAX];\n",
     "    device uchar (*kf)[WMAX] = (device uchar (*)[WMAX])(kept_f + l * 2 * WMAX);\n"),
    ("    threadgroup atomic_int hs[HS];\n", "    device atomic_int *hs = (device atomic_int *)(seen_tab + l * HS);\n"),
    ("    threadgroup float qs[D];\n    for (uint d = tid; d < D; d += 32) qs[d] = q[l * D + d];\n",
     "    const device float *qs = q + l * D;\n"),
)


def graph_search(x_type: str, spread: bool = False, wide: bool = False) -> Kernel:
    """CAGRA-graph search, siann's beam search (as siann.triton_graph's): one simdgroup of 32 threads per query
    (threadgroup l), its best W candidates kept sorted in threadgroup memory (WMAX at most), the first not yet
    expanded expanded at each step: its DEG links, 32 at a time (one per lane; lanes past DEG idle where it is 16),
    less those computed before (_GRAPH_SEEN), their distances, merged in, all of them before the next step, so that
    the kept set after a step is the CPU search's whatever the degree. It starts from the nearest W of the E
    ``entries`` (W spread through the base, -1 past them; or cuVS's starting nodes, more than W) and stops
    when every kept candidate has been expanded, or after ITERS steps, or by the early-termination rules, checked
    before each expansion as siann's CPU search checks them: Terminus (PAT expansions in a row without progress, 0
    for off: a node entering the max(DEPTH, K) nearest, or with decaying weights (TAUB, BETAB, EPSB: floats' bits;
    TAUB 0 for a step) their sum over the ranks nodes enter at, in the order of the links, above EPSB) and Adaptive
    Beam Search (the candidate beyond STOPB, a float's bits, 0 for off, times the KR-th nearest kept). Writes each
    query's K nearest found (-1 where fewer) and its work (``work``: expansions and distances computed). ``spread``: the distances by _GRAPH_DIST_SPREAD (for the benchmarks). ``wide``: the kept set,
    the table and the query in device memory (_WIDE), for beams wider than threadgroup memory holds; its scratch
    buffers are the outputs after ``out`` (per query: 2 x WMAX distances, indices and flags, HS table slots)."""
    outputs = [("out", "int"), ("work", "uint")] + ([("kept_d", "float"), ("kept_i", "int"), ("kept_f", "uchar"), ("seen_tab", "int")]
                                  if wide else [])
    body = _GRAPH_BODY_HEAD + _GRAPH_SEEN + (_GRAPH_DIST_SPREAD if spread else _GRAPH_DIST) + _GRAPH_MERGE + \
        _GRAPH_BODY_STEP + _GRAPH_SEEN + (_GRAPH_DIST_SPREAD if spread else _GRAPH_DIST) + _GRAPH_MERGE + _GRAPH_BODY_TAIL
    if wide:
        for a, b in _WIDE:
            assert body.count(a) == 1, a
            body = body.replace(a, b)
        body = body.replace("mem_flags::mem_threadgroup", "mem_flags::mem_threadgroup | mem_flags::mem_device")
    return Kernel("graph_beam", [("q", "float"), ("x", x_type), ("links", "int"), ("entries", "int")],
                  outputs, ("Q", "W", "ITERS", "E", "KR", "STOPB", "PAT", "DEPTH", "TAUB", "BETAB", "EPSB"), "group",
                  body)


_GRAPH_BODY_HEAD = """
    if (l >= Q) return;
    const uint QR = (D + 31) / 32;
    threadgroup float kd[2][WMAX];
    threadgroup int ki[2][WMAX];
    threadgroup uchar kf[2][WMAX];
    threadgroup float cs_d[32];
    threadgroup int cs_i[32];
    threadgroup atomic_int hs[HS];
    uint cur = 0, seen = 0;
    uint hops = 0, ndist = 0, stalled = 0;                        // the work, and Terminus's expansions without progress
    bool counting = false;                                        // the entries' merges are not expansions
    float util = 0.0f;
    float qr[QR];                                                 // spread: the query's coordinates by lane
    for (uint r = 0; r < QR; ++r) { uint d = tid + r * 32; qr[r] = d < D ? q[l * D + d] : 0.0f; }
    threadgroup float qs[D];
    for (uint d = tid; d < D; d += 32) qs[d] = q[l * D + d];
    for (uint i = tid; i < W; i += 32) { kd[0][i] = INFINITY; ki[0][i] = 0x7FFFFFFF; kf[0][i] = 1; }
    for (uint h = tid; h < HS; h += 32) atomic_store_explicit(&hs[h], -1, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e0 = 0; e0 < E; e0 += 32) {                         // the E entries, 32 at a time
        int c = e0 + tid < E ? entries[e0 + tid] : -1;
"""
_GRAPH_BODY_STEP = """
    }
    for (uint it = 0; it < ITERS; ++it) {
        uint first = W;
        for (uint i = tid; i < W; i += 32) if (kf[cur][i] == 0 && kd[cur][i] < INFINITY) { first = i; break; }
        first = simd_min(first);
        if (first >= W) break;                                    // every kept candidate expanded
        if (PAT > 0 && stalled >= PAT) break;                     // Terminus
        if (STOPB != 0u && KR <= W) {                             // Adaptive Beam Search: beyond factor x the k-th
            float kth = kd[cur][KR - 1];
            if (kth < INFINITY && kth > 0.0f && kd[cur][first] > as_type<float>(STOPB) * kth) break;
        }
        counting = true;
        util = 0.0f;
        ++hops;
        int parent = ki[cur][first];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) kf[cur][first] = 1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g0 = 0; g0 < DEG; g0 += 32) {                   // the parent's links, 32 at a time
        int c = g0 + tid < DEG ? links[uint(parent) * DEG + g0 + tid] : -1;
"""
_GRAPH_BODY_TAIL = """
        }
        if (PAT > 0) stalled = util > (TAUB == 0u ? 0.5f : as_type<float>(EPSB)) ? 0 : stalled + 1;
    }
    for (uint a = tid; a < K; a += 32) out[l * K + a] = kd[cur][a] < INFINITY ? ki[cur][a] : -1;
    if (tid == 0) { work[l * 2] = hops; work[l * 2 + 1] = ndist; }
"""
