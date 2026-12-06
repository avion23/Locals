"""Locals's fast paths for Qwen4-35B-A3B (locals/models/qwen4_moe.py), put in place by fuse.py. Qwen4 only.

- A gated delta layer's four input projections as two products (query, key, value and gate at 4 bits; the two
  small ones at 8, as the build has them) and everything after them for a token's step in Qwen3.5's kernel
  (gdn_kernel.py), whose output gate is a sigmoid here.
- A hyper-connection (what a sublayer reads of the four streams and how its output goes back into them; 80 of them
  a token) in kernels where the module makes about thirty MLX operations: the streams normed each on its own
  (``_NORM``, which also makes the add before it), the low-rank gate's two 8-bit products with its SiLU between
  and the gated mean (a few rows: ``_DOWN`` and ``_UPMIX``; a prompt: MLX's products, ``_ACT`` and ``_MIX``), and
  the output added to each stream by its weight (``_PUT``).
- The experts of up to 16 rows (a token's step, a draft's check): the router and the shared expert's gate one 8-bit
  product, the choice in one kernel (``_ROUTE``: the 8 largest logits, their softmax, the slots in expert order),
  the routed experts in moe.py's kernels with gate and up as one projection, and their weighted sum, the gated
  shared expert and the add into the streams in one kernel (``_FEED``). A prompt keeps the module's routing and
  SwitchGLU's sorted gather.
- An attention layer's query (and its gate), key and value projections as one product, and for up to 16 rows (a
  step of one text or of several, a draft's check) the queries' and keys' norms and rotary positions in one kernel
  (``_HEADS``, which also hands the indexer its raw key) and the output's gate in another (``_GATE``). A token's
  step past the budget scores the groups and copies out the keys it picks in two more (``_SCORE``, ``_PICK``);
  other passes take the module's own computation of which keys a query sees.

The same experts and weights as the module's, up to the order of float sums and where a sum is rounded (the module
rounds the softmax over all the experts to the activations' 16 bits before it renormalizes the chosen ones; here the
chosen logits' softmax is float32).
"""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, BatchKVCache

from .fuse import FusedGatedDeltaNet, _concat_quantized, _fusable

_HEADER = """
#define REDUCE2(n, vals, tots) \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) { const float s_ = simd_sum((vals)[i_]); if (lane == 0) buf[i_][sg] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    if (sg == 0) for (int i_ = 0; i_ < (n); i_++) { \\
        const float s_ = simd_sum(lane < NS ? buf[i_][lane] : 0.0f); if (lane == 0) red[i_] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) (tots)[i_] = red[i_];
template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const uint2 u = *((const device packed_uint2*)p);
    return float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                  as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
}
template <typename T> inline float4 load_f4_(const constant T* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
template <typename T> inline void store_f4_(device T* p, float4 v);
template <> inline void store_f4_<float>(device float* p, float4 v) { *((device packed_float4*)p) = v; }
template <> inline void store_f4_<half>(device half* p, float4 v) { *((device packed_half4*)p) = half4(v); }
template <> inline void store_f4_<bfloat16_t>(device bfloat16_t* p, float4 v) {
    p[0] = bfloat16_t(v.x); p[1] = bfloat16_t(v.y); p[2] = bfloat16_t(v.z); p[3] = bfloat16_t(v.w);
}
"""

# Each stream of a row normed on its own: a threadgroup a row, a thread the dimensions TG apart of every stream. With
# PUT, the streams are first the ones given plus a sublayer's output by each stream's weight (``_PUT``), and those are
# written too: the add after a layer's first sublayer and the read before its second in one launch.
_NORM = """
    constexpr int NS = TG / 32, P = D / TG;
    const uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float buf[N][NS];
    threadgroup float red[N];
    float part[N], tot[N], val[N * P];
    const device T* x = streams + size_t(row) * N * D;
    for (int s = 0; s < N; s++) {
        part[s] = 0.0f;
        const float w = PUT ? 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N))) : 0.0f;
        for (int c = 0; c < P; c++) {
            const int d = int(t) + c * TG;
            float v = float(x[s * D + d]);
            if (PUT) {
                const T nv = T(v + float(y[size_t(row) * D + d]) * w);
                moved[size_t(row) * N * D + s * D + d] = nv;
                v = float(nv);
            }
            val[s * P + c] = v;
            part[s] += v * v;
        }
    }
    REDUCE2(N, part, tot)
    for (int s = 0; s < N; s++) {
        const float r = metal::rsqrt(tot[s] / float(D) + prm[0]);
        for (int c = 0; c < P; c++) {
            const int d = s * D + int(t) + c * TG;
            normed[size_t(row) * N * D + d] = T(val[s * P + c] * r * weight[d]);
        }
    }
"""

# The low-rank gate's first product for M rows, 8-bit weights in groups of 64 (four values a word): a simdgroup an
# output, a lane the groups 32 apart, each word read once for every row (a row a launch of its own read the weights
# again: 0.34 GB a token and a row). The first RANK outputs leave as the SiLU the second product reads (``_ACT``),
# the others (the weights a sublayer's output goes back by, before their sigmoid) as they are.
_DOWN = """
    constexpr int NG = (N * D) / 64;
    const uint lane = thread_index_in_simdgroup;
    const uint j = thread_position_in_grid.x / 32;
    float acc[M];
    for (int m = 0; m < M; m++) acc[m] = 0.0f;
    for (uint g = lane; g < NG; g += 32) {
        const device uint32_t* wp = w + (size_t(j) * NG + g) * 16;
        float qs[M], xs[M];
        for (int m = 0; m < M; m++) { qs[m] = 0.0f; xs[m] = 0.0f; }
        for (int k = 0; k < 16; k++) {
            const uint word = wp[k];
            const float w0 = float(word & 0xffu), w1 = float((word >> 8) & 0xffu), w2 = float((word >> 16) & 0xffu), w3 = float(word >> 24);
            for (int m = 0; m < M; m++) {
                const device T* xp = normed + size_t(m) * N * D + g * 64 + 4 * k;
                const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
                qs[m] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                xs[m] += (x0 + x1) + (x2 + x3);
            }
        }
        const float sc = float(scales[size_t(j) * NG + g]), bi = float(biases[size_t(j) * NG + g]);
        for (int m = 0; m < M; m++) acc[m] += sc * qs[m] + bi * xs[m];
    }
    for (int m = 0; m < M; m++) {
        const float low = float(T(simd_sum(acc[m])));
        if (lane == 0) {
            if (j < RANK) {
                const float a = float(T(low / float(N)));
                act[m * RANK + j] = T(a * float(T(1.0f / (1.0f + metal::precise::exp(-a)))));
            } else {
                inj[m * NI + (j - RANK)] = T(low);
            }
        }
    }
"""

# The gate's second product and the gated mean (``_MIX``) for M rows: a simdgroup a dimension, its lanes split among
# the streams, a stream's among its row's groups of 64 inputs (8-bit), a group's among its words, each read once for
# every row.
_UPMIX = """
    constexpr int NG = RANK / 64, LPS = 32 / N, LPG = LPS / NG, WPL = 16 / LPG;
    const uint lane = thread_index_in_simdgroup;
    const uint d = thread_position_in_grid.x / 32;
    const uint s = lane / LPS, g = (lane % LPS) / LPG, h = lane % LPG;
    const size_t r = size_t(s) * D + d;
    const device uint32_t* wp = w + (r * NG + g) * 16 + h * WPL;
    float qs[M], xs[M];
    for (int m = 0; m < M; m++) { qs[m] = 0.0f; xs[m] = 0.0f; }
    for (int k = 0; k < WPL; k++) {
        const uint word = wp[k];
        const float w0 = float(word & 0xffu), w1 = float((word >> 8) & 0xffu), w2 = float((word >> 16) & 0xffu), w3 = float(word >> 24);
        for (int m = 0; m < M; m++) {
            const device T* a = act + size_t(m) * RANK + g * 64 + (h * WPL + k) * 4;
            const float x0 = float(a[0]), x1 = float(a[1]), x2 = float(a[2]), x3 = float(a[3]);
            qs[m] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            xs[m] += (x0 + x1) + (x2 + x3);
        }
    }
    const float sc = float(scales[r * NG + g]), bi = float(biases[r * NG + g]);
    for (int m = 0; m < M; m++) {
        const float part = sc * qs[m] + bi * xs[m];
        float sum = 0.0f;
        for (uint t = 0; t < N; t++) {
            const float up = float(T(simd_sum(s == t ? part : 0.0f)));
            sum += float(T(1.0f / (1.0f + metal::precise::exp(-up)))) * float(normed[(size_t(m) * N + t) * D + d]);
        }
        if (lane == 0) out[size_t(m) * D + d] = T(sum / float(N));
    }
"""

FEW_ROWS = 16  # rows whose low-rank gate is ``_DOWN`` and ``_UPMIX`` (more, a prompt: MLX's products, read once for all rows)

_ACT = """
    const uint i = thread_position_in_grid.x;
    const float a = float(T(float(low[i]) / float(N)));
    out[i] = T(a * float(T(1.0f / (1.0f + metal::precise::exp(-a)))));
"""

_MIX = """
    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    float sum = 0.0f;
    for (int s = 0; s < N; s++) {
        const size_t at = (size_t(row) * N + s) * D + d;
        sum += float(T(1.0f / (1.0f + metal::precise::exp(-float(up[at]))))) * float(normed[at]);
    }
    out[size_t(row) * D + d] = T(sum / float(N));
"""

_PUT = """
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint s = i / D, d = i % D;
    const float w = 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N)));
    out[size_t(row) * N * D + i] = T(float(streams[size_t(row) * N * D + i]) + float(y[size_t(row) * D + d]) * w);
"""

# The routing of up to 32 rows in one threadgroup, a simdgroup a row (lane i holds experts i, i + 32, ...): the K
# largest logits by K rounds of a simdgroup argmax (ties to the lower index), the weights the softmax of those K (the
# top K of the softmax over all, renormalized), the shared expert's gate (a row's last logit), then the slots in
# expert order (within an expert, by slot) for the expert kernels.
_ROUTE = """
    constexpr int PER = E / 32, S = NR * K, W = E + 1;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup uint pick_e[S];
    threadgroup float pick_p[S];
    threadgroup uint cnt[E], start[E];
    if (sg < NR) {
        float lg[PER];
        uint taken = 0;
        for (int i = 0; i < PER; i++) lg[i] = float(logits[sg * W + lane + 32 * i]);
        for (int k = 0; k < K; k++) {
            float bv = -INFINITY;
            uint bi = E;
            for (int i = 0; i < PER; i++) {
                const uint e = lane + 32 * i;
                if (!(taken & (1u << i)) && (lg[i] > bv || (lg[i] == bv && e < bi))) { bv = lg[i]; bi = e; }
            }
            const float mv = simd_max(bv);
            const uint mi = min(simd_min(bv == mv ? bi : uint(E)), uint(E - 1));
            if (mi % 32 == lane) taken |= 1u << (mi / 32);
            if (lane == 0) { pick_e[sg * K + k] = mi; pick_p[sg * K + k] = mv; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NR && lane == 0) {
        const float v0 = pick_p[sg * K];
        float z = 0.0f;
        for (int k = 0; k < K; k++) z += metal::exp(pick_p[sg * K + k] - v0);
        for (int k = 0; k < K; k++) {
            inds[sg * K + k] = pick_e[sg * K + k];
            weights[sg * K + k] = metal::exp(pick_p[sg * K + k] - v0) / z;
        }
        gate[sg] = 1.0f / (1.0f + metal::precise::exp(-float(logits[sg * W + E])));
    }
    if (tid < E) {
        uint c = 0;
        for (int j = 0; j < S; j++) c += pick_e[j] == tid;
        cnt[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint c = 0;
        for (int e = 0; e < E; e++) { start[e] = c; c += cnt[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < S) {
        const uint e = pick_e[tid];
        uint before = 0;
        for (uint j = 0; j < tid; j++) before += pick_e[j] == e;
        order[start[e] + before] = tid;
    }
"""

# a row's routed experts summed by their weights, plus its gated shared expert, added to each stream by its weight
_FEED = """
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint s = i / D, d = i % D;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += float(ys[(size_t(row) * K + k) * D + d]) * weights[row * K + k];
    const T part = T(float(T(gate[row])) * float(shared[size_t(row) * D + d]));
    const T y = T(float(T(acc)) + float(part));
    const float w = 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N)));
    out[size_t(row) * N * D + i] = T(float(streams[size_t(row) * N * D + i]) + float(y) * w);
"""

ROUTE_ROWS = 32  # one threadgroup, a simdgroup a row

# A simdgroup a head of a row (the queries' heads, the keys', then the indexer's queries where a row is past its
# budget): its RMS norm, then rotary positions on its first ROT dimensions (halves paired), rounded where the module
# rounds (the normed head, then the rotated one). The first IK threads of a row copy the indexer's raw key out of its
# projection.
_HEADS = """
    constexpr int HALF = ROT / 2, W = (2 * H + 2 * HK) * DH;
    const uint lane = thread_index_in_simdgroup, tx = thread_position_in_grid.x;
    const uint g = tx / 32, row = thread_position_in_grid.y;
    if (tx < IK) tail[row * IK + tx] = ik[row * IW + (IW - IK) + tx];
    const int kind = g < H ? 0 : (g < H + HK ? 1 : 2);
    const int dims = kind == 2 ? IK : DH;
    const device T* x = kind == 0 ? qkv + size_t(row) * W + g * 2 * DH
                      : (kind == 1 ? qkv + size_t(row) * W + 2 * H * DH + (g - H) * DH : ik + size_t(row) * IW + (g - H - HK) * IK);
    const device float* w = kind == 0 ? qw : (kind == 1 ? kw : iw);
    float part = 0.0f;
    for (int d = lane; d < dims; d += 32) { const float v = float(x[d]); part += v * v; }
    const float r = metal::precise::rsqrt(simd_sum(part) / float(dims) + prm[0]);
    for (int d = lane; d < dims; d += 32) {
        float v = float(T(float(x[d]) * r * w[d]));
        if (d < ROT) {
            const int i = d < HALF ? d : d - HALF, o = d < HALF ? d + HALF : d - HALF;
            const float other = float(T(float(x[o]) * r * w[o]));
            const float ang = pos[row] * inv[i];
            const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            v = d < HALF ? v * cs - other * sn : v * cs + other * sn;
        }
        if (kind == 0) queries[(size_t(row) * H + g) * DH + d] = T(v);
        else if (kind == 1) keys[(size_t(row) * HK + (g - H)) * DH + d] = T(v);
        else iq[(size_t(row) * IH + (g - H - HK)) * IK + d] = T(v);
    }
"""

# Queries past the budget, a row each. ``meta`` (rows, 4): the groups finished before the query, its text's left
# padding, the query's own column, its text's row in the buffers; ``sizes``: the columns of the attention's key
# buffer and of the indexer's, and the groups scored.
# A simdgroup a group of a row: the sum over the indexer's heads of relu(query . the group's key), the key read where
# the indexer's state keeps it (the group's last column); -inf for a group not finished before the query.
_SCORE = """
    const uint lane = thread_index_in_simdgroup;
    const uint j = thread_position_in_grid.x / 32, row = thread_position_in_grid.y;
    const int fin = meta[row * 4], pad = meta[row * 4 + 1], text = meta[row * 4 + 3];
    float total = -INFINITY;
    if (int(j) < fin) {
        const device T* key = gvals + (size_t(text) * sizes[1] + pad + j * R + (R - 1)) * IK;
        total = 0.0f;
        for (int h = 0; h < IH; h++) {
            float acc = 0.0f;
            for (int d = lane; d < IK; d += 32) acc += float(iq[(row * IH + h) * IK + d]) * float(key[d]);
            total += max(simd_sum(acc), 0.0f);
        }
        total /= metal::sqrt(float(IK));
    }
    if (lane == 0) scores[row * sizes[2] + j] = total;
"""

# The keys and values a query attends to, copied out of the buffers: the TAKE chosen groups' (four columns
# each), then its unfinished group's up to its own column; a column that is not one (a group that was no choice, the
# unfinished group's tokens to come) is the query's own, masked.
_PICK = """
    const uint d = thread_position_in_grid.x, n = thread_position_in_grid.y, row = thread_position_in_grid.z;
    constexpr int N = TAKE * R + R;
    const int fin = meta[row * 4], pad = meta[row * 4 + 1], own = meta[row * 4 + 2], text = meta[row * 4 + 3];
    int col;
    bool ok;
    if (n < TAKE * R) {
        const uint g = gid[row * TAKE + n / R];
        ok = scores[row * sizes[2] + g] > -INFINITY;
        col = pad + int(g) * R + int(n % R);
    } else {
        col = pad + fin * R + int(n - TAKE * R);
        ok = col <= own;
    }
    if (!ok) col = own;
    for (int h = 0; h < HK; h++) {
        const size_t from = ((size_t(text) * HK + h) * sizes[0] + col) * DH + d, to = ((size_t(row) * HK + h) * N + n) * DH + d;
        kg[to] = keys[from];
        vg[to] = values[from];
    }
    if (d == 0) mask[row * N + n] = ok ? T(0.0f) : T(-INFINITY);
"""

_GATE = """
    constexpr int W = (2 * H + 2 * HK) * DH;
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const float g = float(qkv[size_t(row) * W + (i / DH) * 2 * DH + DH + i % DH]);
    out[size_t(row) * H * DH + i] = T(float(att[size_t(row) * H * DH + i]) / (1.0f + metal::precise::exp(-g)));
"""

_PLE_STEP = """
    constexpr int NS = TG / 32;
    constexpr int WIDE = N * D, KVW = (N + 1) * D, KEEP = 9;
    const uint t = thread_position_in_threadgroup.x;
    const uint bs = threadgroup_position_in_grid.y;
    const uint b = bs / N, s = bs % N;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float buf[2][NS];
    threadgroup float red[2];
    const float eps = prm[0], inv_sqrt_d = metal::rsqrt(float(D));

    if constexpr (D % (4 * TG) == 0) {
        constexpr int P4 = D / (4 * TG);
        for (int l = 0; l < L; l++) {
            const size_t row = size_t(b) * L + l;
            float4 kv[P4], qv[P4];
            float two[2] = {0.0f, 0.0f}, tot2[2];
            for (int c = 0; c < P4; c++) {
                const int d = (int(t) + c * TG) * 4;
                kv[c] = load_f4_(kv_in + row * KVW + s * D + d);
                qv[c] = load_f4_(streams + row * WIDE + s * D + d);
                two[0] += dot(kv[c], kv[c]);
                two[1] += dot(qv[c], qv[c]);
            }
            REDUCE2(2, two, tot2)
            const float rk = metal::rsqrt(tot2[0] / float(D) + eps);
            const float rq = metal::rsqrt(tot2[1] / float(D) + eps);
            float dkq[1] = {0.0f}, tkq[1];
            for (int c = 0; c < P4; c++) {
                const int d = (int(t) + c * TG) * 4;
                const float4 wk4 = *((const device packed_float4*)(wk + s * D + d));
                const float4 wq4 = *((const device packed_float4*)(wq + s * D + d));
                const float4 kn = float4(float(T(kv[c].x * rk * wk4.x)), float(T(kv[c].y * rk * wk4.y)),
                                         float(T(kv[c].z * rk * wk4.z)), float(T(kv[c].w * rk * wk4.w)));
                const float4 qn = float4(float(T(qv[c].x * rq * wq4.x)), float(T(qv[c].y * rq * wq4.y)),
                                         float(T(qv[c].z * rq * wq4.z)), float(T(qv[c].w * rq * wq4.w)));
                dkq[0] += dot(kn, qn);
            }
            REDUCE2(1, dkq, tkq)
            const float g_raw = tkq[0] * inv_sqrt_d;
            const float g_sgn = g_raw > 0.0f ? 1.0f : (g_raw < 0.0f ? -1.0f : 0.0f);
            const float g_sq = metal::sqrt(max(metal::abs(g_raw), 1e-6f)) * g_sgn;
            const float sig = 1.0f / (1.0f + metal::precise::exp(-g_sq));

            float4 gv[P4];
            float sqg[1] = {0.0f}, tsqg[1];
            for (int c = 0; c < P4; c++) {
                const int d = (int(t) + c * TG) * 4;
                const float4 vr = load_f4_(kv_in + row * KVW + WIDE + d) * sig;
                gv[c] = float4(float(T(vr.x)), float(T(vr.y)), float(T(vr.z)), float(T(vr.w)));
                sqg[0] += dot(gv[c], gv[c]);
            }
            REDUCE2(1, sqg, tsqg)
            const float rc = metal::rsqrt(tsqg[0] / float(D) + eps);
            for (int c = 0; c < P4; c++) {
                const int d = (int(t) + c * TG) * 4;
                const float4 wc4 = *((const device packed_float4*)(wc + s * D + d));
                const float4 nm = float4(float(T(gv[c].x * rc * wc4.x)), float(T(gv[c].y * rc * wc4.y)),
                                         float(T(gv[c].z * rc * wc4.z)), float(T(gv[c].w * rc * wc4.w)));
                store_f4_(normed_seq + row * WIDE + s * D + d, nm);
            }
            if constexpr (L > 1) threadgroup_barrier(mem_flags::mem_device);
            for (int c = 0; c < P4; c++) {
                const int d = (int(t) + c * TG) * 4;
                const int ch = int(s * D + d);
                float4 csum = float4(0.0f);
                for (int j = 0; j < 4; j++) {
                    const int wpos = l + j * 3;
                    const float4 xtap = (wpos < KEEP)
                        ? (HAS_PREV ? load_f4_(prev + (size_t(b) * KEEP + wpos) * WIDE + ch) : float4(0.0f))
                        : load_f4_(normed_seq + (size_t(b) * L + (wpos - KEEP)) * WIDE + ch);
                    const float4 cw4 = float4(conv_w[ch * 4 + j], conv_w[(ch + 1) * 4 + j],
                                              conv_w[(ch + 2) * 4 + j], conv_w[(ch + 3) * 4 + j]);
                    csum = fma(xtap, cw4, csum);
                }
                const float4 silu_c = csum / (float4(1.0f) + metal::precise::exp(-csum));
                const float4 pout = float4(float(T(gv[c].x + silu_c.x)), float(T(gv[c].y + silu_c.y)),
                                           float(T(gv[c].z + silu_c.z)), float(T(gv[c].w + silu_c.w)));
                if constexpr (ADD_STREAMS) store_f4_(out + row * WIDE + ch, qv[c] + pout);
                else store_f4_(out + row * WIDE + ch, pout);
            }
        }
        for (int kp = 0; kp < KEEP; kp++) {
            const int wpos = L + kp;
            for (int c = 0; c < P4; c++) {
                const int ch = int(s * D + (int(t) + c * TG) * 4);
                const float4 v = (wpos < KEEP)
                    ? (HAS_PREV ? load_f4_(prev + (size_t(b) * KEEP + wpos) * WIDE + ch) : float4(0.0f))
                    : load_f4_(normed_seq + (size_t(b) * L + (wpos - KEEP)) * WIDE + ch);
                store_f4_(new_prev + (size_t(b) * KEEP + kp) * WIDE + ch, v);
            }
        }
    } else {
        constexpr int P = D / TG;
        for (int l = 0; l < L; l++) {
            const size_t row = size_t(b) * L + l;
            float kv[P], qv[P];
            float two[2] = {0.0f, 0.0f}, tot2[2];
            for (int c = 0; c < P; c++) {
                const int d = int(t) + c * TG;
                kv[c] = float(kv_in[row * KVW + s * D + d]);
                qv[c] = float(streams[row * WIDE + s * D + d]);
                two[0] += kv[c] * kv[c];
                two[1] += qv[c] * qv[c];
            }
            REDUCE2(2, two, tot2)
            const float rk = metal::rsqrt(tot2[0] / float(D) + eps);
            const float rq = metal::rsqrt(tot2[1] / float(D) + eps);
            float dkq[1] = {0.0f}, tkq[1];
            for (int c = 0; c < P; c++) {
                const int d = int(t) + c * TG;
                const float kn = float(T(kv[c] * rk * wk[s * D + d]));
                const float qn = float(T(qv[c] * rq * wq[s * D + d]));
                dkq[0] += kn * qn;
            }
            REDUCE2(1, dkq, tkq)
            const float g_raw = tkq[0] * inv_sqrt_d;
            const float g_sgn = g_raw > 0.0f ? 1.0f : (g_raw < 0.0f ? -1.0f : 0.0f);
            const float g_sq = metal::sqrt(max(metal::abs(g_raw), 1e-6f)) * g_sgn;
            const float sig = 1.0f / (1.0f + metal::precise::exp(-g_sq));

            float gv[P], sqg[1] = {0.0f}, tsqg[1];
            for (int c = 0; c < P; c++) {
                const int d = int(t) + c * TG;
                gv[c] = float(T(float(kv_in[row * KVW + WIDE + d]) * sig));
                sqg[0] += gv[c] * gv[c];
            }
            REDUCE2(1, sqg, tsqg)
            const float rc = metal::rsqrt(tsqg[0] / float(D) + eps);
            for (int c = 0; c < P; c++) {
                const int d = int(t) + c * TG;
                normed_seq[row * WIDE + s * D + d] = T(gv[c] * rc * wc[s * D + d]);
            }
            if constexpr (L > 1) threadgroup_barrier(mem_flags::mem_device);
            for (int c = 0; c < P; c++) {
                const int ch = int(s * D + int(t) + c * TG);
                float csum = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const int wpos = l + j * 3;
                    const float xtap = (wpos < KEEP)
                        ? (HAS_PREV ? float(prev[(size_t(b) * KEEP + wpos) * WIDE + ch]) : 0.0f)
                        : float(normed_seq[(size_t(b) * L + (wpos - KEEP)) * WIDE + ch]);
                    csum = fma(xtap, conv_w[ch * 4 + j], csum);
                }
                const float silu_c = csum / (1.0f + metal::precise::exp(-csum));
                const float pout = float(T(gv[c] + silu_c));
                out[row * WIDE + ch] = ADD_STREAMS ? T(qv[c] + pout) : T(pout);
            }
        }
        for (int kp = 0; kp < KEEP; kp++) {
            const int wpos = L + kp;
            for (int c = 0; c < P; c++) {
                const int ch = int(s * D + int(t) + c * TG);
                new_prev[(size_t(b) * KEEP + kp) * WIDE + ch] = (wpos < KEEP)
                    ? (HAS_PREV ? prev[(size_t(b) * KEEP + wpos) * WIDE + ch] : T(0.0f))
                    : normed_seq[(size_t(b) * L + (wpos - KEEP)) * WIDE + ch];
            }
        }
    }
"""

STEP_ROWS = 16  # tokens of one text the attention kernels take (more: a prompt, the module's own graph)

_K: dict = {}


def _kernel(name, inputs, outputs, source):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name="locals_qwen4_" + name, input_names=inputs, output_names=outputs, source=source,
                                        header=_HEADER)
    return _K[name]


def _tg(dims: int) -> int:
    """The threadgroup a row's norm takes: up to 1,024 threads, a count that divides the stream's width."""
    tg = min(1024, dims) // 32 * 32
    while tg > 32 and dims % tg:
        tg -= 32
    return tg


class FusedGatedResidual:
    """qwen4_moe.GatedResidual in kernels (mixed into the module's class by ``fuse_hyper``)."""

    def norm(self, streams, put=None):
        """Each stream of ``streams`` (..., n * D) normed, as rows (M, n * D). With ``put`` (a sublayer's output and
        the weights before their sigmoid that another connection of the layer gave): (those of the streams with the
        output added, the streams with it added)."""
        n, D = self.n, self.dims
        rows = streams.reshape(-1, n * D)
        M, T = rows.shape[0], rows.dtype
        tg, none = self._tg, self._none
        y, inj = (none, none) if put is None else (put[0].reshape(M, D), put[1])
        normed, moved = _kernel("norm", ["streams", "weight", "prm", "y", "inj"], ["normed", "moved"], _NORM)(
            inputs=[rows, self._w, self._eps, y, inj], template=[("T", T), ("N", n), ("D", D), ("TG", tg), ("PUT", put is not None)],
            grid=(tg, M, 1), threadgroup=(tg, 1, 1), output_shapes=[rows.shape, rows.shape if put is not None else (1,)],
            output_dtypes=[T, T])
        return normed if put is None else (normed, moved.reshape(streams.shape))

    def read(self, normed, shape):
        """What the sublayer reads, (*shape, D), of the normed streams, and the weights (before their sigmoid) its
        output goes back by (the mixer: none)."""
        n, D, r = self.n, self.dims, self._rank
        M, T = normed.shape[0], normed.dtype
        down, up = self.down_inj, self.input_mix_weight_up
        ni = down.weight.shape[0] - r
        if M <= FEW_ROWS and self._bytes:
            act, inj = _kernel("down", ["normed", "w", "scales", "biases"], ["act", "inj"], _DOWN)(
                inputs=[normed, down["weight"], down["scales"], down["biases"]],
                template=[("T", T), ("N", n), ("D", D), ("RANK", r), ("NI", max(ni, 1)), ("M", M)], grid=((r + ni) * 32, 1, 1),
                threadgroup=(32, 1, 1), output_shapes=[(M, r), (M, max(ni, 1))], output_dtypes=[T, T])
            x = _kernel("upmix", ["act", "normed", "w", "scales", "biases"], ["out"], _UPMIX)(
                inputs=[act, normed, up["weight"], up["scales"], up["biases"]],
                template=[("T", T), ("N", n), ("D", D), ("RANK", r), ("M", M)], grid=(D * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(M, D)], output_dtypes=[T])[0]
            return x.reshape(*shape, D), inj if ni else None
        low = down(normed)
        act = _kernel("act", ["low"], ["out"], _ACT)(
            inputs=[mx.contiguous(low[:, :r]) if ni else low], template=[("T", T), ("N", n)],
            grid=(M * r, 1, 1), threadgroup=(min(256, M * r), 1, 1), output_shapes=[(M, r)], output_dtypes=[T])[0]
        x = _kernel("mix", ["up", "normed"], ["out"], _MIX)(
            inputs=[up(act), normed], template=[("T", T), ("N", n), ("D", D)],
            grid=(D, M, 1), threadgroup=(min(256, D), 1, 1), output_shapes=[(M, D)], output_dtypes=[T])[0]
        return x.reshape(*shape, D), mx.contiguous(low[:, r:]) if ni else None  # (``put`` takes them before the sigmoid)

    def __call__(self, streams):
        x, inj = self.read(self.norm(streams), streams.shape[:-1])
        return x if inj is None else (x, inj)

    def put(self, streams, out, weights):
        n, D = self.n, self.dims
        rows = streams.reshape(-1, n * D)
        M, T = rows.shape[0], rows.dtype
        new = _kernel("put", ["streams", "y", "inj"], ["out"], _PUT)(
            inputs=[rows, out.reshape(M, D), weights], template=[("T", T), ("N", n), ("D", D)],
            grid=(n * D, M, 1), threadgroup=(256, 1, 1), output_shapes=[rows.shape], output_dtypes=[T])[0]
        return new.reshape(streams.shape)


def fuse_hyper(g) -> bool:
    parts = [g.input_mix_weight_down] + ([g.block_inject_weight] if "block_inject_weight" in g else [])
    if not (all(isinstance(m, nn.QuantizedLinear) for m in parts + [g.input_mix_weight_up]) and _fusable(parts)
            and mx.metal.is_available()):
        return False
    g._rank = g.input_mix_weight_down.weight.shape[0]
    g.down_inj = _concat_quantized(parts)
    del g.input_mix_weight_down
    if "block_inject_weight" in g:
        del g.block_inject_weight
    g._w = mx.contiguous(g.hc_norm.weight.astype(mx.float32))
    g._eps = mx.array([g.hc_norm.eps], dtype=mx.float32)
    g._tg = _tg(g.dims)
    g._none = mx.zeros((1,), dtype=mx.float32)
    g._bytes = (all(m.bits == 8 and m.group_size == 64 and getattr(m, "mode", "affine") == "affine" and "bias" not in m
                    for m in (g.down_inj, g.input_mix_weight_up)) and g._rank % 64 == 0 and (g.n * g.dims) % 64 == 0
                and 32 % g.n == 0 and (32 // g.n) % (g._rank // 64) == 0 and 16 % (32 // g.n // (g._rank // 64)) == 0)
    g.__class__ = type("FusedQwen4GatedResidual", (FusedGatedResidual, type(g)), {})
    return True


_CHOSEN: dict = {}
# Kernels that read the 4-bit weights as they are, once for all rows, with every buffer one of MLX's own. Not the
# fragment-shader ones (frag, fragq), the fastest for these shapes: their textures are memory MLX does not count, and
# beside this model's 16 GB of weights 8 rows of them left a 24 GB Mac 5% of its memory.
_KINDS = ("mma", "multi", "small", "v3")


def product(mod, x: mx.array) -> mx.array:
    """``mod(x)`` for a 4-bit projection and 3 to 16 rows (requests written together, a draft's check): the fastest
    of ``_KINDS`` for this shape and this many rows where a tuning on this GPU timed them and one beat MLX's own
    product (kernels.py; MLX's streams the weights once a row up to 5 rows and is slow at 8: the gated delta layers'
    12,288 x 2,048 takes it 211 us against 128 on an M4 Pro). Nothing is tuned here (locals.lm.patch says why): a
    shape with no timings is MLX's product, as with fewer or more rows."""
    K = x.shape[-1]
    M = x.size // K
    if not 3 <= M <= 16 or x.dtype not in (mx.bfloat16, mx.float16) or getattr(mod, "bits", None) != 4:
        return mod(x)
    key = (mod["weight"].shape[0], K, M, x.dtype)
    choice = _CHOSEN.get(key, 0)
    if choice == 0:
        from . import kernels

        name, choice = "%dx%dx%d" % key[:3] + ("" if x.dtype == mx.float16 else "xbfloat16"), None
        try:
            tune = kernels._load_tune()
            times = (tune.get("__times__") or {}).get(name) or {}
            if kernels._tunable(mod) and "mlx" in times and not kernels._is_stale(tune, name):
                best = min((k for k in _KINDS if k in times and tune.get(name + "|" + k)), key=times.get, default=None)
                if best is not None and times[best] < 0.93 * times["mlx"]:
                    choice = tuple(tune[name + "|" + best])
        except Exception:  # noqa: BLE001  # (no tuning to read: MLX's product)
            choice = None
        _CHOSEN[key] = choice
    if choice is None:
        return mod(x)
    from .kernels import _run

    return _run(choice, x.reshape(M, K), mod).reshape(*x.shape[:-1], -1)


class FusedQwen4GatedDeltaNet(FusedGatedDeltaNet):
    def __call__(self, inputs, mask=None, cache=None):
        proj = mx.concatenate([product(self.in_proj_qz, inputs), self.in_proj_ba(inputs)], axis=-1)
        return product(self.out_proj, self._mix(proj, mask, cache))


def fuse_gdn(lin) -> bool:
    wide, small = [lin.in_proj_qkv, lin.in_proj_z], [lin.in_proj_b, lin.in_proj_a]
    if not (all(isinstance(m, nn.QuantizedLinear) for m in wide + small) and _fusable(wide) and _fusable(small)):
        return False
    from .gdn_kernel import supported

    lin.in_proj_qz, lin.in_proj_ba = _concat_quantized(wide), _concat_quantized(small)
    del lin.in_proj_qkv, lin.in_proj_z, lin.in_proj_b, lin.in_proj_a
    w = lin.conv1d.weight
    lin._gdn_ok = (abs(float(lin.norm.eps) - 1e-6) < 1e-12 and w.ndim == 3 and w.shape[-1] == 1
                   and supported(lin.num_k_heads, lin.num_v_heads, lin.head_k_dim, lin.head_v_dim, w.shape[1]))
    lin._conv_w = mx.contiguous(w.reshape(w.shape[0], w.shape[1]))
    lin._sigmoid_gate = type(lin.norm).__name__ == "SigmoidGatedNorm"
    lin.__class__ = type("FusedQwen4GatedDeltaNet", (FusedQwen4GatedDeltaNet, type(lin)), {})
    return True


class FusedAttention:
    """qwen4_moe.Attention with one product for its projections and, for a few tokens of one text, kernels around
    the attention itself."""

    def _project(self, x: mx.array) -> tuple:
        p = self.qkv_proj(x)
        nq, nk = 2 * self.num_attention_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        return p[..., :nq], p[..., nq : nq + nk], p[..., nq + nk :]

    def __call__(self, x: mx.array, cache=None, state=None) -> mx.array:
        from .models.qwen4_moe import pads_of, rows_at

        B, L, _ = x.shape
        rows = B * L
        if (B != 1 and L != 1) or rows > STEP_ROWS or cache is None or state is None:
            return super().__call__(x, cache, state)
        ix, H, HK, DH, T = self.indexer, self.num_attention_heads, self.num_key_value_heads, self.head_dim, x.dtype
        first, pads = rows_at(cache, B), pads_of(cache, B)
        pos = mx.array(first)[:, None] + mx.arange(L)
        # (a token's step with a row past the budget: its indexer and the keys it picks in kernels)
        picked = L == 1 and any((f + 1) // self.ratio > self.budget // self.ratio for f in first)
        p, qk = product(self.qkv_proj, x).reshape(rows, -1), ix.index_qk_proj(x)
        dims = [("T", T), ("H", H), ("HK", HK), ("DH", DH)]
        queries, keys, raw, iq = _kernel("heads", ["qkv", "ik", "qw", "kw", "iw", "inv", "pos", "prm"], ["queries", "keys", "tail", "iq"], _HEADS)(
            inputs=[p, qk.reshape(rows, -1), self._qw, self._kw, self._iw, self._inv, pos.reshape(rows).astype(mx.float32), self._eps],
            template=dims + [("ROT", self.rope_dims), ("IK", ix.dims), ("IW", qk.shape[-1]), ("IH", ix.heads)],
            grid=((H + HK + (ix.heads if picked else 0)) * 32, rows, 1), threadgroup=(32, 1, 1),
            output_shapes=[(rows, H, DH), (rows, HK, DH), (rows, ix.dims), (rows, ix.heads, ix.dims) if picked else (1,)],
            output_dtypes=[T, T, T, T])
        values = p[:, (2 * H + HK) * DH:]
        if L == 1:
            queries, keys, values = queries.reshape(B, H, 1, DH), keys.reshape(B, HK, 1, DH), values.reshape(B, HK, 1, DH)
        else:
            queries, keys, values = (a.reshape(1, L, -1, DH).swapaxes(1, 2) for a in (queries, keys, values))
        keys, values = cache.update_and_fetch(keys, values)
        gvals = self._store(raw.reshape(B, L, -1), state, first)
        mx.async_eval(state.keys, state.values)  # (the indexer's keys: part of what the step computes, not a graph kept)
        if picked:
            r = self.ratio
            meta = [[(f + 1) // r, p, p + f, b] for b, (f, p) in enumerate(zip(first, pads))]
            att = self._picked(queries, cache, state, iq, meta).reshape(B, 1, -1)
        else:
            att = self._attend(queries, keys, values, qk, pos, gvals, first, pads, (cache, state))
        out = _kernel("gate", ["att", "qkv"], ["out"], _GATE)(
            inputs=[att.reshape(rows, H * DH), p], template=dims, grid=(H * DH, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, H * DH)], output_dtypes=[T])[0]
        return product(self.o_proj, out.reshape(B, L, -1))

    def _picked(self, queries, cache, state, iq, meta) -> mx.array:
        """The attention of queries past the budget, a row each (rows, heads, 1, head_dim): (rows, heads x head_dim).
        The groups scored in one kernel, MLX's partition of the scores, the chosen keys and values copied out of the
        buffers in another (the module's step: about 25 operations a layer, 3 ms a token of the 10 layers on an M4
        Pro). ``meta``: ``_SCORE``'s, a list a row. For a token's step only: a pass of several tokens keeps the
        module's attention over every key under a mask, which at 12,000 tokens read a prompt at 500 tokens a second
        where this, a query a row in parts of 128, read it at 380 with 2 GB more at its peak."""
        ix, HK, DH, T, R = self.indexer, self.num_key_value_heads, self.head_dim, queries.dtype, len(meta)
        r, take = self.ratio, self.budget // self.ratio
        G, N = max(max(m[0] for m in meta), take), take * r + r
        meta = mx.array(meta, dtype=mx.int32)
        sizes = mx.array([cache.keys.shape[2], state.values.shape[2], G], dtype=mx.int32)
        scores = _kernel("score", ["iq", "gvals", "meta", "sizes"], ["scores"], _SCORE)(
            inputs=[iq, state.values, meta, sizes], template=[("T", T), ("IH", ix.heads), ("IK", ix.dims), ("R", r)],
            grid=(G * 32, R, 1), threadgroup=(32, 1, 1), output_shapes=[(R, G)], output_dtypes=[mx.float32])[0]
        gid = mx.argpartition(-scores, kth=take - 1, axis=-1)[:, :take]
        kg, vg, mask = _kernel("pick", ["keys", "values", "gid", "scores", "meta", "sizes"], ["kg", "vg", "mask"], _PICK)(
            inputs=[cache.keys, cache.values, gid, scores, meta, sizes],
            template=[("T", T), ("HK", HK), ("DH", DH), ("R", r), ("TAKE", take)], grid=(DH, N, R),
            threadgroup=(min(256, DH), 1, 1), output_shapes=[(R, HK, N, DH), (R, HK, N, DH), (R, N)], output_dtypes=[T, T, T])
        out = mx.fast.scaled_dot_product_attention(queries, kg, vg, scale=self.scale, mask=mask[:, None, None, :])
        return out.reshape(R, -1)


def fuse_attention(attn) -> bool:
    parts = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not (all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in parts) and _fusable(parts)):
        return False
    attn.qkv_proj = _concat_quantized(parts)
    del attn.q_proj, attn.k_proj, attn.v_proj
    kernels = (mx.metal.is_available() and attn.head_dim % 32 == 0 and attn.rope_dims % 2 == 0
               and attn.rope_dims <= attn.head_dim and attn.q_norm.eps == attn.k_norm.eps
               and attn.q_norm.group == attn.head_dim == attn.k_norm.group and attn.indexer.dims <= 32 * attn.num_attention_heads
               and attn.rope_dims <= attn.indexer.dims and attn.indexer.q_layernorm.eps == attn.q_norm.eps)
    if kernels:
        attn._iw = mx.contiguous(attn.indexer.q_layernorm.weight.astype(mx.float32))
        attn._qw = mx.contiguous(attn.q_norm.weight.astype(mx.float32))
        attn._kw = mx.contiguous(attn.k_norm.weight.astype(mx.float32))
        attn._eps = mx.array([attn.q_norm.eps], dtype=mx.float32)
        attn._inv = 1.0 / (attn.theta ** (mx.arange(0, attn.rope_dims, 2, dtype=mx.float32) / attn.rope_dims))
        mx.eval(attn._qw, attn._kw, attn._iw, attn._inv)
    attn.__class__ = type("FusedQwen4Attention", (FusedAttention if kernels else FusedProjections, type(attn)), {})
    return True


class FusedProjections:
    _project = FusedAttention._project


def route(logits: mx.array, k: int):
    """A block's routing of rows of its fused router's ``logits`` (rows, E + 1): (experts (rows, k), their weights
    (rows, k) float32, the slots in expert order, the shared expert's gate (rows,) float32)."""
    R, E = logits.shape[0], logits.shape[1] - 1
    S = R * k
    inds, weights, order, gate = _kernel("route", ["logits"], ["inds", "weights", "order", "gate"], _ROUTE)(
        inputs=[logits], template=[("E", E), ("K", k), ("NR", R)], grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(S,), (S,), (S,), (R,)], output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.float32])
    return inds.reshape(R, k), weights.reshape(R, k), order, gate


class FusedMoe:
    """The experts' block (mlx-lm's Qwen3NextSparseMoeBlock) with the router and the shared expert's gate as one
    product and the experts' gate and up as one projection; ``into`` is the block and the add after it in kernels."""

    def __call__(self, x: mx.array) -> mx.array:
        E, k = self.num_experts, self.top_k
        r = self.route_proj(x)
        gates = mx.softmax(r[..., :E], axis=-1, precise=True)
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(r[..., E:]) * self.shared_expert(x)

    def _shared(self, rows: mx.array) -> mx.array:
        """The shared expert of a few rows (its fused gate and up, then its down projection: ``product``)."""
        se = self.shared_expert
        if not hasattr(se, "gate_up_proj"):
            return se(rows)
        from mlx_lm.models.activations import swiglu

        gu = product(se.gate_up_proj, rows)
        return product(se.down_proj, swiglu(gu[..., : se.hidden], gu[..., se.hidden:]))

    def into(self, x: mx.array, streams: mx.array, inj: mx.array, n: int):
        """``streams`` (..., n * D) with the block's output for ``x`` (..., D) added to each by ``inj`` (rows, n), the
        weights before their sigmoid; None where the kernels do not take these (a prompt, another dtype)."""
        from .moe import experts_down, experts_fit, experts_up

        sw, D, k, E = self.switch_mlp, x.shape[-1], self.top_k, self.num_experts
        rows = x.reshape(-1, D)
        R = rows.shape[0]
        if not (self.norm_topk_prob and R <= ROUTE_ROWS and E % 32 == 0 and E <= 1024 and R * k <= 1024 and k <= E
                and experts_fit(rows, sw.gate_up_proj, sw.down_proj)):
            return None
        from .moe import router as moe_router

        r_logits = moe_router(rows, self.route_proj.weight) if (R == 1 and isinstance(self.route_proj, nn.Linear)) else self.route_proj(rows)
        inds, weights, order, gate = route(r_logits, k)
        ys = experts_down(experts_up(rows, inds, sw.gate_up_proj, order), inds, weights, sw.down_proj, order=order, raw=True)
        T = rows.dtype
        out = _kernel("feed", ["ys", "weights", "gate", "shared", "streams", "inj"], ["out"], _FEED)(
            inputs=[ys, weights, gate, self._shared(rows), streams.reshape(R, n * D), inj],
            template=[("T", T), ("N", n), ("D", D), ("K", k)], grid=(n * D, R, 1), threadgroup=(256, 1, 1),
            output_shapes=[(R, n * D)], output_dtypes=[T])[0]
        return out.reshape(streams.shape)


def fuse_moe(block) -> bool:
    """A layer's experts in place; False (unchanged) where the router or the experts are not the build's."""
    from .fuse import _fuse_mlp, _swiglu_mlp
    from .moe import fuse_switch_glu

    sw, routers = block.switch_mlp, [block.gate, block.shared_expert_gate]
    if type(block).__name__ != "Qwen3NextSparseMoeBlock" or block.sharding_group is not None:
        return False
    if any("bias" in m or not isinstance(m, (nn.Linear, nn.QuantizedLinear)) for m in routers):
        return False
    if (type(sw).__name__ != "SwitchGLU" or not hasattr(sw.gate_proj, "bits") or sw.gate_proj.bits != sw.up_proj.bits
            or not fuse_switch_glu(sw)):
        return False
    if all(isinstance(m, nn.QuantizedLinear) for m in routers) and _fusable(routers):
        block.route_proj = _concat_quantized(routers)
    else:
        # (oQ4e checkpoints keep block.gate unquantized while quantizing shared_expert_gate: dequantize the 1-row gate)
        dt = next((m.weight.dtype for m in routers if isinstance(m, nn.Linear)), None) or routers[0].scales.dtype
        ws = [
            m.weight.astype(dt) if isinstance(m, nn.Linear)
            else mx.dequantize(m.weight, m.scales, m.get("biases"), group_size=m.group_size, bits=m.bits,
                               mode=getattr(m, "mode", "affine"), dtype=dt)
            for m in routers
        ]
        cat = mx.concatenate(ws, axis=0)
        proj = nn.Linear.__new__(nn.Linear)
        nn.Module.__init__(proj)
        proj.weight = cat
        proj.freeze()
        block.route_proj = proj
    del block.gate, block.shared_expert_gate
    se = block.shared_expert
    if isinstance(getattr(se, "gate_proj", None), nn.QuantizedLinear) and _fusable([se.gate_proj, se.up_proj]) and _swiglu_mlp(se):
        _fuse_mlp(se)
    mx.eval(block.parameters())  # a layer at a time: the separate gate and up freed before the next layer's copy
    mx.clear_cache()
    block.__class__ = type("FusedQwen4Moe", (FusedMoe, type(block)), {})
    return True


class FusedPLE:
    """PLE with fused ``kv_proj`` and single-launch ``_PLE_STEP`` Metal kernel (replacing 28 MLX ops on Layer 2)."""

    def step_into(self, streams: mx.array, tokens: mx.array, state=None, *, add_streams: bool = False) -> mx.array:
        B, L, wide = streams.shape
        if L > STEP_ROWS or (state is not None and getattr(state, "lengths", None) is not None):
            out = super().__call__(streams, tokens, state)
            return (streams.astype(mx.float32) + out.astype(mx.float32)).astype(streams.dtype) if add_streams else out
        emb, _ = self._lookup_embed(tokens, state, B, L, streams.dtype)
        kv_in = product(self.kv_proj, emb).reshape(B * L, -1)
        T = streams.dtype
        if kv_in.dtype != T:
            kv_in = kv_in.astype(T)
        has_prev = state is not None and state[0] is not None
        prev_in = state[0] if has_prev else self._none_t(T)
        out, new_prev, normed_seq = _kernel("ple_step", ["streams", "kv_in", "prev", "wk", "wq", "wc", "conv_w", "prm"],
                                            ["out", "new_prev", "normed_seq"], _PLE_STEP)(
            inputs=[streams.reshape(B * L, wide), kv_in, prev_in, self._wk, self._wq, self._wc, self._cw, self._eps],
            template=[("T", T), ("N", self.n), ("D", self.dims), ("TG", self._tg), ("L", L),
                      ("HAS_PREV", has_prev), ("ADD_STREAMS", add_streams)],
            grid=(self._tg, B * self.n, 1), threadgroup=(self._tg, 1, 1),
            output_shapes=[(B, L, wide), (B, 9, wide), (B, L, wide)],
            output_dtypes=[T, T, T])
        if state is not None:
            if getattr(state, "want_states", False) and L > 1:
                keep_prev = state[0] if has_prev else mx.zeros((B, 9, wide), dtype=T)
                state.token_conv = (keep_prev, normed_seq)
            state[0] = new_prev
            state.advance(L)
        return out

    def _project_kv(self, emb: mx.array):
        kv = self.kv_proj(emb)
        wide = self.n * self.dims
        return kv[..., :wide], kv[..., wide:]

    def _none_t(self, dtype):
        z = self._zeros.get(dtype)
        if z is None:
            z = self._zeros[dtype] = mx.zeros((4,), dtype=dtype)
        return z

    def __call__(self, streams: mx.array, tokens: mx.array, state=None) -> mx.array:
        return self.step_into(streams, tokens, state, add_streams=False)


def fuse_ple(ple) -> bool:
    if not (mx.metal.is_available() and ple.kernel == 4 and ple.dilation == 3 and ple.dims % 32 == 0):
        return False
    parts = [ple.key_proj, ple.value_proj]
    if all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in parts) and _fusable(parts):
        ple.kv_proj = _concat_quantized(parts)
    elif all(isinstance(m, nn.Linear) and "bias" not in m for m in parts):
        proj = nn.Linear.__new__(nn.Linear)
        nn.Module.__init__(proj)
        proj.weight = mx.concatenate([m.weight for m in parts], axis=0)
        proj.freeze()
        ple.kv_proj = proj
    else:
        return False
    del ple.key_proj, ple.value_proj
    ple._wk = mx.contiguous(ple.norm_key.weight.astype(mx.float32))
    ple._wq = mx.contiguous(ple.norm_query.weight.astype(mx.float32))
    ple._wc = mx.contiguous(ple.norm_conv.weight.astype(mx.float32))
    ple._cw = mx.contiguous(ple.conv1d.weight[:, :, 0].astype(mx.float32))
    ple._eps = mx.array([ple.eps], dtype=mx.float32)
    if ple.dims >= 128 and ple.dims % 4 == 0:
        d4 = ple.dims // 4
        tg = min(512, d4) // 32 * 32
        while tg > 32 and d4 % tg:
            tg -= 32
        ple._tg = tg if d4 % tg == 0 else _tg(ple.dims)
    else:
        ple._tg = _tg(ple.dims)
    ple._zeros = {}
    mx.eval(ple.kv_proj.parameters(), ple._wk, ple._wq, ple._wc, ple._cw, ple._eps)
    ple.__class__ = type("FusedQwen4PLE", (FusedPLE, type(ple)), {})
    return True


class FusedLayer:
    """A decoder layer with the add after its first sublayer in the kernel that norms the streams for its second,
    and its experts and the add after them ``FusedMoe.into`` where that takes the rows."""

    def __call__(self, streams: mx.array, tokens: mx.array, cache=None, extra=None) -> mx.array:
        a, m = self.attn_hyper_connection, self.mlp_hyper_connection
        if not (isinstance(a, FusedGatedResidual) and isinstance(m, FusedGatedResidual)):
            return super().__call__(streams, tokens, cache, extra)
        if "ple" in self:
            if isinstance(self.ple, FusedPLE):
                streams = self.ple.step_into(streams, tokens, extra, add_streams=True)
            else:
                streams = (streams.astype(mx.float32) + self.ple(streams, tokens, extra).astype(mx.float32)).astype(streams.dtype)
        x, weights = a(streams)
        normed, streams = m.norm(streams, (self.mixed(x, cache, extra), weights))
        x, weights = m.read(normed, streams.shape[:-1])
        out = self.mlp.into(x, streams, weights, m.n)
        return out if out is not None else m.put(streams, self.mlp(x), weights)

    def feed(self, streams: mx.array) -> mx.array:
        hc = self.mlp_hyper_connection
        x, weights = hc(streams)
        if isinstance(hc, FusedGatedResidual):
            out = self.mlp.into(x, streams, weights, hc.n)
            if out is not None:
                return out
        return hc.put(streams, self.mlp(x), weights)


def fuse_layer(layer) -> bool:
    """A decoder layer in place; whether its gated delta layer or its attention was fused."""
    lin, done = getattr(layer, "linear_attn", None), False
    if lin is not None and hasattr(lin, "in_proj_qkv"):
        done = fuse_gdn(lin)
    elif lin is None:
        done = fuse_attention(layer.self_attn)
    if "ple" in layer:
        fuse_ple(layer.ple)
    fuse_hyper(layer.attn_hyper_connection), fuse_hyper(layer.mlp_hyper_connection)
    if fuse_moe(layer.mlp):
        layer.__class__ = type("FusedQwen4Layer", (FusedLayer, type(layer)), {})
    return done


def drafts_ok(lm, cache) -> bool:
    """Whether a pass over ``cache`` may feed tokens that are taken back after it (the engine's rewind): one row with
    nothing padded, whose gated delta layers are the kernel's (it records the state after each token), as are the
    n-gram layer's two tokens and the drafting head's streams."""
    from .fuse import USE_GDN_KERNEL

    lin = [layer.linear_attn for layer in lm.model.layers if layer.is_linear]
    if not USE_GDN_KERNEL or not all(getattr(m, "_gdn_ok", False) for m in lin):
        return False
    for c in cache:
        if isinstance(c, ArraysCache):
            if (c.lengths is not None or c.left_padding is not None or len(c.cache) < 2 or c.cache[1] is None
                    or c.cache[1].dtype != mx.float32 or c.cache[1].shape[0] != 1):
                return False
        elif not isinstance(c, BatchKVCache):
            return False
    return True


# What the engine weighs a draft by, in steps of one token (an M4 Pro, 4-bit and 3-bit build): a token more in a
# pass, and a round of the head's drafting.
DRAFT_TOKEN_COST, DRAFT_MODEL_COST, DRAFT_MIN_P = 0.3, 0.4, 0.6


def bind_draft(model, folder=None, head=None) -> bool:
    """The build's drafting head as ``model``'s draft model (``model.mtp``), its layer fused as the model's are;
    False where the build has none, or with LOCALS_QWEN4_DRAFT=0 (the model then loads and runs as without one)."""
    from .models.qwen4_moe import load_draft

    if head is None:
        folder = folder or getattr(model, "_folder", None)
        if folder is None or os.environ.get("LOCALS_QWEN4_DRAFT", "1") == "0":
            return False
        head = load_draft(model, folder)
        if head is None:
            return False
    fuse_layer(head.layers[0]), fuse_hyper(head.hyper_connection_mixer)
    mx.eval(head.parameters())
    head.bind(model)
    for name, default in (("draft_model_cost", DRAFT_MODEL_COST), ("draft_min_p", DRAFT_MIN_P)):
        object.__setattr__(model, name, float(os.environ.get("LOCALS_QWEN4_" + name.upper(), default)))
    head.min_p = model.draft_min_p
    head.depth = int(os.environ.get("LOCALS_QWEN4_DRAFT_DEPTH", head.depth))
    return True


def fuse(model) -> int:
    """Fuse a Qwen4 text model in place. Returns the number of layers changed."""
    n = sum(fuse_layer(layer) for layer in model.model.layers)
    fuse_hyper(model.model.hyper_connection_mixer)
    model.model.hand_over = True  # (a layer at a time to the GPU: see Body)
    mx.eval(model.parameters())
    # (what a token more in a pass costs, in steps: the engine's prompt-lookup drafts weigh it too)
    object.__setattr__(model, "draft_token_cost", float(os.environ.get("LOCALS_QWEN4_DRAFT_TOKEN_COST", DRAFT_TOKEN_COST)))
    bind_draft(model)
    return n
