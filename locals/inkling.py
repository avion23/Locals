"""Inkling 2's one-token step, a visit in a few kernels.

A token passes 48 layer visits (models/inkling2_loop.py), and around each visit's weight reads (attention's
projections, eight experts) the model does a great many small things to vectors of 2304: norms, attention over
depth, the loop's gates, four short convolutions, clips, a bias by distance, a softcapped SwiGLU. As MLX operations
that is about 125 a visit, 6000 a token: 34 ms of a 55 ms step on an M4 Pro, where the weight reads take 21.
Here each stretch between two weight reads is one kernel:

* ``mix``: a norm, attention over depth, the loop's gate and the layer norm; after attention also the convolution
  of its output and the residual. It makes the inputs of attention, of the experts and of the output layer, and
  the messages of the pass before.
* ``kv_prep``: from the projections to the clipped queries, the bias of every distance, and the new key and value
  (their convolutions, clip and norm).
* ``attend``: attention of the one query over a window with its bias, sink and output gate.
* ``route``: the router's scores and its choice of experts.
* ``act``: the softcapped SwiGLU on the experts' interleaved gate and up rows.
* ``combine``: the weighted sum of the experts, its convolution and the residual.

The weight reads stay MLX's (8-bit matrix-vector products, gather_qmm on NVFP4): on one row they run at the memory's
speed already. A step is taken this way for one token a row; a prompt, and a batch's rows still padded, run the reference, as
does a global layer's attention past 1024 tokens (MLX's own; attend_past for one text's few tokens), and both leave
the same cache.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache, BatchRotatingKVCache, KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

from . import inkling_experts as once
from . import qkv
from .models import inkling2_loop as ink
from .multipole_kv import trim_multipole
from .split_kv import SharedBatchSplitKVCache, SplitKVCache

_F32 = mx.float32
_KV = (KVCache, RotatingKVCache, BatchKVCache, BatchRotatingKVCache, qkv.QuantizedKVCache8, qkv.BatchQuantizedKVCache)
SEQ_MAX = 32  # tokens of one text a pass takes in kernels (a forced span, a draft); longer passes: the reference

# Sums over a threadgroup: each lane's value summed over its simdgroup, the simdgroups' sums added by every thread.
_HEADER = """
#pragma clang fp reassociate(off)
#define UNROLL _Pragma("clang loop unroll(full)")
#define REDUCE(n, vals, tots) \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) { const float s_ = simd_sum((vals)[i_]); if (lane == 0) buf[i_][sg] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) { float t_ = 0.0f; for (int g_ = 0; g_ < NS; g_++) t_ += buf[i_][g_]; (tots)[i_] = t_; }
#define REDUCE2(n, vals, tots) \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) { const float s_ = simd_sum((vals)[i_]); if (lane == 0) buf[i_][sg] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    if (sg == 0) for (int i_ = 0; i_ < (n); i_++) { \\
        const float s_ = simd_sum(lane < NS ? buf[i_][lane] : 0.0f); if (lane == 0) red[i_] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) (tots)[i_] = red[i_];
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}
template <typename T> inline float4 load_f4_(const constant T* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
"""

# A GPU thread takes 25 to 45 ns an iteration of a loop, and a step is one chain of kernels, each waiting for the
# one before: a kernel whose threads loop 2000 times costs 70 us however little it computes. So the work is spread
# over a threadgroup of 1024 (the most there is), a few hundred iterations a thread at most.

_MIX_HEAD = """
    constexpr int NS = TG / 32;
    constexpr int DPT = (D + TG - 1) / TG;
    constexpr int NSRC = K + 1;
    const uint j = threadgroup_position_in_grid.x;  // an output a threadgroup: the loop's three gates side by side
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int M = x_shape[0];
    const int moff_rt = int(prm[1]);
    const int jq = Q == 1 ? 0 : int(j);
    threadgroup float buf[NRED][NS];
    threadgroup float red[NRED];

    // the state this reads: x, or after attention the convolution of x plus the residual
    float v[DPT];
    for (int c = 0; c < DPT; c++) {
        const int d = tid + c * TG;
        float val = 0.0f;
        if (d < D) {
            val = float(x[size_t(row) * D + d]);
            if constexpr (CONV) {
                const size_t so = size_t(row) * 3 * D + d, to = size_t(d) * 4;
                float s0, s1, s2;
                if constexpr (SEQ) {  // rows are one text's tokens: a token's earlier inputs are the rows before it
                    const int r = int(row);
                    s0 = r >= 3 ? float(x[size_t(r - 3) * D + d]) : state[size_t(r) * D + d];
                    s1 = r >= 2 ? float(x[size_t(r - 2) * D + d]) : state[size_t(r + 1) * D + d];
                    s2 = r >= 1 ? float(x[size_t(r - 1) * D + d]) : state[size_t(r + 2) * D + d];
                } else {
                    s0 = state[so]; s1 = state[so + D]; s2 = state[so + 2 * D];
                }
                float h = (taps[to] * s0 + taps[to + 1] * s1 + taps[to + 2] * s2 + taps[to + 3] * val + val) * 0.4472135955f;
                h = float(T(h));
                new_state[so] = s1; new_state[so + D] = s2; new_state[so + 2 * D] = val;
                val = ADD ? float(res[size_t(row) * D + d]) + h : h;
                resid[size_t(row) * D + d] = val;
            }
        }
        v[c] = val;
    }
    float one[1], tot1[1];
    one[0] = 0.0f;
    for (int c = 0; c < DPT; c++) one[0] += v[c] * v[c];
    REDUCE2(1, one, tot1)
    const float inv = metal::precise::rsqrt(tot1[0] / D + 1e-6f);
    for (int c = 0; c < DPT; c++) {
        const int d = tid + c * TG;
        v[c] *= inv;
        if (d < D && j == 0) partial[size_t(row) * D + d] = v[c];
    }

    // attention over depth: the block states and this state, by this output's query
    float acc[NSRC], w[NSRC];
    for (int i = 0; i < NSRC; i++) acc[i] = 0.0f;
    for (int c = 0; c < DPT; c++) {
        const int d = tid + c * TG;
        if (d >= D) continue;
        const float qv = queries[size_t(jq) * D + d];
        for (int i = 0; i < NSRC; i++) acc[i] += (i < K ? float(blocks[(size_t(i) * M + row) * D + d]) : v[c]) * qv;
    }
    REDUCE2(NSRC, acc, w)
    const float sc = metal::precise::rsqrt(float(D));
    float mw = -INFINITY, zw = 0.0f;
    for (int i = 0; i < NSRC; i++) mw = max(mw, w[i] * sc);
    for (int i = 0; i < NSRC; i++) { w[i] = metal::precise::exp(w[i] * sc - mw); zw += w[i]; }
    for (int i = 0; i < NSRC; i++) w[i] /= zw;
    float o[DPT];
    for (int c = 0; c < DPT; c++) {
        const int d = tid + c * TG;
        float s = 0.0f;
        if (d < D) for (int i = 0; i < NSRC; i++) s += w[i] * (i < K ? float(blocks[(size_t(i) * M + row) * D + d]) : v[c]);
        o[c] = s;
    }
"""

_MIX_SRC = _MIX_HEAD + """
    // the loop's gate: some of the state forgotten, some of the pass before's message added
    if constexpr (GATE) {
        constexpr int D4 = D / 4;
        threadgroup float on[D];
        threadgroup float mn[D];
        threadgroup float low[RANK];
        float mm[DPT], two[2], tt[2];
        two[0] = 0.0f; two[1] = 0.0f;
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            mm[c] = d < D ? messages[(size_t(row) * MSTRIDE + moff_rt + j) * D + d] : 0.0f;
            two[0] += o[c] * o[c]; two[1] += mm[c] * mm[c];
        }
        REDUCE2(2, two, tt)
        const float io = metal::precise::rsqrt(tt[0] / D + 1e-6f), im = metal::precise::rsqrt(tt[1] / D + 1e-6f);
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            if (d < D) { on[d] = float(GT(o[c] * io)); mn[d] = float(GT(mm[c] * im)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = int(sg); r < RANK; r += NS) {  // coalesced down projection: 1 simdgroup per rank, 32 contiguous lanes
            const size_t base = (size_t(j) * RANK + r) * 2 * D;
            float gp = 0.0f;
            for (int i = int(lane); i < D4; i += 32) {
                const int d = i * 4;
                gp += dot(load_f4_(down + base + d), *((const threadgroup packed_float4*)(on + d)))
                    + dot(load_f4_(down + base + D + d), *((const threadgroup packed_float4*)(mn + d)));
            }
            for (int d = D4 * 4 + int(lane); d < D; d += 32)
                gp += float(down[base + d]) * on[d] + float(down[base + D + d]) * mn[d];
            gp = simd_sum(gp);
            if (lane == 0) low[r] = float(GT(gp));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t jbase = size_t(j) * RANK * D;  // forget/gain transposed to (n, RANK, D) for contiguous d reads
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            if (d >= D) continue;
            float f = 0.0f, gn = 0.0f;
            for (int k = 0; k < RANK; k++) {
                const float lk = low[k];
                const size_t idx = jbase + size_t(k) * D + d;
                f = fma(float(forget[idx]), lk, f);
                gn = fma(float(gain[idx]), lk, gn);
            }
            o[c] = (1.0f - metal::precise::tanh(f)) * o[c] + metal::precise::tanh(gn) * mm[c];
        }
    }

    if constexpr (NORM) {
        float n2[1], nt[1];
        n2[0] = 0.0f;
        for (int c = 0; c < DPT; c++) n2[0] += o[c] * o[c];
        REDUCE2(1, n2, nt)
        const float invj = metal::precise::rsqrt(nt[0] / D + prm[0]);
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            if (d < D) out[(size_t(row) * QO + j) * D + d] = OT(o[c] * invj * float(norm_w[size_t(j % QN) * D + d]));
        }
    } else {
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            if (d < D) out[(size_t(row) * QO + j) * D + d] = OT(o[c]);
        }
    }
"""

_MIX_PREP_SRC = _MIX_HEAD + """
    for (int c = 0; c < DPT; c++) {
        const int d = tid + c * TG;
        if (d < D) o_out[(size_t(row) * Q + j) * D + d] = o[c];
    }
    constexpr int NM = (Q == 1) ? QO : 1;
    float rv[NM + 1], rt[NM + 1];
    rv[0] = 0.0f;
    for (int c = 0; c < DPT; c++) rv[0] += o[c] * o[c];
    float mm[NM][DPT];
    for (int k = 0; k < NM; k++) {
        rv[1 + k] = 0.0f;
        const int mj = (Q == 1) ? k : int(j);
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            const float mv = d < D ? messages[(size_t(row) * MSTRIDE + moff_rt + mj) * D + d] : 0.0f;
            mm[k][c] = mv;
            rv[1 + k] += mv * mv;
        }
    }
    REDUCE2(NM + 1, rv, rt)
    const float io = metal::precise::rsqrt(rt[0] / D + 1e-6f);
    for (int k = 0; k < NM; k++) {
        const int mj = (Q == 1) ? k : int(j);
        const float im = metal::precise::rsqrt(rt[1 + k] / D + 1e-6f);
        const size_t ob = (size_t(row) * QO + mj) * (2 * D);
        for (int c = 0; c < DPT; c++) {
            const int d = tid + c * TG;
            if (d < D) {
                on_mn[ob + d] = GT(o[c] * io);
                on_mn[ob + D + d] = GT(mm[k][c] * im);
            }
        }
    }
"""

_GATE_DOWN_SRC = """
    constexpr int D2 = 2 * D;
    constexpr int D4 = D / 4;
    const uint gidx = threadgroup_position_in_grid.x;
    const uint mb = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const int rpacks = RANK / RGRP;
    const int j = int(gidx) / rpacks;
    const int r0 = (int(gidx) % rpacks) * RGRP;
    const int M = on_mn_shape[0];
    const int m0 = int(mb) * NB;
    const auto wp0 = down + (size_t(j) * RANK + r0) * D2;
    float a[NB][RGRP];
    UNROLL for (int b = 0; b < NB; b++)
        UNROLL for (int rr = 0; rr < RGRP; rr++) a[b][rr] = 0.0f;
    for (int i = int(lane); i < D4; i += 32) {
        const int d = i * 4;
        float4 x0[NB], x1[NB];
        UNROLL for (int b = 0; b < NB; b++) {
            const int mb_i = min(m0 + b, M - 1);
            const auto xp = on_mn + (size_t(mb_i) * QO + j) * D2;
            x0[b] = load_f4_(xp + d);
            x1[b] = load_f4_(xp + D + d);
        }
        UNROLL for (int rr = 0; rr < RGRP; rr++) {
            const auto wpr = wp0 + size_t(rr) * D2;
            const float4 w0 = load_f4_(wpr + d);
            const float4 w1 = load_f4_(wpr + D + d);
            UNROLL for (int b = 0; b < NB; b++) a[b][rr] += dot(w0, x0[b]) + dot(w1, x1[b]);
        }
    }
    UNROLL for (int b = 0; b < NB; b++) {
        if (m0 + b < M) {
            UNROLL for (int rr = 0; rr < RGRP; rr++) {
                const float s = simd_sum(a[b][rr]);
                if (lane == 0) low[(size_t(m0 + b) * QO + j) * RANK + r0 + rr] = float(GT(s));
            }
        }
    }
"""

_GATE_UP_SRC = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint j = threadgroup_position_in_grid.y;
    const uint mb = threadgroup_position_in_grid.z;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int d = int(tile * TG + tid);
    const int M = o_in_shape[0];
    const int m0 = int(mb) * NB;
    const int moff_rt = int(prm[1]);
    const int jq = Q == 1 ? 0 : int(j);
    constexpr int NS = TG / 32;
    threadgroup float low_s[NB][RANK];
    for (int r = int(tid); r < RANK; r += TG) {
        UNROLL for (int b = 0; b < NB; b++) low_s[b][r] = low[(size_t(min(m0 + b, M - 1)) * QO + j) * RANK + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq[NB];
    UNROLL for (int b = 0; b < NB; b++) sq[b] = 0.0f;
    if (d < D) {
        const size_t jbase = size_t(j) * RANK * D + d;
        float f[NB], gn[NB];
        UNROLL for (int b = 0; b < NB; b++) { f[b] = 0.0f; gn[b] = 0.0f; }
        for (int k = 0; k < RANK; k++) {
            const size_t idx = jbase + size_t(k) * D;
            const float fw = float(forget[idx]), gw = float(gain[idx]);
            UNROLL for (int b = 0; b < NB; b++) {
                const float lk = low_s[b][k];
                f[b] = fma(fw, lk, f[b]);
                gn[b] = fma(gw, lk, gn[b]);
            }
        }
        UNROLL for (int b = 0; b < NB; b++) {
            if (m0 + b < M) {
                const int mi = m0 + b;
                const float go = (1.0f - metal::precise::tanh(f[b])) * o_in[(size_t(mi) * Q + jq) * D + d]
                               + metal::precise::tanh(gn[b]) * messages[(size_t(mi) * MSTRIDE + moff_rt + j) * D + d];
                go_out[(size_t(mi) * QO + j) * D + d] = go;
                sq[b] = go * go;
            }
        }
    }
    threadgroup float sbuf[NB][NS];
    UNROLL for (int b = 0; b < NB; b++) {
        const float ss = simd_sum(sq[b]);
        if (lane == 0) sbuf[b][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && int(lane) < NB) {
        float tot = 0.0f;
        for (int g = 0; g < NS; g++) tot += sbuf[lane][g];
        if (m0 + int(lane) < M) part_sq[(size_t(m0 + int(lane)) * QO + j) * NTILES + tile] = tot;
    }
"""

_GATE_NORM_SRC = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint j = threadgroup_position_in_grid.y;
    const uint m = threadgroup_position_in_grid.z;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float inv_s;
    if (sg == 0) {
        const size_t pbase = (size_t(m) * QO + j) * NTILES;
        float s = 0.0f;
        for (int t = int(lane); t < NTILES; t += 32) s += part_sq[pbase + t];
        s = simd_sum(s);
        if (lane == 0) inv_s = metal::precise::rsqrt(s / D + prm[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int d = int(tile * TG + tid);
    if (d >= D) return;
    const size_t idx = (size_t(m) * QO + j) * D + d;
    out[idx] = OT(go_in[idx] * inv_s * float(norm_w[size_t(j % QN) * D + d]));
"""

_KV_SRC = """
    constexpr int NS = TG / 32;
    constexpr int C = HKV * HD;
    constexpr int D4 = D / 4;
    constexpr int R4 = R / 4;
    const uint h = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int M = xq_shape[0];
    const float qk_thr = prm[0], rel_thr = prm[1], eps = prm[2];
    const float tau_ = TAU ? tau[row] : 1.0f;
    threadgroup float buf[9][NS];
    threadgroup float rr[DR];

    // the head's sink logit, and in a global layer its key and value taps: small projections of the inputs
    float nine[9], dots[9];
    for (int i = 0; i < 9; i++) nine[i] = 0.0f;
    const auto xqp = xq + size_t(row) * D;
    const auto swp = sink_w + size_t(h) * D;
    for (int i = int(t); i < D4; i += TG) {
        const int d = i * 4;
        nine[0] += dot(load_f4_(xqp + d), load_f4_(swp + d));
        if constexpr (DYN) {
            if (h < HKV) {
                const float4 kx = load_f4_(xk + size_t(row) * D + d);
                const float4 vx = load_f4_(xv + size_t(row) * D + d);
                for (int lag = 0; lag < 4; lag++) {
                    nine[1 + lag] += dot(kx, load_f4_(kdyn_w + size_t(h * 4 + lag) * D + d));
                    nine[5 + lag] += dot(vx, load_f4_(vdyn_w + size_t(h * 4 + lag) * D + d));
                }
            }
        }
    }
    for (int d = D4 * 4 + int(t); d < D; d += TG) {
        nine[0] += float(xqp[d]) * float(swp[d]);
        if constexpr (DYN) {
            if (h < HKV) {
                const float kx = float(xk[size_t(row) * D + d]), vx = float(xv[size_t(row) * D + d]);
                for (int lag = 0; lag < 4; lag++) {
                    nine[1 + lag] += kx * float(kdyn_w[size_t(h * 4 + lag) * D + d]);
                    nine[5 + lag] += vx * float(vdyn_w[size_t(h * 4 + lag) * D + d]);
                }
            }
        }
    }
    REDUCE(DYN ? 9 : 1, nine, dots)
    if (t == 0) sinks[size_t(row) * HQ + h] = T(dots[0]);

    float four[4], tot[4];
    const float qy = t < HD ? float(q[size_t(row) * QW + QOFF + h * HD + t]) * float(qscale[h * HD + t]) : 0.0f;
    const float ry = t < DR ? float(r[size_t(row) * RW + ROFF + h * DR + t]) * float(rscale[h * DR + t]) : 0.0f;
    float ky = 0.0f, vy = 0.0f;
    if (h < HKV && t < HD) {  // this key/value head's channel: the short convolutions over the last 4 tokens
        const int c = h * HD + t;
        const size_t so = size_t(row) * 3 * C + c;
        const float kx = float(k[size_t(row) * KW + KOFF + c]), vx = float(v[size_t(row) * VW + VOFF + c]);
        float k0, k1, k2, v0, v1, v2;
        if constexpr (SEQ) {  // rows are one text's tokens: a token's earlier inputs are the rows before it
            const int r = int(row);
            k0 = r >= 3 ? float(k[size_t(r - 3) * KW + KOFF + c]) : kstate[size_t(r) * C + c];
            k1 = r >= 2 ? float(k[size_t(r - 2) * KW + KOFF + c]) : kstate[size_t(r + 1) * C + c];
            k2 = r >= 1 ? float(k[size_t(r - 1) * KW + KOFF + c]) : kstate[size_t(r + 2) * C + c];
            v0 = r >= 3 ? float(v[size_t(r - 3) * VW + VOFF + c]) : vstate[size_t(r) * C + c];
            v1 = r >= 2 ? float(v[size_t(r - 2) * VW + VOFF + c]) : vstate[size_t(r + 1) * C + c];
            v2 = r >= 1 ? float(v[size_t(r - 1) * VW + VOFF + c]) : vstate[size_t(r + 2) * C + c];
        } else {
            k0 = kstate[so]; k1 = kstate[so + C]; k2 = kstate[so + 2 * C];
            v0 = vstate[so]; v1 = vstate[so + C]; v2 = vstate[so + 2 * C];
        }
        float kc, vc;
        if constexpr (DYN) {  // taps by lag (0: the token), learned ones plus this token's own, per head
            kc = ((float(ktaps[c]) + float(T(dots[1]))) * kx + (float(ktaps[C + c]) + float(T(dots[2]))) * k2
                + (float(ktaps[2 * C + c]) + float(T(dots[3]))) * k1 + (float(ktaps[3 * C + c]) + float(T(dots[4]))) * k0
                + kx) * 0.3333333333f;
            vc = ((float(vtaps[c]) + float(T(dots[5]))) * vx + (float(vtaps[C + c]) + float(T(dots[6]))) * v2
                + (float(vtaps[2 * C + c]) + float(T(dots[7]))) * v1 + (float(vtaps[3 * C + c]) + float(T(dots[8]))) * v0
                + vx) * 0.3333333333f;
        } else {
            const size_t to = size_t(c) * 4;
            kc = (float(ktaps[to]) * k0 + float(ktaps[to + 1]) * k1 + float(ktaps[to + 2]) * k2 + float(ktaps[to + 3]) * kx + kx)
                * 0.4472135955f;
            vc = (float(vtaps[to]) * v0 + float(vtaps[to + 1]) * v1 + float(vtaps[to + 2]) * v2 + float(vtaps[to + 3]) * vx + vx)
                * 0.4472135955f;
        }
        ky = float(T(kc)); vy = float(T(vc));
        kstate_new[so] = k1; kstate_new[so + C] = k2; kstate_new[so + 2 * C] = kx;
        vstate_new[so] = v1; vstate_new[so + C] = v2; vstate_new[so + 2 * C] = vx;
    }
    four[0] = qy * qy; four[1] = ry * ry; four[2] = ky * ky; four[3] = vy * vy;
    REDUCE(4, four, tot)

    if (t < HD) {
        float qv = float(T(qy * min(qk_thr / (metal::precise::sqrt(tot[0]) + 1e-6f), 1.0f)));
        if constexpr (TAU) qv = float(T(qv * tau_));
        qo[(size_t(row) * HQ + h) * HD + t] = T(qv);
        if (h < HKV) {
            const size_t xo = KV_SEQ ? (size_t(h) * M + row) * HD + t : (size_t(row) * HKV + h) * HD + t;
            ko[xo] = T(ky * min(qk_thr / (metal::precise::sqrt(tot[2]) + 1e-6f), 1.0f));
            vo[xo] = T(vy * metal::precise::rsqrt(tot[3] / HD + eps));
        }
    }
    if (t < DR) {
        float rv = float(T(ry * min(rel_thr / (metal::precise::sqrt(tot[1]) + 1e-6f), 1.0f)));
        if constexpr (TAU) rv = float(T(rv * tau_));
        rr[t] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = int(t); j < R4; j += TG) {
        const int d = j * 4;
        float4 b = float4(0.0f);
        for (int i = 0; i < DR; i++) b = fma(load_f4_(proj + size_t(i) * R + d), rr[i], b);
        const size_t bo = (size_t(row) * HQ + h) * R + d;
        bias[bo] = T(b.x); bias[bo + 1] = T(b.y); bias[bo + 2] = T(b.z); bias[bo + 3] = T(b.w);
    }
    for (int d = R4 * 4 + int(t); d < R; d += TG) {
        float b = 0.0f;
        for (int i = 0; i < DR; i++) b += rr[i] * float(proj[size_t(i) * R + d]);
        bias[(size_t(row) * HQ + h) * R + d] = T(b);
    }
"""

_ATTEND_SRC = """
    constexpr int NS = 4;
    constexpr int G = HQ / HKV;
    constexpr int P4 = (HD + 127) / 128;
    constexpr bool FULL = (HD == P4 * 128);
    const uint block_id = threadgroup_position_in_grid.x;
    const uint kvh = block_id / NSPLIT;
    const uint sp = block_id % NSPLIT;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int S = keys_shape[2], M = q_shape[0];
    const int idx = ((meta[0] % S) + S) % S;
    const int brow = SEQ ? 0 : int(row);
    const int count = counts[brow];
    const float scale = prm[0];
    const device T* kp = keys + size_t(brow) * keys_strides[0] + size_t(kvh) * keys_strides[1];
    const device T* vp = values + size_t(brow) * values_strides[0] + size_t(kvh) * values_strides[1];
    const size_t ks2 = keys_strides[2], vs2 = values_strides[2];
    const size_t ks3 = keys_strides[3], vs3 = values_strides[3];
    const size_t qb = (size_t(row) * HQ + kvh * G) * HD;

    const int last = SEQ ? S - M + int(row) : S - 1;
    const int first = max(0, max(S - count, WINDOW > 0 ? last - WINDOW + 1 : 0));
    const int total = max(0, last - first + 1);
    const int chunk = (total + NSPLIT - 1) / NSPLIT;
    const int k_beg = first + int(sp) * chunk;
    const int k_end = min(last + 1, k_beg + chunk);

    float4 qv[G][P4];
    float4 oc[G][P4];
    float mc[G], lc[G];
    UNROLL for (int g = 0; g < G; g++) {
        mc[g] = -INFINITY;
        lc[g] = 0.0f;
        UNROLL for (int c = 0; c < P4; c++) {
            const int d = c * 128 + int(lane) * 4;
            qv[g][c] = (FULL || d < HD) ? (load_f4_(q + qb + size_t(g) * HD + d) * scale) : float4(0.0f);
            oc[g][c] = float4(0.0f);
        }
    }

    for (int place = k_beg + int(sg); place < k_end; place += NS) {
        const size_t slot = size_t((place + idx) % S);
        const device T* ks = kp + slot * ks2;
        const device T* vs = vp + slot * vs2;
        float4 kk[P4], vv[P4];
        UNROLL for (int c = 0; c < P4; c++) {
            const int d = c * 128 + int(lane) * 4;
            if (FULL || d < HD) {
                kk[c] = (ks3 == 1) ? load_f4_(ks + d) : float4(float(ks[size_t(d) * ks3]), float(ks[size_t(d + 1) * ks3]), float(ks[size_t(d + 2) * ks3]), float(ks[size_t(d + 3) * ks3]));
                vv[c] = (vs3 == 1) ? load_f4_(vs + d) : float4(float(vs[size_t(d) * vs3]), float(vs[size_t(d + 1) * vs3]), float(vs[size_t(d + 2) * vs3]), float(vs[size_t(d + 3) * vs3]));
            } else {
                kk[c] = float4(0.0f);
                vv[c] = float4(0.0f);
            }
        }
        const int dist = last - place;
        UNROLL for (int g = 0; g < G; g++) {
            float dq = 0.0f;
            UNROLL for (int c = 0; c < P4; c++) dq += dot(qv[g][c], kk[c]);
            const float b_rel = dist < R ? float(bias[(size_t(row) * HQ + kvh * G + g) * R + dist]) : 0.0f;
            const float s = simd_sum(dq) + b_rel;
            if (s == -INFINITY) continue;
            if (s > mc[g]) {
                const float alpha = (mc[g] == -INFINITY) ? 0.0f : metal::precise::exp(mc[g] - s);
                lc[g] = fma(lc[g], alpha, 1.0f);
                UNROLL for (int c = 0; c < P4; c++) oc[g][c] = fma(oc[g][c], alpha, vv[c]);
                mc[g] = s;
            } else {
                const float e = (s == mc[g]) ? 1.0f : metal::precise::exp(s - mc[g]);
                lc[g] += e;
                UNROLL for (int c = 0; c < P4; c++) oc[g][c] = fma(vv[c], e, oc[g][c]);
            }
        }
    }

    threadgroup float sm[G][NS];
    threadgroup float sl[G][NS];
    threadgroup float4 so[G][NS][P4 * 32];
    UNROLL for (int g = 0; g < G; g++) {
        if (lane == 0) {
            sm[g][sg] = mc[g];
            sl[g][sg] = lc[g];
        }
        UNROLL for (int c = 0; c < P4; c++) {
            so[g][sg][c * 32 + lane] = oc[g][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = int(sg); g < G; g += NS) {
        const size_t h = kvh * G + size_t(g);
        if constexpr (NSPLIT == 1) {
            const float sink = float(sinks[size_t(row) * HQ + h]);
            float m = sink;
            UNROLL for (int s_i = 0; s_i < NS; s_i++) m = max(m, sm[g][s_i]);
            float z = (sink > -INFINITY && m > -INFINITY) ? metal::precise::exp(sink - m) : 0.0f;
            float4 acc[P4];
            UNROLL for (int c = 0; c < P4; c++) acc[c] = float4(0.0f);
            if (m > -INFINITY) {
                UNROLL for (int s_i = 0; s_i < NS; s_i++) {
                    const float l_i = sl[g][s_i];
                    if (l_i > 0.0f) {
                        const float w = metal::precise::exp(sm[g][s_i] - m);
                        z += l_i * w;
                        UNROLL for (int c = 0; c < P4; c++) acc[c] = fma(so[g][s_i][c * 32 + lane], w, acc[c]);
                    }
                }
            }
            const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
            UNROLL for (int c = 0; c < P4; c++) {
                const int d = c * 128 + int(lane) * 4;
                if (FULL || d < HD) {
                    const size_t at = h * HD + size_t(d);
                    const float4 gv = load_f4_(gate + size_t(row) * GW + GOFF + at);
                    const size_t oo = size_t(row) * HQ * HD + at;
                    out[oo + 0] = T(float(T(acc[c].x * inv_z)) * sigmoid_(gv.x));
                    out[oo + 1] = T(float(T(acc[c].y * inv_z)) * sigmoid_(gv.y));
                    out[oo + 2] = T(float(T(acc[c].z * inv_z)) * sigmoid_(gv.z));
                    out[oo + 3] = T(float(T(acc[c].w * inv_z)) * sigmoid_(gv.w));
                }
            }
        } else {
            float m = -INFINITY;
            UNROLL for (int s_i = 0; s_i < NS; s_i++) m = max(m, sm[g][s_i]);
            float l = 0.0f;
            float4 acc[P4];
            UNROLL for (int c = 0; c < P4; c++) acc[c] = float4(0.0f);
            if (m > -INFINITY) {
                UNROLL for (int s_i = 0; s_i < NS; s_i++) {
                    const float l_i = sl[g][s_i];
                    if (l_i > 0.0f) {
                        const float w = metal::precise::exp(sm[g][s_i] - m);
                        l += l_i * w;
                        UNROLL for (int c = 0; c < P4; c++) acc[c] = fma(so[g][s_i][c * 32 + lane], w, acc[c]);
                    }
                }
            }
            const size_t ml_idx = size_t(sp * M + row) * HQ + h;
            if (lane == 0) {
                part_m[ml_idx] = m;
                part_l[ml_idx] = l;
            }
            const size_t po = ml_idx * HD;
            UNROLL for (int c = 0; c < P4; c++) {
                const int d = c * 128 + int(lane) * 4;
                if (FULL || d < HD) {
                    *((device packed_float4*)(part_o + po + d)) = acc[c];
                }
            }
        }
    }
"""

_ATTEND_2SEG_SRC = """
    constexpr int NS = 4;
    constexpr int G = HQ / HKV;
    constexpr int P4 = (HD + 127) / 128;
    constexpr bool FULL = (HD == P4 * 128);
    const uint block_id = threadgroup_position_in_grid.x;
    const uint kvh = block_id / NSPLIT;
    const uint sp = block_id % NSPLIT;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int M = q_shape[0];
    const int P_LEN = pkeys_shape[2];
    const int tail_len = meta[1];
    const int brow = SEQ ? 0 : int(row);
    const int pad_b = SEQ ? 0 : pads[brow];
    const int count = counts[brow];
    const float scale = prm[0];
    const device T* pkp = pkeys + size_t(kvh) * pkeys_strides[1];
    const device T* pvp = pvalues + size_t(kvh) * pvalues_strides[1];
    const size_t p_ks2 = pkeys_strides[2], p_vs2 = pvalues_strides[2];
    const size_t p_ks3 = pkeys_strides[3], p_vs3 = pvalues_strides[3];
    const device T* tkp = tkeys + size_t(brow) * tkeys_strides[0] + size_t(kvh) * tkeys_strides[1];
    const device T* tvp = tvalues + size_t(brow) * tvalues_strides[0] + size_t(kvh) * tvalues_strides[1];
    const size_t t_ks2 = tkeys_strides[2], t_vs2 = tvalues_strides[2];
    const size_t t_ks3 = tkeys_strides[3], t_vs3 = tvalues_strides[3];
    const size_t qb = (size_t(row) * HQ + kvh * G) * HD;

    const int s_tot = P_LEN + tail_len;
    const int last = SEQ ? (s_tot - M + int(row)) : (count - 1);
    const int first = SEQ ? max(0, s_tot - count) : 0;
    const int total = max(0, last - first + 1);
    const int chunk = (total + NSPLIT - 1) / NSPLIT;
    const int k_beg = first + int(sp) * chunk;
    const int k_end = min(last + 1, k_beg + chunk);

    float4 qv[G][P4];
    float4 oc[G][P4];
    float mc[G], lc[G];
    UNROLL for (int g = 0; g < G; g++) {
        mc[g] = -INFINITY;
        lc[g] = 0.0f;
        UNROLL for (int c = 0; c < P4; c++) {
            const int d = c * 128 + int(lane) * 4;
            qv[g][c] = (FULL || d < HD) ? (load_f4_(q + qb + size_t(g) * HD + d) * scale) : float4(0.0f);
            oc[g][c] = float4(0.0f);
        }
    }

    for (int place = k_beg + int(sg); place < k_end; place += NS) {
        const bool in_pfx = (place < P_LEN);
        const device T* ks = in_pfx
            ? (pkp + size_t(place) * p_ks2)
            : (tkp + size_t(pad_b + place - P_LEN) * t_ks2);
        const device T* vs = in_pfx
            ? (pvp + size_t(place) * p_vs2)
            : (tvp + size_t(pad_b + place - P_LEN) * t_vs2);
        const size_t ks3 = in_pfx ? p_ks3 : t_ks3;
        const size_t vs3 = in_pfx ? p_vs3 : t_vs3;
        float4 kk[P4], vv[P4];
        UNROLL for (int c = 0; c < P4; c++) {
            const int d = c * 128 + int(lane) * 4;
            if (FULL || d < HD) {
                kk[c] = (ks3 == 1) ? load_f4_(ks + d) : float4(float(ks[size_t(d) * ks3]), float(ks[size_t(d + 1) * ks3]), float(ks[size_t(d + 2) * ks3]), float(ks[size_t(d + 3) * ks3]));
                vv[c] = (vs3 == 1) ? load_f4_(vs + d) : float4(float(vs[size_t(d) * vs3]), float(vs[size_t(d + 1) * vs3]), float(vs[size_t(d + 2) * vs3]), float(vs[size_t(d + 3) * vs3]));
            } else {
                kk[c] = float4(0.0f);
                vv[c] = float4(0.0f);
            }
        }
        const int dist = last - place;
        UNROLL for (int g = 0; g < G; g++) {
            float dq = 0.0f;
            UNROLL for (int c = 0; c < P4; c++) dq += dot(qv[g][c], kk[c]);
            const float b_rel = dist < R ? float(bias[(size_t(row) * HQ + kvh * G + g) * R + dist]) : 0.0f;
            const float s = simd_sum(dq) + b_rel;
            if (s == -INFINITY) continue;
            if (s > mc[g]) {
                const float alpha = (mc[g] == -INFINITY) ? 0.0f : metal::precise::exp(mc[g] - s);
                lc[g] = fma(lc[g], alpha, 1.0f);
                UNROLL for (int c = 0; c < P4; c++) oc[g][c] = fma(oc[g][c], alpha, vv[c]);
                mc[g] = s;
            } else {
                const float e = (s == mc[g]) ? 1.0f : metal::precise::exp(s - mc[g]);
                lc[g] += e;
                UNROLL for (int c = 0; c < P4; c++) oc[g][c] = fma(vv[c], e, oc[g][c]);
            }
        }
    }

    threadgroup float sm[G][NS];
    threadgroup float sl[G][NS];
    threadgroup float4 so[G][NS][P4 * 32];
    UNROLL for (int g = 0; g < G; g++) {
        if (lane == 0) {
            sm[g][sg] = mc[g];
            sl[g][sg] = lc[g];
        }
        UNROLL for (int c = 0; c < P4; c++) {
            so[g][sg][c * 32 + lane] = oc[g][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = int(sg); g < G; g += NS) {
        const size_t h = kvh * G + size_t(g);
        if constexpr (NSPLIT == 1) {
            const float sink = float(sinks[size_t(row) * HQ + h]);
            float m = sink;
            UNROLL for (int s_i = 0; s_i < NS; s_i++) m = max(m, sm[g][s_i]);
            float z = (sink > -INFINITY && m > -INFINITY) ? metal::precise::exp(sink - m) : 0.0f;
            float4 acc[P4];
            UNROLL for (int c = 0; c < P4; c++) acc[c] = float4(0.0f);
            if (m > -INFINITY) {
                UNROLL for (int s_i = 0; s_i < NS; s_i++) {
                    const float l_i = sl[g][s_i];
                    if (l_i > 0.0f) {
                        const float w = metal::precise::exp(sm[g][s_i] - m);
                        z += l_i * w;
                        UNROLL for (int c = 0; c < P4; c++) acc[c] = fma(so[g][s_i][c * 32 + lane], w, acc[c]);
                    }
                }
            }
            const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
            UNROLL for (int c = 0; c < P4; c++) {
                const int d = c * 128 + int(lane) * 4;
                if (FULL || d < HD) {
                    const size_t at = h * HD + size_t(d);
                    const float4 gv = load_f4_(gate + size_t(row) * GW + GOFF + at);
                    const size_t oo = size_t(row) * HQ * HD + at;
                    out[oo + 0] = T(float(T(acc[c].x * inv_z)) * sigmoid_(gv.x));
                    out[oo + 1] = T(float(T(acc[c].y * inv_z)) * sigmoid_(gv.y));
                    out[oo + 2] = T(float(T(acc[c].z * inv_z)) * sigmoid_(gv.z));
                    out[oo + 3] = T(float(T(acc[c].w * inv_z)) * sigmoid_(gv.w));
                }
            }
        } else {
            float m = -INFINITY;
            UNROLL for (int s_i = 0; s_i < NS; s_i++) m = max(m, sm[g][s_i]);
            float l = 0.0f;
            float4 acc[P4];
            UNROLL for (int c = 0; c < P4; c++) acc[c] = float4(0.0f);
            if (m > -INFINITY) {
                UNROLL for (int s_i = 0; s_i < NS; s_i++) {
                    const float l_i = sl[g][s_i];
                    if (l_i > 0.0f) {
                        const float w = metal::precise::exp(sm[g][s_i] - m);
                        l += l_i * w;
                        UNROLL for (int c = 0; c < P4; c++) acc[c] = fma(so[g][s_i][c * 32 + lane], w, acc[c]);
                    }
                }
            }
            const size_t ml_idx = size_t(sp * M + row) * HQ + h;
            if (lane == 0) {
                part_m[ml_idx] = m;
                part_l[ml_idx] = l;
            }
            const size_t po = ml_idx * HD;
            UNROLL for (int c = 0; c < P4; c++) {
                const int d = c * 128 + int(lane) * 4;
                if (FULL || d < HD) {
                    *((device packed_float4*)(part_o + po + d)) = acc[c];
                }
            }
        }
    }
"""

_ROUTE_DOTS_SRC = """
    constexpr int D4 = D / 4, NSG = 4;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint mb = threadgroup_position_in_grid.y;
    const int e = int(threadgroup_position_in_grid.x * NSG + sg);
    if (e >= E) return;
    const int M = x_shape[0];
    const int m0 = int(mb) * NB;
    const device WT* wp = w + size_t(e) * D;
    float a[NB];
    UNROLL for (int b = 0; b < NB; b++) a[b] = 0.0f;
    for (int i = int(lane); i < D4; i += 32) {
        const float4 wv = load_f4_<WT>(wp + i * 4);
        UNROLL for (int b = 0; b < NB; b++) {
            const int mi = min(m0 + b, M - 1);
            a[b] += dot(load_f4_<T>(x + size_t(mi) * D + i * 4), wv);
        }
    }
    for (int d = D4 * 4 + int(lane); d < D; d += 32) {
        const float wv = float(wp[d]);
        UNROLL for (int b = 0; b < NB; b++) {
            const int mi = min(m0 + b, M - 1);
            a[b] += float(x[size_t(mi) * D + d]) * wv;
        }
    }
    UNROLL for (int b = 0; b < NB; b++) {
        const float s = simd_sum(a[b]);
        if (lane == 0 && m0 + b < M) {
            const float sv = sigmoid_(s);
            scores[size_t(m0 + b) * E + e] = isnan(sv) ? 0.0f : sv;
        }
    }
"""

_ROUTE_PICK_SRC = """
    constexpr int PER = (E + 31) / 32;
    const uint row = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    float sc[PER], sb[PER];
    bool avail[PER];
    UNROLL for (int j = 0; j < PER; j++) {
        const int e = int(lane) + 32 * j;
        if (e < E) {
            const float s = scores[size_t(row) * E + e];
            const float b_val = s + float(bias[e]);
            sc[j] = s;
            sb[j] = isnan(b_val) ? -INFINITY : b_val;
            avail[j] = true;
        } else {
            sc[j] = 0.0f;
            sb[j] = -INFINITY;
            avail[j] = false;
        }
    }
    float picked[K];
    uint which[K];
    UNROLL for (int r = 0; r < K; r++) {
        float best = -INFINITY;
        uint best_e = uint(E);
        UNROLL for (int j = 0; j < PER; j++) {
            const uint e = lane + 32u * uint(j);
            if (avail[j] && (best_e == uint(E) || sb[j] > best)) { best = sb[j]; best_e = e; }
        }
        const float top = simd_max(best);
        const uint win = min(simd_min((best_e < uint(E) && best == top) ? best_e : uint(E)), uint(E - 1));
        float win_sc = 0.0f;
        UNROLL for (int j = 0; j < PER; j++) {
            if (lane + 32u * uint(j) == win) {
                win_sc = avail[j] ? sc[j] : 0.0f;
                avail[j] = false;
            }
        }
        picked[r] = simd_sum(win_sc);
        which[r] = win;
    }
    if (lane == 0) {
        float sum = 0.0f;
        UNROLL for (int r = 0; r < K; r++) sum += picked[r];
        const float inv = prm[0] / (sum + 1e-20f);
        UNROLL for (int r = 0; r < K; r++) {
            inds[size_t(row) * K + r] = which[r];
            weights[size_t(row) * K + r] = picked[r] * inv;
        }
    }
"""

# Fused 3-input 8-bit affine QMV over c.stack (q/r/gate from xq, k from xk, v from xv) at M=1.
_QKV3_Q8_SRC = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    const int row0 = int(threadgroup_position_in_grid.x * NSG + sg) * 4;
    if (row0 >= N) return;
    constexpr int WROW = K / 4;
    constexpr int GROW = K / 64;
    const device T* xp = (row0 < N1 ? xq : (row0 < N2 ? xk : xv)) + lid * 8;
    const device uint* wp = w + size_t(row0) * WROW + lid * 2;
    const device ST* sp = sc + size_t(row0) * GROW + lid / 8;
    const device ST* bp = bi + size_t(row0) * GROW + lid / 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k + int(lid) * 8 < K; k += 256) {
        const float4 xa = load_f4_<T>(xp + k);
        const float4 xb = load_f4_<T>(xp + k + 4);
        const float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
        for (int r = 0; r < 4; r++) {
            const uint2 u = *((const device uint2*)(wp + size_t(r) * WROW));
            const float d = fma(float(u.x & 0xffu), xa.x,
                            fma(float((u.x >> 8) & 0xffu), xa.y,
                            fma(float((u.x >> 16) & 0xffu), xa.z,
                            fma(float(u.x >> 24), xa.w,
                            fma(float(u.y & 0xffu), xb.x,
                            fma(float((u.y >> 8) & 0xffu), xb.y,
                            fma(float((u.y >> 16) & 0xffu), xb.z,
                                float(u.y >> 24) * xb.w)))))));
            acc[r] = fma(d, float(sp[size_t(r) * GROW]), fma(xsum, float(bp[size_t(r) * GROW]), acc[r]));
        }
        wp += 64;
        sp += 4;
        bp += 4;
    }
    for (int r = 0; r < 4; r++) {
        const float v = simd_sum(acc[r]);
        if (lid == 0) out[row0 + r] = T(v);
    }
"""

_ACT_SRC = """
    const uint i = thread_position_in_grid.x;
    const float g = float(gu[size_t(i) * 2]), u = float(gu[size_t(i) * 2 + 1]);
    const float gc = prm[0], uc = prm[1];
    out[i] = T(metal::precise::tanh(g / gc) * gc * sigmoid_(g) * metal::precise::tanh(u / uc) * uc);
"""

_COMBINE_SRC = """
    const uint d = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    float ysum[4];  // the experts' sum of this token, and (rows one text's tokens) of the three before it
    for (int j = 0; j < 4; j++) {
        const int r = int(row) - 3 + j;
        ysum[j] = 0.0f;
        if (r < 0 || (j < 3 && !SEQ)) continue;
        float y = 0.0f;
        for (int k = 0; k < K; k++) y += float(ys[(size_t(r) * K + k) * D + d]) * weights[size_t(r) * K + k];
        ysum[j] = float(T(y));
    }
    const float y = ysum[3];
    const size_t so = size_t(row) * 3 * D + d, to = size_t(d) * 4;
    float s0, s1, s2;
    if (SEQ) {
        const int r = int(row);
        s0 = r >= 3 ? ysum[0] : state[size_t(r) * D + d];
        s1 = r >= 2 ? ysum[1] : state[size_t(r + 1) * D + d];
        s2 = r >= 1 ? ysum[2] : state[size_t(r + 2) * D + d];
    } else {
        s0 = state[so]; s1 = state[so + D]; s2 = state[so + 2 * D];
    }
    float h = (taps[to] * s0 + taps[to + 1] * s1 + taps[to + 2] * s2 + taps[to + 3] * y + y) * 0.4472135955f;
    h = float(T(h));
    new_state[so] = s1; new_state[so + D] = s2; new_state[so + 2 * D] = y;
    out[size_t(row) * D + d] = T(resid[size_t(row) * D + d] + h);
"""

# combine for a build with an adapter: the experts' sum without its part along a direction (ink.without), which is a
# sum over all of D, so a threadgroup of 1,024 takes a token and a thread the dimensions 1,024 apart. As a kernel of
# its own before combine it was one more link in the step's chain, 1.5 ms a step over the 48 visits.
_COMBINE_WITHOUT_SRC = """
    constexpr int NS = TG / 32;
    constexpr int P = (D + TG - 1) / TG;
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float buf[4][NS];
    threadgroup float red[4];
    float ysum[4][P];
    float part[4], along[4];
    for (int j = 0; j < 4; j++) {
        const int r = int(row) - 3 + j;
        part[j] = 0.0f;
        for (int c = 0; c < P; c++) {
            const int d = int(t) + c * TG;
            ysum[j][c] = 0.0f;
            if (d >= D || r < 0 || (j < 3 && !SEQ)) continue;
            float y = 0.0f;
            for (int k = 0; k < K; k++) y += float(ys[(size_t(r) * K + k) * D + d]) * weights[size_t(r) * K + k];
            ysum[j][c] = y;
            part[j] += y * dir[d];
        }
    }
    REDUCE2(4, part, along)
    for (int c = 0; c < P; c++) {
        const int d = int(t) + c * TG;
        if (d >= D) continue;
        float yv[4];
        for (int j = 0; j < 4; j++) yv[j] = float(T(ysum[j][c] - along[j] * dir[d]));
        const float y = yv[3];
        const size_t so = size_t(row) * 3 * D + d, to = size_t(d) * 4;
        float s0, s1, s2;
        if (SEQ) {
            const int r = int(row);
            s0 = r >= 3 ? yv[0] : state[size_t(r) * D + d];
            s1 = r >= 2 ? yv[1] : state[size_t(r + 1) * D + d];
            s2 = r >= 1 ? yv[2] : state[size_t(r + 2) * D + d];
        } else {
            s0 = state[so]; s1 = state[so + D]; s2 = state[so + 2 * D];
        }
        float h = (taps[to] * s0 + taps[to + 1] * s1 + taps[to + 2] * s2 + taps[to + 3] * y + y) * 0.4472135955f;
        h = float(T(h));
        new_state[so] = s1; new_state[so + D] = s2; new_state[so + 2 * D] = y;
        out[size_t(row) * D + d] = T(resid[size_t(row) * D + d] + h);
    }
"""

_MMA_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp reassociate(off)
#define UNROLL _Pragma("clang loop unroll(full)")
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
template <typename T> inline half4 load_h4_(const device T* p);
template <> inline half4 load_h4_<float>(const device float* p) { return half4(*((const device packed_float4*)p)); }
template <> inline half4 load_h4_<half>(const device half* p) { return *((const device packed_half4*)p); }
template <> inline half4 load_h4_<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return half4(half(as_type<float>(uint(u.x) << 16)), half(as_type<float>(uint(u.y) << 16)),
                 half(as_type<float>(uint(u.z) << 16)), half(as_type<float>(uint(u.w) << 16)));
}
template <typename T> inline half4 load_h4_s_(const device T* p, size_t s) {
    return half4(half(p[0]), half(p[s]), half(p[2 * s]), half(p[3 * s]));
}
template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}
template <typename T> inline float4 load_f4_s_(const device T* p, size_t s) {
    return float4(float(p[0]), float(p[s]), float(p[2 * s]), float(p[3 * s]));
}
template <typename T> inline float4 load_f4_(const constant T* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
"""

_ATTEND_SEQ_S1_SRC = """
    const uint block_id = threadgroup_position_in_grid.x;
    const uint kvh = block_id / NSPLIT;
    const uint sp = block_id % NSPLIT;
    const uint g = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_position_in_threadgroup.x;
    constexpr uint TG = G * 32;
    const int S = keys_shape[2], M = q_shape[0];
    const int idx = ((meta[0] % S) + S) % S, count = counts[0];
    const float scale = prm[0];
    const int min_valid = max(0, S - count);
    const int first = max(min_valid, WINDOW > 0 ? max(0, (S - M) - (WINDOW - 1)) : 0);
    const int total_keys = max(0, S - first);
    const int chunk = (total_keys + NSPLIT - 1) / NSPLIT;
    const int k_beg = first + int(sp) * chunk;
    const int k_end = min(S, k_beg + chunk);

    threadgroup half qtmp[G][8][HD];
    const size_t h_abs = kvh * G + g;
    for (int i = int(lane) * 4; i < M * HD; i += 32 * 4) {
        const int r = i / HD, d = i % HD;
        *((threadgroup packed_half4*)(&qtmp[g][r][d])) = load_h4_(q + (size_t(r) * HQ + h_abs) * HD + d);
    }
    for (int r = M; r < 8; r++) {
        for (int d = int(lane) * 4; d < HD; d += 32 * 4) {
            *((threadgroup packed_half4*)(&qtmp[g][r][d])) = half4(0.0h);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int NB = HD / 8;
    simdgroup_matrix<half, 8, 8> qm[NB];
    UNROLL for (int b = 0; b < NB; b++) {
        simdgroup_load(qm[b], &qtmp[g][0][b * 8], HD);
    }

    simdgroup_matrix<float, 8, 8> om[NB];
    UNROLL for (int b = 0; b < NB; b++) om[b] = simdgroup_matrix<float, 8, 8>(0);

    threadgroup half kt[16][HD];
    threadgroup half vt[16][HD];
    float m_cur = -INFINITY, l_cur = 0.0f;

    const device T* kp = keys + size_t(kvh) * keys_strides[1];
    const device T* vp = values + size_t(kvh) * values_strides[1];
    const size_t ks2 = keys_strides[2], vs2 = values_strides[2];
    const size_t ks3 = keys_strides[3], vs3 = values_strides[3];

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    for (int t0 = k_beg; t0 < k_end; t0 += 16) {
        const int nt16 = min(16, k_end - t0);
        for (int i = int(tid) * 4; i < nt16 * HD; i += TG * 4) {
            const int r = i / HD, d = i % HD;
            const int p = t0 + r + idx;
            const size_t slot = size_t(p >= S ? p - S : p);
            const device T* krow = kp + slot * ks2;
            const device T* vrow = vp + slot * vs2;
            *((threadgroup packed_half4*)(&kt[r][d])) = (ks3 == 1) ? load_h4_(krow + d) : load_h4_s_(krow + size_t(d) * ks3, ks3);
            *((threadgroup packed_half4*)(&vt[r][d])) = (vs3 == 1) ? load_h4_(vrow + d) : load_h4_s_(vrow + size_t(d) * vs3, vs3);
        }
        if (nt16 < 16) {
            for (int i = nt16 * HD + int(tid) * 4; i < 16 * HD; i += TG * 4) {
                const int r = i / HD, d = i % HD;
                *((threadgroup packed_half4*)(&kt[r][d])) = half4(0.0h);
                *((threadgroup packed_half4*)(&vt[r][d])) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (int sub = 0; sub < 2; sub++) {
            const int sub_t0 = t0 + sub * 8;
            const int nt = min(8, k_end - sub_t0);
            if (nt > 0) {
                simdgroup_matrix<float, 8, 8> sc_mat(0);
                UNROLL for (int b = 0; b < NB; b++) {
                    simdgroup_matrix<half, 8, 8> km;
                    simdgroup_load(km, &kt[sub * 8][b * 8], HD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(sc_mat, qm[b], km, sc_mat);
                }

                float s0 = -INFINITY, s1 = -INFINITY;
                if (int(fm) < M) {
                    const int q_pos = S - M + int(fm);
                    const int kp0 = sub_t0 + int(fn), d0 = q_pos - kp0;
                    if (int(fn) < nt && kp0 >= min_valid && d0 >= 0 && (WINDOW == 0 || d0 < WINDOW)) {
                        const float b0 = d0 < R ? float(bias[(size_t(fm) * HQ + h_abs) * R + d0]) : 0.0f;
                        s0 = sc_mat.thread_elements()[0] * scale + b0;
                    }
                    const int kp1 = kp0 + 1, d1 = q_pos - kp1;
                    if (int(fn) + 1 < nt && kp1 >= min_valid && d1 >= 0 && (WINDOW == 0 || d1 < WINDOW)) {
                        const float b1 = d1 < R ? float(bias[(size_t(fm) * HQ + h_abs) * R + d1]) : 0.0f;
                        s1 = sc_mat.thread_elements()[1] * scale + b1;
                    }
                }
                float mx_tile = max(s0, s1);
                mx_tile = max(mx_tile, simd_shuffle_xor(mx_tile, 1));
                mx_tile = max(mx_tile, simd_shuffle_xor(mx_tile, 8));
                const float m_new = max(m_cur, mx_tile);
                const float alpha = (m_cur == -INFINITY) ? 0.0f : metal::precise::exp(m_cur - m_new);
                const float e0 = (s0 > -INFINITY) ? metal::precise::exp(s0 - m_new) : 0.0f;
                const float e1 = (s1 > -INFINITY) ? metal::precise::exp(s1 - m_new) : 0.0f;
                float l_tile = e0 + e1;
                l_tile += simd_shuffle_xor(l_tile, 1);
                l_tile += simd_shuffle_xor(l_tile, 8);
                l_cur = fma(l_cur, alpha, l_tile);
                m_cur = m_new;

                UNROLL for (int b = 0; b < NB; b++) {
                    om[b].thread_elements()[0] *= alpha;
                    om[b].thread_elements()[1] *= alpha;
                }
                simdgroup_matrix<half, 8, 8> pmat;
                pmat.thread_elements()[0] = half(e0);
                pmat.thread_elements()[1] = half(e1);
                UNROLL for (int b = 0; b < NB; b++) {
                    simdgroup_matrix<half, 8, 8> vm;
                    simdgroup_load(vm, &vt[sub * 8][b * 8], HD);
                    simdgroup_multiply_accumulate(om[b], pmat, vm, om[b]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(fm) < M) {
        const size_t obase = (size_t(sp * M + fm) * HQ + h_abs) * HD;
        UNROLL for (int b = 0; b < NB; b++) {
            const auto ev = om[b].thread_elements();
            part_o[obase + b * 8 + fn] = ev[0];
            part_o[obase + b * 8 + fn + 1] = ev[1];
        }
        if ((lane & 9u) == 0u) {
            const size_t ml_idx = size_t(sp * M + fm) * HQ + h_abs;
            part_m[ml_idx] = m_cur;
            part_l[ml_idx] = l_cur;
        }
    }
"""

_ATTEND_SEQ_S2_SRC = """
    constexpr int P4 = (HD + 127) / 128;
    constexpr bool FULL = (HD == P4 * 128);
    const uint h = thread_position_in_grid.x / 32;
    const uint r = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    if (h >= HQ) return;
    const int M = gate_shape[0];
    const float sink = float(sinks[size_t(r) * HQ + h]);
    const float ms = lane < NSPLIT ? part_m[size_t(lane * M + r) * HQ + h] : -INFINITY;
    const float ls = lane < NSPLIT ? part_l[size_t(lane * M + r) * HQ + h] : 0.0f;
    const float m = max(sink, simd_max(ms));
    const float ws = (lane < NSPLIT && ls > 0.0f && m > -INFINITY) ? metal::precise::exp(ms - m) : 0.0f;
    const float z = simd_sum(ls * ws) + ((sink > -INFINITY && m > -INFINITY) ? metal::precise::exp(sink - m) : 0.0f);
    const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
    float w_sp[NSPLIT];
    UNROLL for (ushort sp = 0; sp < NSPLIT; sp++) w_sp[sp] = simd_broadcast(ws, sp);
    UNROLL for (int c = 0; c < P4; c++) {
        const int d = c * 128 + int(lane) * 4;
        if (FULL || d < HD) {
            float4 acc = float4(0.0f);
            UNROLL for (int sp = 0; sp < NSPLIT; sp++) {
                acc = fma(*((const device packed_float4*)(part_o + (size_t(sp * M + r) * HQ + h) * HD + d)), w_sp[sp], acc);
            }
            const size_t at = size_t(h) * HD + size_t(d);
            const float4 gv = load_f4_(gate + size_t(r) * GW + GOFF + at);
            const size_t oo = size_t(r) * HQ * HD + at;
            out[oo + 0] = T(float(T(acc.x * inv_z)) * sigmoid_(gv.x));
            out[oo + 1] = T(float(T(acc.y * inv_z)) * sigmoid_(gv.y));
            out[oo + 2] = T(float(T(acc.z * inv_z)) * sigmoid_(gv.z));
            out[oo + 3] = T(float(T(acc.w * inv_z)) * sigmoid_(gv.w));
        }
    }
"""

_ATTEND_TILED_S1_SRC = """
    constexpr int BQ = QM * 8;
    constexpr int TK = BK / 8;
    constexpr int NB = HD / 8;
    constexpr int PAD_K = sizeof(MT) == 2 ? 8 : 4;
    constexpr int PAD_V = sizeof(MT) == 2 ? 8 : 4;
    constexpr int BKP = BK + PAD_K;
    constexpr int HDP = HD + PAD_V;
    constexpr int TG = QM * G_BLK * 32;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    #define EXP2_T(x) (sizeof(MT) == 4 ? metal::precise::exp2(x) : metal::fast::exp2(x))

    const uint qb = threadgroup_position_in_grid.x;
    const uint block_id = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const uint gtile = block_id % GTILES;
    const uint kvh = (block_id / GTILES) / NSPLIT;
    const uint sp = (block_id / GTILES) % NSPLIT;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint qm_idx = sg / G_BLK;
    const uint g = sg % G_BLK;
    const size_t h_abs = (size_t(kvh) * GTILES + gtile) * G_BLK + g;

    const int S = SPLIT_KV ? meta[1] : keys_shape[2];
    const int P_LEN = SPLIT_KV ? pkeys_shape[2] : 0;
    const int M = Q_BHLD ? q_shape[2] : q_shape[1];
    const int idx = SPLIT_KV ? 0 : (((meta[0] % S) + S) % S);
    const int q0_b = q0_arr[b];
    const int k0_b = k0_arr[b];
    const int delta = q0_b - k0_b;
    const int r0 = int(qb) * BQ;
    const int r1_excl = min(M, r0 + BQ);
    const int k_beg = max(0, max(-k0_b, WINDOW > 0 ? (delta + r0 - (WINDOW - 1)) : 0));
    const int k_end_all = min(S, delta + r1_excl);
    const int total_keys = max(0, k_end_all - k_beg);
    const int chunk = (total_keys + NSPLIT - 1) / NSPLIT;
    const int k_beg_sp = k_beg + int(sp) * chunk;
    const int k_end_sp = min(k_end_all, k_beg_sp + chunk);
    const float scale_log2 = prm[0] * LOG2E;

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int q_row = r0 + int(qm_idx) * 8 + int(fm);
    const bool valid_q = (q_row < M);

    simdgroup_matrix<MT, 8, 8> qm[NB];
    if (valid_q) {
        const device T* qp = Q_BHLD
            ? (q + size_t(b) * q_strides[0] + h_abs * q_strides[1] + size_t(q_row) * q_strides[2])
            : (q + size_t(b) * q_strides[0] + size_t(q_row) * q_strides[1] + h_abs * q_strides[2]);
        const size_t qs3 = q_strides[3];
        UNROLL for (int bi = 0; bi < NB; bi++) {
            const size_t d0 = size_t(bi * 8 + int(fn));
            qm[bi].thread_elements()[0] = MT(qp[d0 * qs3]);
            qm[bi].thread_elements()[1] = MT(qp[(d0 + 1) * qs3]);
        }
    } else {
        UNROLL for (int bi = 0; bi < NB; bi++) {
            qm[bi].thread_elements()[0] = MT(0);
            qm[bi].thread_elements()[1] = MT(0);
        }
    }

    simdgroup_matrix<float, 8, 8> om[NB];
    UNROLL for (int bi = 0; bi < NB; bi++) om[bi] = simdgroup_matrix<float, 8, 8>(0);

    const float sink_val = valid_q ? float(sinks[size_t(b) * sinks_strides[0] + size_t(q_row) * sinks_strides[1] + h_abs * sinks_strides[2]]) : -INFINITY;
    float m_cur = (NSPLIT == 1 && valid_q && sink_val > -INFINITY) ? (sink_val * LOG2E) : -INFINITY;
    float l_cur = (NSPLIT == 1 && valid_q && sink_val > -INFINITY) ? 1.0f : 0.0f;

    threadgroup MT kt[HD][BKP];
    threadgroup MT vt[BK][HDP];

    const device T* kp = keys + size_t(b) * keys_strides[0] + size_t(kvh) * keys_strides[1];
    const device T* vp = values + size_t(b) * values_strides[0] + size_t(kvh) * values_strides[1];
    const size_t ks2 = keys_strides[2], vs2 = values_strides[2];
    const size_t ks3 = keys_strides[3], vs3 = values_strides[3];
    const device T* pkp = SPLIT_KV ? (pkeys + size_t(kvh) * pkeys_strides[1]) : kp;
    const device T* pvp = SPLIT_KV ? (pvalues + size_t(kvh) * pvalues_strides[1]) : vp;
    const size_t p_ks2 = SPLIT_KV ? pkeys_strides[2] : ks2, p_vs2 = SPLIT_KV ? pvalues_strides[2] : vs2;
    const size_t p_ks3 = SPLIT_KV ? pkeys_strides[3] : ks3, p_vs3 = SPLIT_KV ? pvalues_strides[3] : vs3;
    const int tail_pad = SPLIT_KV ? meta[2] : 0;
    const device T* b_row = valid_q ? (bias + size_t(b) * bias_strides[0] + size_t(q_row) * bias_strides[1] + h_abs * bias_strides[2]) : bias;
    const size_t bs3 = bias_strides[3];

    for (int t0 = k_beg_sp; t0 < k_end_sp; t0 += BK) {
        const int nt = min(BK, k_end_sp - t0);
        for (int i = int(tid) * 4; i < nt * HD; i += TG * 4) {
            const int r = i / HD, d = i % HD;
            const int p_raw = t0 + r;
            const bool in_pfx = SPLIT_KV && (p_raw < P_LEN);
            const device T* krow;
            const device T* vrow;
            size_t rks3, rvs3;
            if (in_pfx) {
                krow = pkp + size_t(p_raw) * p_ks2;
                vrow = pvp + size_t(p_raw) * p_vs2;
                rks3 = p_ks3; rvs3 = p_vs3;
            } else {
                const int p = SPLIT_KV ? (tail_pad + p_raw - P_LEN) : (p_raw + idx);
                const size_t slot = SPLIT_KV ? size_t(p) : size_t(p >= S ? p - S : p);
                krow = kp + slot * ks2;
                vrow = vp + slot * vs2;
                rks3 = ks3; rvs3 = vs3;
            }
            if constexpr (sizeof(MT) == 2) {
                const half4 k4 = (rks3 == 1) ? load_h4_(krow + d) : load_h4_s_(krow + size_t(d) * rks3, rks3);
                const half4 v4 = (rvs3 == 1) ? load_h4_(vrow + d) : load_h4_s_(vrow + size_t(d) * rvs3, rvs3);
                kt[d + 0][r] = k4.x; kt[d + 1][r] = k4.y; kt[d + 2][r] = k4.z; kt[d + 3][r] = k4.w;
                vt[r][d + 0] = v4.x; vt[r][d + 1] = v4.y; vt[r][d + 2] = v4.z; vt[r][d + 3] = v4.w;
            } else {
                const float4 k4 = (rks3 == 1) ? load_f4_(krow + d) : load_f4_s_(krow + size_t(d) * rks3, rks3);
                const float4 v4 = (rvs3 == 1) ? load_f4_(vrow + d) : load_f4_s_(vrow + size_t(d) * rvs3, rvs3);
                kt[d + 0][r] = k4.x; kt[d + 1][r] = k4.y; kt[d + 2][r] = k4.z; kt[d + 3][r] = k4.w;
                vt[r][d + 0] = v4.x; vt[r][d + 1] = v4.y; vt[r][d + 2] = v4.z; vt[r][d + 3] = v4.w;
            }
        }
        if (nt < BK) {
            for (int i = nt * HD + int(tid) * 4; i < BK * HD; i += TG * 4) {
                const int r = i / HD, d = i % HD;
                kt[d + 0][r] = MT(0); kt[d + 1][r] = MT(0); kt[d + 2][r] = MT(0); kt[d + 3][r] = MT(0);
                vt[r][d + 0] = MT(0); vt[r][d + 1] = MT(0); vt[r][d + 2] = MT(0); vt[r][d + 3] = MT(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sc[TK];
        UNROLL for (int tk = 0; tk < TK; tk++) sc[tk] = simdgroup_matrix<float, 8, 8>(0);
        UNROLL for (int bi = 0; bi < NB; bi++) {
            UNROLL for (int tk = 0; tk < TK; tk++) {
                simdgroup_matrix<MT, 8, 8> km;
                simdgroup_load(km, &kt[bi * 8][tk * 8], BKP);
                simdgroup_multiply_accumulate(sc[tk], qm[bi], km, sc[tk]);
            }
        }

        const bool full_tile = (nt == BK);
        const bool causal_free = (delta + r0) >= (t0 + nt - 1);
        const bool win_free = (WINDOW == 0) || ((delta + (r1_excl - 1) - t0) < WINDOW);
        const bool has_bias = ((delta + r0) - (t0 + nt - 1)) < R;

        float s0[TK], s1[TK];
        float mx_tile = -INFINITY;
        if (full_tile && causal_free && win_free && !has_bias) {
            UNROLL for (int tk = 0; tk < TK; tk++) {
                const auto sv = sc[tk].thread_elements();
                s0[tk] = valid_q ? (sv[0] * scale_log2) : -INFINITY;
                s1[tk] = valid_q ? (sv[1] * scale_log2) : -INFINITY;
                mx_tile = max(mx_tile, max(s0[tk], s1[tk]));
            }
        } else {
            UNROLL for (int tk = 0; tk < TK; tk++) {
                const auto sv = sc[tk].thread_elements();
                const int col0 = tk * 8 + int(fn);
                const int d0 = (delta + q_row) - (t0 + col0);
                const int d1 = d0 - 1;
                float v0 = -INFINITY, v1 = -INFINITY;
                if (valid_q && col0 < nt && d0 >= 0 && (WINDOW == 0 || d0 < WINDOW)) {
                    const float br0 = d0 < R ? (float(b_row[size_t(d0) * bs3]) * LOG2E) : 0.0f;
                    v0 = sv[0] * scale_log2 + br0;
                }
                if (valid_q && col0 + 1 < nt && d1 >= 0 && (WINDOW == 0 || d1 < WINDOW)) {
                    const float br1 = d1 < R ? (float(b_row[size_t(d1) * bs3]) * LOG2E) : 0.0f;
                    v1 = sv[1] * scale_log2 + br1;
                }
                s0[tk] = v0; s1[tk] = v1;
                mx_tile = max(mx_tile, max(v0, v1));
            }
        }
        mx_tile = max(mx_tile, simd_shuffle_xor(mx_tile, 1));
        mx_tile = max(mx_tile, simd_shuffle_xor(mx_tile, 8));

        if (simd_any(mx_tile > -INFINITY)) {
            const bool active = (mx_tile > -INFINITY);
            const float m_new = active ? max(m_cur, mx_tile) : m_cur;
            const float alpha = !active ? 1.0f : (m_cur == -INFINITY ? 0.0f : EXP2_T(m_cur - m_new));
            simdgroup_matrix<MT, 8, 8> pmat[TK];
            float l_tile = 0.0f;
            UNROLL for (int tk = 0; tk < TK; tk++) {
                const float e0 = (active && s0[tk] > -INFINITY) ? EXP2_T(s0[tk] - m_new) : 0.0f;
                const float e1 = (active && s1[tk] > -INFINITY) ? EXP2_T(s1[tk] - m_new) : 0.0f;
                l_tile += e0 + e1;
                pmat[tk].thread_elements()[0] = MT(e0);
                pmat[tk].thread_elements()[1] = MT(e1);
            }
            l_tile += simd_shuffle_xor(l_tile, 1);
            l_tile += simd_shuffle_xor(l_tile, 8);
            if (active) {
                l_cur = fma(l_cur, alpha, l_tile);
                m_cur = m_new;
                UNROLL for (int bi = 0; bi < NB; bi++) {
                    om[bi].thread_elements()[0] *= alpha;
                    om[bi].thread_elements()[1] *= alpha;
                }
            }
            UNROLL for (int bi = 0; bi < NB; bi++) {
                UNROLL for (int tk = 0; tk < TK; tk++) {
                    simdgroup_matrix<MT, 8, 8> vm;
                    simdgroup_load(vm, &vt[tk * 8][bi * 8], HDP);
                    simdgroup_multiply_accumulate(om[bi], pmat[tk], vm, om[bi]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        if constexpr (NSPLIT == 1) {
            const float inv_z = l_cur > 0.0f ? (1.0f / l_cur) : 0.0f;
            const size_t oo = ((size_t(b) * M + size_t(q_row)) * HQ + h_abs) * HD;
            const size_t go = (size_t(b) * M + size_t(q_row)) * GW + GOFF + h_abs * HD;
            UNROLL for (int bi = 0; bi < NB; bi++) {
                const auto ev = om[bi].thread_elements();
                const size_t d0 = size_t(bi * 8 + int(fn));
                if constexpr (HAS_GATE) {
                    out[oo + d0] = T(float(T(ev[0] * inv_z)) * sigmoid_(float(gate[go + d0])));
                    out[oo + d0 + 1] = T(float(T(ev[1] * inv_z)) * sigmoid_(float(gate[go + d0 + 1])));
                } else {
                    out[oo + d0] = T(ev[0] * inv_z);
                    out[oo + d0 + 1] = T(ev[1] * inv_z);
                }
            }
        } else {
            const size_t ml_idx = ((size_t(b) * NSPLIT + sp) * M + size_t(q_row)) * HQ + h_abs;
            const size_t obase = ml_idx * HD;
            UNROLL for (int bi = 0; bi < NB; bi++) {
                const auto ev = om[bi].thread_elements();
                part_o[obase + bi * 8 + fn] = ev[0];
                part_o[obase + bi * 8 + fn + 1] = ev[1];
            }
            if ((lane & 9u) == 0u) {
                part_m[ml_idx] = (m_cur == -INFINITY) ? -INFINITY : (m_cur * LN2);
                part_l[ml_idx] = l_cur;
            }
        }
    }
    #undef EXP2_T
"""

_ATTEND_TILED_S2_SRC = """
    constexpr int P4 = (HD + 127) / 128;
    constexpr bool FULL = (HD == P4 * 128);
    const uint h = thread_position_in_grid.x / 32;
    const uint r = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    if (h >= HQ) return;
    const int M = sinks_shape[1];
    const float sink = float(sinks[size_t(b) * sinks_strides[0] + size_t(r) * sinks_strides[1] + size_t(h) * sinks_strides[2]]);
    const size_t b_base = size_t(b) * NSPLIT * M;
    const float ms = lane < NSPLIT ? part_m[(b_base + size_t(lane) * M + r) * HQ + h] : -INFINITY;
    const float ls = lane < NSPLIT ? part_l[(b_base + size_t(lane) * M + r) * HQ + h] : 0.0f;
    const float m = max(sink, simd_max(ms));
    const float ws = (lane < NSPLIT && ls > 0.0f && m > -INFINITY) ? metal::precise::exp(ms - m) : 0.0f;
    const float z = simd_sum(ls * ws) + ((sink > -INFINITY && m > -INFINITY) ? metal::precise::exp(sink - m) : 0.0f);
    const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
    float w_sp[NSPLIT];
    UNROLL for (ushort sp = 0; sp < NSPLIT; sp++) w_sp[sp] = simd_broadcast(ws, sp);
    UNROLL for (int c = 0; c < P4; c++) {
        const int d = c * 128 + int(lane) * 4;
        if (FULL || d < HD) {
            float4 acc = float4(0.0f);
            UNROLL for (int sp = 0; sp < NSPLIT; sp++) {
                acc = fma(*((const device packed_float4*)(part_o + ((b_base + size_t(sp) * M + r) * HQ + h) * HD + d)), w_sp[sp], acc);
            }
            const size_t at = size_t(h) * HD + size_t(d);
            const size_t oo = (size_t(b) * M + size_t(r)) * HQ * HD + at;
            if constexpr (HAS_GATE) {
                const float4 gv = load_f4_(gate + (size_t(b) * M + size_t(r)) * GW + GOFF + at);
                out[oo + 0] = T(float(T(acc.x * inv_z)) * sigmoid_(gv.x));
                out[oo + 1] = T(float(T(acc.y * inv_z)) * sigmoid_(gv.y));
                out[oo + 2] = T(float(T(acc.z * inv_z)) * sigmoid_(gv.z));
                out[oo + 3] = T(float(T(acc.w * inv_z)) * sigmoid_(gv.w));
            } else {
                out[oo + 0] = T(acc.x * inv_z);
                out[oo + 1] = T(acc.y * inv_z);
                out[oo + 2] = T(acc.z * inv_z);
                out[oo + 3] = T(acc.w * inv_z);
            }
        }
    }
"""

_kernels: dict = {}


def _kernel(name: str, inputs: List[str], outputs: List[str], source: str, contiguous: bool = True, header: str = _HEADER):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name="locals_inkling_" + name, input_names=inputs, output_names=outputs,
                                              source=source, header=header, ensure_row_contiguous=contiguous)
    return _kernels[name]


_consts: dict = {}


def _f(*vals: float) -> mx.array:
    if vals not in _consts:
        _consts[vals] = mx.array(vals, dtype=_F32)
    return _consts[vals]


_SMALL: dict = {}


def _small(dtype, vals: tuple) -> mx.array:
    """A few numbers as an array, kept: a step makes the same ones again and again (a window's place, a position's
    scale), and each new array is a trip to the GPU."""
    key = (dtype, vals)
    out = _SMALL.get(key)
    if out is None:
        if len(_SMALL) > 8192:
            _SMALL.clear()
        out = _SMALL[key] = mx.array(vals, dtype=dtype)
    return out


_ZERO = {}


def _zero(dtype) -> mx.array:
    if dtype not in _ZERO:
        _ZERO[dtype] = mx.zeros((1,), dtype=dtype)
    return _ZERO[dtype]


def mix(x: mx.array, blocks: mx.array, queries: mx.array, *, norm_w: Optional[mx.array] = None, eps: float = 1e-6,
        conv=None, messages: Optional[mx.array] = None, gates=None, moff: int = 0, outputs: int = 0, shape=None,
        seq: bool = False):
    """The inputs a visit reads over depth. ``x`` (M, D): the state (after attention, with ``conv``, attention's
    output). ``blocks`` (K, M, D) float32: the block states. ``queries`` (Q, D). Returns (out, partial[, resid,
    new_state]): ``out`` (M, outputs or Q, D), each query's attention over the block states and the normalized
    state ``partial`` (M, D), then:

    * with ``messages`` (M, 4, D) and ``gates`` = (down (n, rank, 2D), forget (n, D, rank), gain (n, D, rank)), the
      loop's gate of output j with message ``moff + j`` (one query's output gated ``outputs`` ways);
    * with ``norm_w`` (1 or n, D), the layer norm of each, in x's dtype; float32 without.

    ``conv`` = (state (M, 3, D), taps (D, 4), residual (M, D) or None): the state is first the short convolution
    of x, plus the residual; ``resid`` (M, D) float32 is that sum and ``new_state`` the convolution's. ``shape``:
    another shape for ``out`` (a kernel's output costs nothing to shape; a reshape after it is one more node of a
    step's chain, 9 us each). ``seq``: the rows are one text's consecutive tokens, so the convolution of a row reads
    the rows before it and ``state`` (1, 3, D) only at the start; ``new_state`` (M, 3, D) is then the state after
    each token."""
    M, D = x.shape
    K, Q = blocks.shape[0], queries.shape[0]
    QO = outputs or Q
    gate = messages is not None
    rank = gates[0].shape[1] if gate else 1
    TG = 1024 if D >= 1024 else 256 if D >= 256 else 32
    assert TG % rank == 0, (TG, rank)
    state, taps, res = conv if conv is not None else (_zero(_F32), _zero(_F32), None)
    down, forget, gain = gates if gate else (_zero(x.dtype), _zero(_F32), _zero(_F32))
    T, OT = x.dtype, x.dtype if norm_w is not None else _F32
    mstride = messages.shape[1] if messages is not None else 4
    if gate and norm_w is not None and D >= 256 and D % 4 == 0 and M <= 8 and Q in (1, QO):
        prm = _f(eps, float(moff))
        nred = max(K + 1, (QO if Q == 1 else 1) + 1)
        o_out, on_mn, partial, resid, new_state = _kernel(
            "mix_prep", ["x", "blocks", "queries", "state", "taps", "res", "messages", "prm"],
            ["o_out", "on_mn", "partial", "resid", "new_state"], _MIX_PREP_SRC)(
            inputs=[x, blocks, queries, state, taps, res if res is not None else _zero(T), messages, prm],
            template=[("T", T), ("GT", down.dtype), ("D", D), ("K", K), ("Q", Q), ("QO", QO), ("TG", TG),
                      ("CONV", conv is not None), ("ADD", res is not None), ("MSTRIDE", mstride), ("NRED", nred), ("SEQ", seq)],
            grid=(Q * TG, M, 1), threadgroup=(TG, 1, 1),
            output_shapes=[(M, Q, D), (M, QO, 2 * D), (M, D), (M, D) if conv is not None else (1,),
                           (M, 3, D) if conv is not None else (1,)],
            output_dtypes=[_F32, down.dtype, _F32, _F32, _F32])
        nb_row = 1 if M == 1 else 2
        nb_grid = (M + nb_row - 1) // nb_row
        rgrp = 4 if (M == 1 and rank % 4 == 0) else 1
        low = _kernel("gate_down", ["on_mn", "down"], ["low"], _GATE_DOWN_SRC)(
            inputs=[on_mn, down],
            template=[("GT", down.dtype), ("D", D), ("QO", QO), ("RANK", rank), ("NB", nb_row), ("RGRP", rgrp)],
            grid=(QO * (rank // rgrp) * 32, nb_grid, 1), threadgroup=(32, 1, 1),
            output_shapes=[(M, QO, rank)], output_dtypes=[_F32])[0]
        tg_up = 64
        ntiles = (D + tg_up - 1) // tg_up
        go_out, part_sq = _kernel("gate_up", ["o_in", "messages", "low", "forget", "gain", "prm"],
                                  ["go_out", "part_sq"], _GATE_UP_SRC)(
            inputs=[o_out, messages, low, forget, gain, prm],
            template=[("D", D), ("Q", Q), ("QO", QO), ("RANK", rank), ("MSTRIDE", mstride),
                      ("TG", tg_up), ("NTILES", ntiles), ("NB", nb_row)],
            grid=(ntiles * tg_up, QO, nb_grid), threadgroup=(tg_up, 1, 1),
            output_shapes=[(M, QO, D), (M, QO, ntiles)], output_dtypes=[_F32, _F32])
        out = _kernel("gate_norm", ["go_in", "part_sq", "norm_w", "prm"], ["out"], _GATE_NORM_SRC)(
            inputs=[go_out, part_sq, norm_w, prm],
            template=[("OT", OT), ("D", D), ("QO", QO), ("QN", norm_w.shape[0]), ("TG", tg_up), ("NTILES", ntiles)],
            grid=(ntiles * tg_up, QO, M), threadgroup=(tg_up, 1, 1),
            output_shapes=[shape or (M, QO, D)], output_dtypes=[OT])[0]
        return (out, partial, resid, new_state) if conv is not None else (out, partial)
    out = _kernel("mix", ["x", "blocks", "queries", "state", "taps", "res", "messages", "down", "forget", "gain", "norm_w", "prm"],
                  ["out", "partial", "resid", "new_state"], _MIX_SRC)(
        inputs=[x, blocks, queries, state, taps, res if res is not None else _zero(T), messages if gate else _zero(_F32),
                down, forget, gain, norm_w if norm_w is not None else _zero(T), _f(eps, float(moff))],
        template=[("T", T), ("OT", OT), ("GT", down.dtype), ("D", D), ("K", K), ("Q", Q), ("QO", QO),
                  ("QN", norm_w.shape[0] if norm_w is not None else 1), ("TG", TG), ("CONV", conv is not None),
                  ("ADD", res is not None), ("GATE", gate), ("NORM", norm_w is not None),
                  ("MSTRIDE", mstride), ("RANK", rank), ("NRED", max(K + 1, 2)), ("SEQ", seq)],
        grid=(QO * TG, M, 1), threadgroup=(TG, 1, 1),
        output_shapes=[shape or (M, QO, D), (M, D), (M, D) if conv is not None else (1,),
                       (M, 3, D) if conv is not None else (1,)],
        output_dtypes=[OT, _F32, _F32, _F32])
    return out if conv is not None else out[:2]


def kv_prep(q, r, k, v, at, xq, xk, xv, sink_w, kdyn_w, vdyn_w, kstate, vstate, ktaps, vtaps, qscale, rscale, proj, tau, *,
            heads: int, kv_heads: int, hd: int, qk_threshold: float, rel_threshold: float, eps: float, seq: bool = False,
            kv_seq_layout: bool = False):
    """From a token's projections to what attention takes. ``q``, ``r``, ``k``, ``v``: (M, ...) arrays holding the
    query, relative, key and value projections at the offsets ``at`` (four ints; one array may hold several:
    projections of one input are one matrix). ``xq``, ``xk``, ``xv`` (M, D): the inputs, for the sink logit of each
    head (``sink_w`` (heads, D)) and, in a global layer, the dynamic taps of the key and value convolutions
    (``kdyn_w``, ``vdyn_w`` (kv_heads * 4, D), over learned taps (4, C); else None and plain taps (C, 4)).
    Returns the clipped, scaled queries (M, heads, hd), the bias of every distance (M, heads, R), the new key and
    value (M, kv_heads, 1, hd) (or (1, kv_heads, M, hd) when ``kv_seq_layout``) after their convolutions, clip and norm,
    the sink logits (M, heads) and the convolutions' new states. ``tau`` (M,) scales queries and bias, or None. ``seq``:
    the rows are one text's consecutive tokens (see mix)."""
    M, D = xq.shape
    dr, R = rscale.shape[-1], proj.shape[-1]
    T = xq.dtype
    C = kv_heads * hd
    TG = max(32, -(-hd // 32) * 32)
    dyn = kdyn_w is not None
    z = _zero(T)
    kv_shape = (1, kv_heads, M, hd) if kv_seq_layout else (M, kv_heads, 1, hd)
    return _kernel("kv", ["q", "r", "k", "v", "xq", "xk", "xv", "sink_w", "kdyn_w", "vdyn_w", "kstate", "vstate", "ktaps", "vtaps",
                          "qscale", "rscale", "proj", "tau", "prm"],
                   ["qo", "bias", "ko", "vo", "sinks", "kstate_new", "vstate_new"], _KV_SRC)(
        inputs=[q, r, k, v, xq, xk if dyn else z, xv if dyn else z, sink_w, kdyn_w if dyn else z, vdyn_w if dyn else z, kstate,
                vstate, ktaps, vtaps, qscale, rscale, proj, tau if tau is not None else _zero(_F32),
                _f(qk_threshold, rel_threshold, eps)],
        template=[("T", T), ("D", D), ("HQ", heads), ("HKV", kv_heads), ("HD", hd), ("DR", dr), ("R", R), ("TG", TG), ("DYN", dyn),
                  ("TAU", tau is not None), ("QW", q.shape[-1]), ("RW", r.shape[-1]), ("KW", k.shape[-1]), ("VW", v.shape[-1]),
                  ("QOFF", at[0]), ("ROFF", at[1]), ("KOFF", at[2]), ("VOFF", at[3]), ("SEQ", seq), ("KV_SEQ", kv_seq_layout)],
        grid=(heads * TG, M, 1), threadgroup=(TG, 1, 1),
        output_shapes=[(M, heads, hd), (M, heads, R), kv_shape, kv_shape, (M, heads), (M, 3, C), (M, 3, C)],
        output_dtypes=[T, T, T, T, T, _F32, _F32])


def window(hd: int) -> int:
    """The most keys attend() takes for heads of ``hd``: a thread a key, in one threadgroup."""
    return min(1024, -(-hd * 8 // 32) * 32)


def attend(q, keys, values, bias, sinks, gate, idx: int, counts, scale: float, gate_at: int = 0, window_size: int = 0,
           seq: bool = False):
    """Coalesced online-softmax Flash-Decode of each row's query (M, heads, hd) over ``keys`` and ``values``
    (M or 1, kv_heads, S, hd), with distance ``bias`` (M, heads, R), ``sinks`` (M, heads) and output sigmoid ``gate``."""
    M, heads, hd = q.shape
    kv_heads, S = keys.shape[1], keys.shape[2]
    assert hd % 4 == 0 and heads % kv_heads == 0, (hd, heads, kv_heads)
    T = q.dtype
    q, bias, sinks, gate = mx.contiguous(q), mx.contiguous(bias), mx.contiguous(sinks), mx.contiguous(gate)
    idx = idx % S
    eff = S if window_size == 0 else min(S, window_size)
    nsplit = 1 if eff <= 64 else (32 if (not seq and eff >= 1536) else (8 if (seq and M == 2) else 16))
    s1_shapes = (
        [(M, heads * hd), (1,), (1,), (1,)]
        if nsplit == 1
        else [(1,), (nsplit * M, heads * hd), (nsplit * M, heads), (nsplit * M, heads)]
    )
    out, po, pm, pl = _kernel(
        "attend", ["q", "keys", "values", "bias", "sinks", "gate", "meta", "counts", "prm"],
        ["out", "part_o", "part_m", "part_l"], _ATTEND_SRC, False)(
        inputs=[q, keys, values, bias, sinks, gate, _small(mx.int32, (idx,)), mx.contiguous(counts), _f(scale)],
        template=[("T", T), ("HQ", heads), ("HKV", kv_heads), ("HD", hd), ("R", bias.shape[-1]),
                  ("GW", gate.shape[-1]), ("GOFF", gate_at), ("WINDOW", window_size), ("SEQ", seq), ("NSPLIT", nsplit)],
        grid=(kv_heads * nsplit * 128, M, 1), threadgroup=(128, 1, 1),
        output_shapes=s1_shapes, output_dtypes=[T, _F32, _F32, _F32])
    if nsplit == 1:
        return out
    return _attend_s2(po, pm, pl, sinks, gate, heads, hd, gate_at, nsplit)


def attend_2seg(q, pkeys, pvalues, tkeys, tvalues, bias, sinks, gate, pads, tail_len: int, counts, scale: float,
                gate_at: int = 0, seq: bool = False):
    """Two-segment online-softmax Flash-Decode over immutable shared ``pkeys``/``pvalues`` (1, HKV, P, HD)
    and mutable private tail ``tkeys``/``tvalues`` (B, HKV, T_tail, HD) with 0 B prefix CoW."""
    M, heads, hd = q.shape
    kv_heads = pkeys.shape[1]
    P_len = pkeys.shape[2]
    S = P_len + tail_len
    assert hd % 4 == 0 and heads % kv_heads == 0, (hd, heads, kv_heads)
    T = q.dtype
    q, bias, sinks, gate = mx.contiguous(q), mx.contiguous(bias), mx.contiguous(sinks), mx.contiguous(gate)
    nsplit = 1 if S <= 64 else (32 if (not seq and S >= 1536) else (8 if (seq and M == 2) else 16))
    s1_shapes = (
        [(M, heads * hd), (1,), (1,), (1,)]
        if nsplit == 1
        else [(1,), (nsplit * M, heads * hd), (nsplit * M, heads), (nsplit * M, heads)]
    )
    tk_in = tkeys if tkeys is not None else pkeys
    tv_in = tvalues if tvalues is not None else pvalues
    out, po, pm, pl = _kernel(
        "attend_2seg", ["q", "pkeys", "pvalues", "tkeys", "tvalues", "bias", "sinks", "gate", "meta", "pads", "counts", "prm"],
        ["out", "part_o", "part_m", "part_l"], _ATTEND_2SEG_SRC, False)(
        inputs=[q, pkeys, pvalues, tk_in, tv_in, bias, sinks, gate, _small(mx.int32, (0, tail_len)),
                mx.contiguous(pads), mx.contiguous(counts), _f(scale)],
        template=[("T", T), ("HQ", heads), ("HKV", kv_heads), ("HD", hd), ("R", bias.shape[-1]),
                  ("GW", gate.shape[-1]), ("GOFF", gate_at), ("SEQ", seq), ("NSPLIT", nsplit)],
        grid=(kv_heads * nsplit * 128, M, 1), threadgroup=(128, 1, 1),
        output_shapes=s1_shapes, output_dtypes=[T, _F32, _F32, _F32])
    if nsplit == 1:
        return out
    return _attend_s2(po, pm, pl, sinks, gate, heads, hd, gate_at, nsplit)


def _attend_s2(po, pm, pl, sinks, gate, heads: int, hd: int, gate_at: int, nsplit: int) -> mx.array:
    M, T = gate.shape[0], sinks.dtype
    sinks, gate = mx.contiguous(sinks), mx.contiguous(gate)
    tg2 = min(256, heads * 32)
    g2 = ((heads * 32 + tg2 - 1) // tg2) * tg2
    return _kernel("attend_seq_s2", ["part_o", "part_m", "part_l", "sinks", "gate"], ["out"],
                   _ATTEND_SEQ_S2_SRC, True)(
        inputs=[po, pm, pl, sinks, gate],
        template=[("T", T), ("HQ", heads), ("HD", hd), ("GW", gate.shape[-1]), ("GOFF", gate_at), ("NSPLIT", nsplit)],
        grid=(g2, M, 1), threadgroup=(tg2, 1, 1),
        output_shapes=[(M, heads * hd)], output_dtypes=[T])[0]


_mma_layout_ok = once.mma_layout_ok
_GPU_TIER_TGS: Optional[int] = None


def _mma_nsplit(eff: int, kv_heads: int) -> int:
    """Choose split-K count from effective key span and probed Apple Silicon GPU tier."""
    global _GPU_TIER_TGS
    if _GPU_TIER_TGS is None:
        name = str(mx.device_info().get("device_name", "")) if hasattr(mx, "device_info") else ""
        _GPU_TIER_TGS = 128 if ("Ultra" in name or "Max" in name) else 64 if "Pro" in name else 32
    if eff <= 32:
        return 1
    if eff <= 512:
        return max(1, min(8, _GPU_TIER_TGS // max(1, kv_heads)))
    if eff <= 4096:
        return max(1, min(16, _GPU_TIER_TGS // max(1, kv_heads)))
    return max(1, min(32, (2 * _GPU_TIER_TGS) // max(1, kv_heads)))


def attend_seq_mma(q, keys, values, bias, sinks, gate, idx: int, counts, scale: float, gate_at: int = 0, window_size: int = 0):
    """Multi-query split-K FlashAttention over one text's KV cache (1 <= M <= 8, hd == 128, half/bf16).
    Reads each key/value tile once for all M queries and all G query heads per KV head via simdgroup_matrix MMA."""
    M, heads, hd = q.shape
    kv_heads, S = keys.shape[1], keys.shape[2]
    assert 1 <= M <= 8, f"attend_seq_mma requires 1 <= M <= 8 (got M={M})"
    assert keys.shape[0] == 1 and values.shape[0] == 1, (
        f"attend_seq_mma requires B==1 KV (got keys.shape={keys.shape}, values.shape={values.shape})"
    )
    assert q.dtype in (mx.float16, mx.bfloat16), f"attend_seq_mma requires float16 or bfloat16 (got {q.dtype})"
    assert hd == 128 and heads % kv_heads == 0, f"attend_seq_mma requires hd==128 and heads%kv_heads==0 (got hd={hd}, heads={heads}, kv_heads={kv_heads})"
    G = heads // kv_heads
    assert 1 <= G <= 4, f"attend_seq_mma requires 1 <= G <= 4 for 32 KB tgmem budget (got G={G})"
    T = q.dtype
    q, bias, sinks, gate = mx.contiguous(q), mx.contiguous(bias), mx.contiguous(sinks), mx.contiguous(gate)
    idx = idx % S
    eff = S if window_size == 0 else min(S, window_size + M - 1)
    nsplit = _mma_nsplit(eff, kv_heads)
    po, pm, pl = _kernel("attend_seq_s1", ["q", "keys", "values", "bias", "meta", "counts", "prm"],
                         ["part_o", "part_m", "part_l"], _ATTEND_SEQ_S1_SRC, False, _MMA_HEADER)(
        inputs=[q, keys, values, bias, _small(mx.int32, (idx,)), mx.contiguous(counts), _f(scale)],
        template=[("T", T), ("HQ", heads), ("G", G), ("HD", hd), ("R", bias.shape[-1]),
                  ("WINDOW", window_size), ("NSPLIT", nsplit)],
        grid=(kv_heads * nsplit * G * 32, 1, 1), threadgroup=(G * 32, 1, 1),
        output_shapes=[(nsplit * M, heads * hd), (nsplit * M, heads), (nsplit * M, heads)],
        output_dtypes=[_F32, _F32, _F32])
    return _attend_s2(po, pm, pl, sinks, gate, heads, hd, gate_at, nsplit)


def attend_2seg(q, pkeys, pvalues, tkeys, tvalues, bias, sinks, gate, pads, tail_len: int, counts, scale: float,
                gate_at: int = 0, seq: bool = False):
    """Two-segment online-softmax Flash-Decode over immutable shared ``pkeys``/``pvalues`` (1, HKV, P, HD)
    and mutable private tail ``tkeys``/``tvalues`` (B, HKV, T_tail, HD) with 0 B prefix CoW."""
    M, heads, hd = q.shape
    kv_heads = pkeys.shape[1]
    P_len = pkeys.shape[2]
    S = P_len + tail_len
    assert hd % 4 == 0 and heads % kv_heads == 0, (hd, heads, kv_heads)
    T = q.dtype
    q, bias, sinks, gate = mx.contiguous(q), mx.contiguous(bias), mx.contiguous(sinks), mx.contiguous(gate)
    nsplit = 1 if S <= 64 else (32 if (not seq and S >= 1536) else (8 if (seq and M == 2) else 16))
    s1_shapes = (
        [(M, heads * hd), (1,), (1,), (1,)]
        if nsplit == 1
        else [(1,), (nsplit * M, heads * hd), (nsplit * M, heads), (nsplit * M, heads)]
    )
    tk_in = tkeys if tkeys is not None else pkeys
    tv_in = tvalues if tvalues is not None else pvalues
    out, po, pm, pl = _kernel(
        "attend_2seg", ["q", "pkeys", "pvalues", "tkeys", "tvalues", "bias", "sinks", "gate", "meta", "pads", "counts", "prm"],
        ["out", "part_o", "part_m", "part_l"], _ATTEND_2SEG_SRC, False)(
        inputs=[q, pkeys, pvalues, tk_in, tv_in, bias, sinks, gate, _small(mx.int32, (0, tail_len)),
                mx.contiguous(pads), mx.contiguous(counts), _f(scale)],
        template=[("T", T), ("HQ", heads), ("HKV", kv_heads), ("HD", hd), ("R", bias.shape[-1]),
                  ("GW", gate.shape[-1]), ("GOFF", gate_at), ("SEQ", seq), ("NSPLIT", nsplit)],
        grid=(kv_heads * nsplit * 128, M, 1), threadgroup=(128, 1, 1),
        output_shapes=s1_shapes, output_dtypes=[T, _F32, _F32, _F32])
    if nsplit == 1:
        return out
    return _attend_s2(po, pm, pl, sinks, gate, heads, hd, gate_at, nsplit)


_SOFT_SRC = """
    const uint lane = thread_index_in_simdgroup;  // (a threadgroup is one of them: a query of a head, 32 keys apart)
    const uint id = thread_position_in_grid.y;
    const int S = scores_shape[4], L = scores_shape[3];
    const int l = int(id) % L, h = (int(id) / L) % HQ, b = int(id) / (L * HQ);
    const int qp = pos[2 * b] + l, k0 = pos[2 * b + 1];
    const float scale = prm[0];
    const device float* sc = scores + size_t(id) * S;
    const device T* bs = bias + (size_t(b * L + l) * HQ + h) * R;
    const float sink = float(sinks[size_t(b * L + l) * HQ + h]);
    float m = -INFINITY;
    for (int j = int(lane); j < S; j += 32) {
        const int dist = qp - (k0 + j);
        if (dist >= 0 && k0 + j >= 0 && (WINDOW == 0 || dist < WINDOW))
            m = max(m, sc[j] * scale + (dist < R ? float(bs[dist]) : 0.0f));
    }
    m = max(simd_max(m), sink);
    float z = 0.0f;
    for (int j = int(lane); j < S; j += 32) {
        const int dist = qp - (k0 + j);
        float e = 0.0f;
        if (dist >= 0 && k0 + j >= 0 && (WINDOW == 0 || dist < WINDOW))
            e = metal::precise::exp(sc[j] * scale + (dist < R ? float(bs[dist]) : 0.0f) - m);
        shares[size_t(id) * S + j] = O(e);
        z += e;
    }
    z = simd_sum(z) + metal::precise::exp(sink - m);  // (the sink takes weight and has no value)
    if (lane == 0) sums[id] = z;
"""


PAST = os.environ.get("LOCALS_INKLING_PAST", "1") != "0"  # (0: the reference's pass, as before attend_past)
ATTEND_MMA = os.environ.get("LOCALS_INKLING_ATTEND_MMA", "1") != "0"  # (0: disable attend_seq_mma)
ATTEND_TILED = os.environ.get("LOCALS_INKLING_ATTEND_TILED", "1") != "0"  # (0: disable attend_tiled FlashAttention)
PAST_MAX = 16  # tokens of a pass attend_past takes: its time grows with the queries, the reference's pass's hardly
PAST_QUERIES = 4  # queries a call of MLX's attention: what its one-query kernel takes, the one a step already uses


def _tiled_enabled() -> bool:
    return ATTEND_TILED and os.environ.get("LOCALS_INKLING_ATTEND_TILED", "1") != "0"


def attend_tiled(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    bias: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window_size: int = 0,
    q0=0,
    k0=0,
    idx: int = 0,
    gate: Optional[mx.array] = None,
    gate_at: int = 0,
    q_bhld: bool = False,
    pkeys: Optional[mx.array] = None,
    pvalues: Optional[mx.array] = None,
    tail_len: int = 0,
    tail_pad: int = 0,
) -> mx.array:
    """GQA-shared, split-K tiled online-softmax FlashAttention via simdgroup_matrix MMA.

    Supports ``q`` in ``(B, HQ, M, HD)`` (``q_bhld=True``) or ``(B, M, HQ, HD)`` (``q_bhld=False``),
    ``keys``/``values`` in ``(B, HKV, S, HD)``, optional immutable shared ``pkeys``/``pvalues`` (1, HKV, P, HD),
    ``bias`` in ``(B, M, HQ, R)``, ``sinks`` in ``(B, M, HQ)``,
    optional ``gate`` in ``(B, M, GW)`` (or ``(M, GW)`` when ``B == 1``), and per-batch integer ``q0``/``k0``.
    Returns ``(B, M, HQ, HD)`` in ``q.dtype`` without materializing dense FP32 score tensors.
    """
    if q_bhld:
        B, heads, M, hd = q.shape
    else:
        B, M, heads, hd = q.shape
    split_kv = pkeys is not None and pvalues is not None
    kv_heads = pkeys.shape[1] if split_kv else keys.shape[1]
    S = (pkeys.shape[2] + tail_len) if split_kv else keys.shape[2]
    assert M >= 1 and S >= 1 and hd % 8 == 0 and 16 <= hd <= 256 and heads % kv_heads == 0, (
        f"attend_tiled unsupported shape q={q.shape}, keys={keys.shape}"
    )
    assert q.dtype in (mx.bfloat16, mx.float16, mx.float32), f"attend_tiled unsupported dtype {q.dtype}"
    if not split_kv:
        assert keys.shape[0] == B and values.shape[0] == B, (B, keys.shape, values.shape)
    else:
        assert pkeys.shape[0] == 1 and pvalues.shape[0] == 1
    assert _mma_layout_ok(), "attend_tiled requires Metal simdgroup_matrix layout"

    T = q.dtype
    MT = mx.float32 if T == mx.float32 else mx.float16
    QM = 1 if M <= 8 else (2 if M <= 16 else (3 if M <= 24 else 4))
    BQ = QM * 8
    NQ = (M + BQ - 1) // BQ
    BK = 8 if (T == mx.float32 and hd > 192) else 16
    G = heads // kv_heads
    G_BLK = next(d for d in (4, 3, 2, 1) if G % d == 0)
    GTILES = G // G_BLK

    eff = S if window_size == 0 else min(S, window_size + min(M, BQ) - 1)
    if _GPU_TIER_TGS is None:
        _mma_nsplit(max(1, eff), kv_heads)
    tier_tgs = _GPU_TIER_TGS or 32
    base_tgs = B * kv_heads * GTILES * NQ
    max_split_mem = max(1, (24 << 20) // max(1, B * M * heads * hd * 4))
    target_tgs = (4 * tier_tgs) if (eff >= 4096 and base_tgs >= tier_tgs) else (2 * tier_tgs)
    if eff <= 64 or (eff <= 2048 and base_tgs >= tier_tgs):
        nsplit = 1
    else:
        nsplit = max(1, min(32, max_split_mem, eff // 64, max(1, target_tgs // max(1, base_tgs))))

    idx = 0 if split_kv else (idx % S)
    q0_arr = mx.broadcast_to(mx.array(q0, dtype=mx.int32).reshape(-1), (B,)) if isinstance(q0, mx.array) else _small(mx.int32, (int(q0),) * B)
    k0_arr = mx.broadcast_to(mx.array(k0, dtype=mx.int32).reshape(-1), (B,)) if isinstance(k0, mx.array) else _small(mx.int32, (int(k0),) * B)
    has_gate = gate is not None
    if has_gate:
        g_in = mx.contiguous(gate.reshape(B, M, -1))
        gw = g_in.shape[-1]
    else:
        g_in = _zero(T)
        gw = 1

    tg = QM * G_BLK * 32
    s1_shapes = (
        [(B, M, heads, hd), (1,), (1,), (1,)]
        if nsplit == 1
        else [(1,), (B, nsplit, M, heads, hd), (B, nsplit, M, heads), (B, nsplit, M, heads)]
    )
    pk_in = pkeys if split_kv else keys
    pv_in = pvalues if split_kv else values
    meta_a = _small(mx.int32, (idx, S, tail_pad))
    out, po, pm, pl = _kernel(
        "attend_tiled_s1",
        ["q", "keys", "values", "pkeys", "pvalues", "bias", "sinks", "gate", "meta", "q0_arr", "k0_arr", "prm"],
        ["out", "part_o", "part_m", "part_l"],
        _ATTEND_TILED_S1_SRC,
        False,
        _MMA_HEADER,
    )(
        inputs=[q, keys, values, pk_in, pv_in, bias, sinks, g_in, meta_a, mx.contiguous(q0_arr), mx.contiguous(k0_arr), _f(scale)],
        template=[
            ("T", T), ("MT", MT), ("HQ", heads), ("HKV", kv_heads), ("HD", hd), ("R", bias.shape[-1]),
            ("WINDOW", window_size), ("NSPLIT", nsplit), ("QM", QM), ("BK", BK),
            ("G_BLK", G_BLK), ("GTILES", GTILES), ("Q_BHLD", q_bhld),
            ("HAS_GATE", has_gate and nsplit == 1), ("GW", gw), ("GOFF", gate_at),
            ("SPLIT_KV", split_kv),
        ],
        grid=(NQ * tg, kv_heads * nsplit * GTILES, B),
        threadgroup=(tg, 1, 1),
        output_shapes=s1_shapes,
        output_dtypes=[T, _F32, _F32, _F32],
    )
    if nsplit == 1:
        return out
    tg2 = min(256, heads * 32)
    g2 = ((heads * 32 + tg2 - 1) // tg2) * tg2
    return _kernel(
        "attend_tiled_s2",
        ["part_o", "part_m", "part_l", "sinks", "gate"],
        ["out"],
        _ATTEND_TILED_S2_SRC,
        False,
        _MMA_HEADER,
    )(
        inputs=[po, pm, pl, sinks, g_in],
        template=[
            ("T", T), ("HQ", heads), ("HD", hd), ("NSPLIT", nsplit),
            ("HAS_GATE", has_gate), ("GW", gw), ("GOFF", gate_at),
        ],
        grid=(g2, M, B),
        threadgroup=(tg2, 1, 1),
        output_shapes=[(B, M, heads, hd)],
        output_dtypes=[T],
    )[0]


def attend_flash(q, k, v, bias, sinks, *, scale: float, window: int, q0, k0, idx: int = 0) -> Optional[mx.array]:
    """Optional FlashAttention hook for ``ink.Attention._attend`` when ``L >= 2``."""
    if not _tiled_enabled() or not mx.metal.is_available() or not _mma_layout_ok():
        return None
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    if L < 2 or S < 1 or D < 16 or D > 256 or D % 8 != 0 or Hq % Hkv != 0:
        return None
    if q.dtype not in (mx.bfloat16, mx.float16, mx.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    return attend_tiled(q, k, v, bias, sinks, scale=scale, window_size=window, q0=q0, k0=k0, idx=idx, q_bhld=True)


def attend_past(q, keys, values, bias, sinks, scale: float) -> mx.array:
    """Attention of one text's newest L tokens over a global layer's keys past attend()'s window, in MLX's attention
    kernel, as a one-token step there already is (ink.Attention._attend). ``q`` (1, heads, L, hd); ``keys`` and
    ``values`` (1, kv_heads, S, hd), in order, the pass's own last; ``bias`` (L, heads, R) and ``sinks`` (L, heads).
    Returns (1, L, heads, hd).

    The reference's pass (ink.attend with soft) turns every key to float32 and transposes them, at each of a pass's
    eight global visits: 8.0 ms a visit at 32k keys whatever the pass holds, where a one-token step takes 1.2 (M4
    Pro). The kernel reads the keys as they lie: 2.8 ms for 6 queries, 6.6 for 16. Its mask is the bias by distance,
    as in a one-token step, built over the R + L - 1 newest keys (farther ones have none), and minus infinity on
    the keys after a query. It takes one sink a head and a pass has one a query: a softmax is the same with a number
    added to every logit of a row, so each query's row has its sink less the call's first query's taken off, and
    the kernel gets that one's. The mask is in the queries' type (the kernel takes no wider one): in bfloat16 the
    bias less that difference is rounded again to the 8 bits the bias has, where a one-token step's is not."""
    H, L = q.shape[1], q.shape[2]
    S, R = keys.shape[2], bias.shape[-1]
    T = min(S, R + L - 1)
    dist = (mx.arange(L)[:, None] + (T - L)) - mx.arange(T)[None, :]  # (L, T): from each query back to each near key
    near = mx.take_along_axis(bias.astype(_F32).transpose(1, 0, 2), mx.broadcast_to(mx.clip(dist, 0, R - 1)[None], (H, L, T)), axis=-1)
    near = mx.where((dist < R)[None], near, 0.0)
    seen = (dist >= 0)[None]
    sinks = sinks.astype(_F32)
    outs = []
    all_finite = bool(mx.all(mx.isfinite(sinks)).item())
    if not all_finite:
        for i in range(L):
            mask = mx.where(seen[:, i : i + 1], near[:, i : i + 1], -mx.inf).astype(q.dtype)
            if S > T:
                mask = mx.concatenate([mx.zeros((H, 1, S - T), dtype=q.dtype), mask], axis=-1)
            outs.append(mx.fast.scaled_dot_product_attention(q[:, :, i : i + 1], keys, values, scale=scale, mask=mask[None],
                                                             sinks=sinks[i].astype(q.dtype)))
        return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)).transpose(0, 2, 1, 3)
    for a in range(0, L, PAST_QUERIES):
        b = min(L, a + PAST_QUERIES)
        shift = (sinks[a:b] - sinks[a : a + 1]).T[:, :, None]  # (heads, queries, 1)
        if q.dtype == mx.float16 and float(mx.max(mx.abs(shift)).item()) > 65000.0:
            for i in range(a, b):
                mask_i = mx.where(seen[:, i : i + 1], near[:, i : i + 1], -mx.inf).astype(q.dtype)
                if S > T:
                    mask_i = mx.concatenate([mx.zeros((H, 1, S - T), dtype=q.dtype), mask_i], axis=-1)
                outs.append(mx.fast.scaled_dot_product_attention(q[:, :, i : i + 1], keys, values, scale=scale, mask=mask_i[None],
                                                                 sinks=sinks[i].astype(q.dtype)))
            continue
        mask = mx.where(seen[:, a:b], near[:, a:b] - shift, -mx.inf).astype(q.dtype)
        if S > T:
            mask = mx.concatenate([mx.broadcast_to((-shift).astype(q.dtype), (H, b - a, S - T)), mask], axis=-1)
        outs.append(mx.fast.scaled_dot_product_attention(q[:, :, a:b], keys, values, scale=scale, mask=mask[None],
                                                         sinks=sinks[a].astype(q.dtype)))
    return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)).transpose(0, 2, 1, 3)


def soft(scores, bias, sinks, q0, k0, scale: float, window_size: int, dtype):
    """Attention's weights from its scores, for the reference's passes over several tokens (ink.attend): of scores
    (B, kv_heads, G, L, S) in float32, each query's first at position ``q0`` and the keys consecutive from ``k0``
    (numbers, or a row's each; a key before 0 is padding), with the bias by distance (B, L, heads, R) and the sink
    logits (B, L, heads): each key's share, exp(logit - the row's largest), in ``dtype``, and the rows' sums with
    the sink's share, (B, kv_heads, G, L, 1) in float32. One pass over the scores: MLX's take_along_axis, two
    wheres, a concatenate, a softmax and a slice are six arrays of the scores' size (most of 163 ms of a 256-token
    chunk's 960; 0.64 ms a token)."""
    B, Hkv, G, L, S = scores.shape
    pos = mx.stack([mx.broadcast_to(mx.array(q0), (B,)), mx.broadcast_to(mx.array(k0), (B,))], axis=-1).astype(mx.int32)
    shares, sums = _kernel("soft", ["scores", "bias", "sinks", "pos", "prm"], ["shares", "sums"], _SOFT_SRC)(
        inputs=[scores, bias, sinks, pos, _f(scale)],
        template=[("T", bias.dtype), ("O", dtype), ("HQ", Hkv * G), ("R", bias.shape[-1]), ("WINDOW", window_size)],
        grid=(32, B * Hkv * G * L, 1), threadgroup=(32, 1, 1),
        output_shapes=[scores.shape, (B, Hkv, G, L, 1)], output_dtypes=[dtype, mx.float32])
    return shares, sums


def route(x, weight, bias, k: int, route_scale: float):
    """The router: of each row (M, D) the ``k`` experts with the highest sigmoid score plus bias, uint32, and
    their weights (the scores, normalized to sum to ``route_scale``)."""
    E, D = weight.shape
    M = x.size // D
    if M == 0:
        return mx.zeros((0, k), dtype=mx.uint32), mx.zeros((0, k), dtype=_F32)
    nb = M if M <= 8 else 8
    nb_grid = (M + nb - 1) // nb
    ntg = (E + 3) // 4
    (scores,) = _kernel("route_dots", ["x", "w"], ["scores"], _ROUTE_DOTS_SRC)(
        inputs=[mx.contiguous(x.reshape(M, D)), mx.contiguous(weight)],
        template=[("T", x.dtype), ("WT", weight.dtype), ("D", D), ("E", E), ("NB", nb)],
        grid=(ntg * 128, nb_grid, 1), threadgroup=(128, 1, 1),
        output_shapes=[(M, E)], output_dtypes=[_F32])
    return _kernel("route_pick", ["scores", "bias", "prm"], ["inds", "weights"], _ROUTE_PICK_SRC)(
        inputs=[scores, mx.contiguous(bias), _f(route_scale)],
        template=[("E", E), ("K", k)],
        grid=(M * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(M, k), (M, k)], output_dtypes=[mx.uint32, _F32])


def _qkv3_q8(xq, xk, xv, stack, n1: int, n2: int) -> mx.array:
    w, sc, bi, _gs, _bits = stack
    N, K = w.shape[0], xq.shape[-1]
    nsg = 4
    n_tg = (N + 4 * nsg - 1) // (4 * nsg)
    return _kernel("qkv3_q8", ["xq", "xk", "xv", "w", "sc", "bi"], ["out"], _QKV3_Q8_SRC)(
        inputs=[xq, xk, xv, w, sc, bi],
        template=[("T", xq.dtype), ("ST", sc.dtype), ("K", K), ("N", N), ("N1", n1), ("N2", n2), ("NSG", nsg)],
        grid=(n_tg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(1, N)], output_dtypes=[xq.dtype])[0]


def act(gate_up, gate_cap: float, up_cap: float):
    """The softcapped SwiGLU of interleaved gate and up rows (..., 2 I): (..., I)."""
    shape = (*gate_up.shape[:-1], gate_up.shape[-1] // 2)
    n = gate_up.size // 2
    return _kernel("act", ["gu", "prm"], ["out"], _ACT_SRC)(
        inputs=[gate_up, _f(gate_cap, up_cap)], template=[("T", gate_up.dtype)], grid=(n, 1, 1),
        threadgroup=(min(256, n), 1, 1), output_shapes=[shape], output_dtypes=[gate_up.dtype])[0]


def combine(ys, weights, state, taps, resid, seq: bool = False, direction=None):
    """The experts' outputs (M, k, ..., D) summed by their weights, the short convolution of that (state (M, 3, D), taps
    (D, 4)) and the residual (M, D) float32: the visit's output (M, D) and the convolution's new state.
    ``direction`` (D,) float32, a build with an adapter: the sum without its part along it."""
    M, D = resid.shape
    K = ys.size // (M * D)
    T = ys.dtype
    if direction is not None:
        return _kernel("combine_without", ["ys", "weights", "state", "taps", "resid", "dir"], ["out", "new_state"], _COMBINE_WITHOUT_SRC)(
            inputs=[ys, weights, state, taps, resid, direction], template=[("T", T), ("K", K), ("D", D), ("SEQ", seq), ("TG", 1024)],
            grid=(1024, M, 1), threadgroup=(1024, 1, 1), output_shapes=[(M, D), (M, 3, D)], output_dtypes=[T, _F32])
    return _kernel("combine", ["ys", "weights", "state", "taps", "resid"], ["out", "new_state"], _COMBINE_SRC)(
        inputs=[ys, weights, state, taps, resid], template=[("T", T), ("K", K), ("D", D), ("SEQ", seq)], grid=(D, M, 1),
        threadgroup=(min(256, D), 1, 1), output_shapes=[(M, D), (M, 3, D)], output_dtypes=[T, _F32])


ONCE_MAX = 32  # rows whose experts are read once (inkling_experts.xmm: 16 rows 77 ms against MLX's 115; 64 rows 280 against 269)


def _can_ring_update(kv, win: int, M: int) -> bool:
    if not isinstance(kv, (BatchRotatingKVCache, RotatingKVCache)):
        return False
    if kv.keys is None or kv.max_size < win + M:
        return False
    if getattr(kv, "keep", 0) != 0 or getattr(kv, "_lengths", None) is not None:
        return False
    prev = kv._offset if isinstance(kv, BatchRotatingKVCache) else kv.offset
    if prev < kv.max_size and prev + M > kv.max_size:
        return False
    return not (prev >= kv.max_size and kv.keys.shape[2] < kv.max_size)


def _kv_update_ring(kv, ko: mx.array, vo: mx.array):
    """In-place multi-token update for a sliding RotatingKVCache/BatchRotatingKVCache with slack >= M."""
    cap = kv.max_size
    M = ko.shape[2]
    is_batch = isinstance(kv, BatchRotatingKVCache)
    prev = kv._offset if is_batch else kv.offset
    if kv.keys.shape[2] > cap:
        trim_size = kv.keys.shape[2] - cap
        kv.keys = kv._trim(trim_size, kv.keys)
        kv.values = kv._trim(trim_size, kv.values)
        kv._idx = cap
        if is_batch:
            kv.left_padding = kv.left_padding - trim_size
    if prev < cap:
        if kv.keys.shape[2] < prev + M:
            B, H, _, D = ko.shape
            add = min(max(kv.step, M), cap - kv.keys.shape[2])
            kv.keys = mx.concatenate([kv.keys, mx.zeros((B, H, add, D), ko.dtype)], axis=2)
            kv.values = mx.concatenate([kv.values, mx.zeros((B, H, add, vo.shape[3]), vo.dtype)], axis=2)
        kv.keys[..., prev : prev + M, :] = ko
        kv.values[..., prev : prev + M, :] = vo
        kv._idx = prev + M
        if is_batch:
            kv._offset = prev + M
            kv.offset = kv.offset + M
            kv.keys = mx.depends(kv.keys, (kv.left_padding, kv.offset))
        else:
            kv.offset = prev + M
        return kv.keys_and_values()
    idx = 0 if kv._idx == cap else kv._idx
    if idx + M <= cap:
        kv.keys[..., idx : idx + M, :] = ko
        kv.values[..., idx : idx + M, :] = vo
        kv._idx = idx + M
    else:
        first = cap - idx
        kv.keys[..., idx:cap, :] = ko[..., :first, :]
        kv.keys[..., : M - first, :] = ko[..., first:, :]
        kv.values[..., idx:cap, :] = vo[..., :first, :]
        kv.values[..., : M - first, :] = vo[..., first:, :]
        kv._idx = M - first
    if is_batch:
        kv.rotated = True
        kv._offset += M
        kv.offset = kv.offset + M
        kv.left_padding = kv.left_padding - M
        kv.keys = mx.depends(kv.keys, (kv.left_padding, kv.offset))
    else:
        kv.offset += M
    return kv.keys, kv.values


def _read_once(E) -> bool:
    """Whether the experts are of the kind ``inkling_experts.xmm`` reads: NVFP4 with a scale an expert, or MXFP8.
    ``LOCALS_INKLING_XMM=0``: MLX's gather for all."""
    ok = getattr(E, "_ink_read_once", None)
    if ok is None:
        ok = os.environ.get("LOCALS_INKLING_XMM", "1") != "0"
        if ok:
            nv = all(getattr(lin, "mode", None) == "nvfp4" and lin.bits == 4 and lin.group_size == 16 and "global_scale" in lin
                     and lin.weight.shape[1] % 8 == 0 and lin.weight.shape[2] % 2 == 0 and "bias" not in lin
                     for lin in (E.gate_up_proj, E.down_proj))
            mx8 = all(getattr(lin, "mode", None) == "mxfp8" and lin.bits == 8 and lin.group_size == 32
                      and lin.weight.shape[1] % 8 == 0 and lin.weight.shape[2] % 8 == 0 and "bias" not in lin
                      for lin in (E.gate_up_proj, E.down_proj))
            ok = nv or mx8
        object.__setattr__(E, "_ink_read_once", ok)
    return ok


class _Consts:
    """A layer's arrays in the layouts the kernels read, made once."""

    def __init__(self, layer: ink.DecoderLayer, args: ink.TextArgs):
        A, D = layer.self_attn, args.hidden_size
        f32 = lambda a: a.astype(_F32)
        self.attn_query = f32(layer.attention_input.query).reshape(-1, D) if layer.attention_input is not None else None
        norms = (layer.input_layernorm,) if layer.sliding else (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
        self.attn_norm = mx.stack([n.weight for n in norms])
        self.mlp_query = f32(layer.mlp_input.query).reshape(1, D)
        self.mlp_norm = layer.post_attention_layernorm.weight.reshape(1, D)
        self.attn_taps = f32(layer.post_attention_convolution.conv1d.weight).reshape(D, -1)
        self.mlp_taps = f32(layer.post_mlp_convolution.conv1d.weight).reshape(D, -1)
        if layer.sliding:
            self.k_taps = f32(A.k_sconv.conv1d.weight).reshape(-1, args.sconv_kernel_size)
            self.v_taps = f32(A.v_sconv.conv1d.weight).reshape(-1, args.sconv_kernel_size)
        else:
            self.k_taps, self.v_taps = A.k_sconv.static_weight, A.v_sconv.static_weight
        def _dense(m):
            if "scales" in m:
                return mx.dequantize(m.weight, m.scales, m.biases if "biases" in m else None,
                                     group_size=m.group_size, bits=m.bits, mode=getattr(m, "mode", "affine"))
            return m.weight

        self.attn_gates = self.mlp_gates = None
        if hasattr(layer, "q_message_gate"):
            def stack(gates):
                # Keep forget/gain in float32 (matching inkling2_loop.cast_predicate), transposed to (n, rank, D).
                return (mx.stack([_dense(g.down_proj) for g in gates]),
                        mx.contiguous(mx.stack([f32(_dense(g.forget_gate_proj)).T for g in gates])),
                        mx.contiguous(mx.stack([f32(_dense(g.message_gate_proj)).T for g in gates])))
            self.attn_gates = stack((layer.q_message_gate, layer.k_message_gate, layer.v_message_gate))
            self.mlp_gates = stack((layer.mlp_message_gate,))
        self.router_w, self.router_b = f32(_dense(layer.mlp.gate)), f32(layer.mlp.gate.e_score_correction_bias)
        self.sink_w = _dense(A.sink_proj)
        self.kdyn_w = self.vdyn_w = None
        if not layer.sliding:
            self.kdyn_w, self.vdyn_w = _dense(A.k_sconv.weight_proj), _dense(A.v_sconv.weight_proj)
        # the projections of the queries' input (queries, relative, gate), then keys and values, as one quantized
        # matrix: one read where there were five (a sliding layer's keys and values have the queries' input, but
        # for the loop's later passes). Each layer's own arrays become rows of it, so nothing is held twice
        self.stack = self.head = None
        mods = [A.q_proj, A.r_proj, A.gate_proj, A.k_proj, A.v_proj]
        m0 = mods[0]
        if all(type(m).__name__.endswith("QuantizedLinear") and getattr(m, "mode", "affine") == "affine" and "bias" not in m
               and (m.bits, m.group_size) == (m0.bits, m0.group_size) for m in mods):
            parts = [mx.concatenate([m[n] for m in mods]) for n in ("weight", "scales", "biases")]
            mx.eval(parts)
            start = 0
            self.at = []
            for m in mods:
                rows = m.weight.shape[0]
                self.at.append(start)
                m.weight, m.scales, m.biases = (p[start : start + rows] for p in parts)
                start += rows
            n_head = self.at[3]
            self.stack = (*parts, m0.group_size, m0.bits)
            self.head = (*(p[:n_head] for p in parts), m0.group_size, m0.bits)
            mx.eval(self.head[:3], [m.parameters() for m in mods])
        mx.eval([v for v in vars(self).values() if isinstance(v, mx.array)])


class FusedText(ink.TextModel):
    """Inkling's decoder with one-token steps in kernels; anything else as the reference."""

    def _consts(self) -> List[_Consts]:
        if getattr(self, "_ink_consts", None) is None:
            object.__setattr__(self, "_ink_consts", [_Consts(layer, self.args) for layer in self.layers])
        return self._ink_consts

    def _steps(self, h: mx.array, cache) -> int:
        """How a pass goes: 0 the reference, 1 a token a row in kernels, 2 one text's few tokens in kernels."""
        B, L = h.shape[:2]
        if cache is None or not mx.metal.is_available() or h.dtype not in (mx.bfloat16, mx.float16, mx.float32):
            return 0
        if L != 1 and (B != 1 or L > SEQ_MAX):
            return 0
        own = 2 * len(self.visits)  # (the draft model's caches come after)
        for kv, conv in zip(cache[0:own:2], cache[1:own:2]):
            if not (isinstance(kv, _KV) or getattr(kv, "_is_dyadic", False)) or not isinstance(conv, ArraysCache) or conv.lengths is not None:
                return 0
        first = cache[1]
        if first.left_padding is not None and not getattr(first, "_ink_live", False):
            # a batch's rows are padded on the left while their prompts are read: those passes are the reference's.
            # Padding only shrinks, so this is looked at once a cache
            if max(first.left_padding.tolist()) > 0:
                return 0
            first._ink_live = True
        return 1 if L == 1 else 2

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None,
                 input_embeddings: Optional[mx.array] = None) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed(inputs)
        mode = self._steps(h, cache)
        if not mode:
            return super().__call__(inputs, cache, h)
        consts, core, args = self._consts(), self.args.loop_core, self.args
        caches = iter(cache)
        seq = mode == 2
        x = h[0] if seq else h[:, 0]  # (rows: a text's tokens, or a token of each text)

        taps = getattr(self, "taps", None)  # (the draft model reads what enters some visits)
        got, visit = {}, [0]

        def run(first, layers, x, blocks, bank=None):
            if bank is not None:
                D = bank[1].shape[1]
                msgs = mix(bank[1], bank[0], self.message_input.query.reshape(-1, D),
                           shape=(bank[1].shape[0], len(layers) * 4, D))[0]
            else:
                msgs = None
            for i, layer in enumerate(layers):
                if (layer.is_block_boundary or visit[0] == 1) and visit[0]:
                    mx.async_eval(x)
                if taps is not None and visit[0] in taps.visits:
                    got[visit[0]] = x
                visit[0] += 1
                x, blocks = self._visit(layer, consts[first + i], x, blocks, next(caches), next(caches), msgs, seq,
                                        msg_off=i * 4 if msgs is not None else 0)
            return x, blocks

        start = run(0, self.layers[: core.start], x, None)
        x, blocks = start
        for loop_pass in range(args.loop_passes if len(core) else 0):
            bank = None
            if loop_pass > 0:
                bank = (blocks[(0 if start[1] is None else start[1].shape[0]) + 1 :], x)
                x, blocks = start
            x, blocks = run(core.start, self.layers[core.start : core.stop], x, blocks, bank)
        x, blocks = run(core.stop, self.layers[core.stop :], x, blocks)
        out = mix(x, blocks, self.final_input.query.reshape(1, -1), norm_w=self.norm.weight.reshape(1, -1), eps=self.norm.eps,
                  shape=h.shape)[0]
        if taps is not None:
            taps.leave([got[v].reshape(h.shape).astype(h.dtype) for v in taps.visits[:-1]] + [out], cache, 2 * visit[0])
        return out

    def _visit(self, layer, c: _Consts, x, blocks, kv, conv, messages, seq: bool = False, msg_off: int = 0):
        """One visit of the rows ``x`` (M, D), a token of each text or (``seq``) one text's consecutive tokens: the
        output (M, D) and the block states after."""
        args, A = self.args, layer.self_attn
        M, D = x.shape
        C = A.k_proj.weight.shape[0]
        st = [s if s is not None else mx.zeros((1 if seq else M, 3, n), _F32) for s, n in zip(conv.cache, (C, C, D, D))]
        if layer.attention_input is None:  # layer 0 reads the embeddings as they are
            normed = ink.rms(x.astype(_F32))
            xq = xk = xv = layer.input_layernorm(x)
        else:
            gated = messages is not None
            out, normed = mix(x, blocks, c.attn_query, norm_w=c.attn_norm, eps=args.rms_norm_eps, messages=messages,
                              gates=c.attn_gates if gated else None, moff=msg_off, outputs=3 if gated else 0,
                              shape=(M, D) if layer.sliding and not gated else None)
            xq, xk, xv = (out,) * 3 if out.ndim == 2 else (out[:, 0], out[:, 1], out[:, 2])
        tau = None
        batch = isinstance(kv.offset, mx.array)
        if not layer.sliding:  # queries sharpen with the log of the position
            if batch:  # each row at its own position; a text's tokens one after another
                pos = (kv.offset + 1).astype(_F32) if not seq else kv.offset[0].astype(_F32) + mx.arange(1, M + 1)
                tau = 1.0 + A.log_alpha * mx.log(mx.maximum(pos / A.log_floor, 1.0))
            else:
                at = [kv.offset + 1 + i for i in range(M)] if seq else [kv.offset + 1] * M
                tau = _small(_F32, tuple(1.0 + A.log_alpha * max(0.0, _log(p / A.log_floor)) for p in at))
        if c.stack is not None and xk is xq and xv is xq:  # one input: every projection in one read
            w, sc, bi, gs, bits = c.stack
            q = r = k = v = gate = mx.quantized_matmul(xq, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits)
            at, gate_at = (c.at[0], c.at[1], c.at[3], c.at[4]), c.at[2]
        elif (c.stack is not None and M == 1 and c.stack[3] == 64 and c.stack[4] == 8 and D % 64 == 0
              and c.stack[0].shape[0] % 16 == 0 and c.at[3] % 4 == 0 and c.at[4] % 4 == 0):
            q = r = k = v = gate = _qkv3_q8(xq, xk, xv, c.stack, c.at[3], c.at[4])
            at, gate_at = (c.at[0], c.at[1], c.at[3], c.at[4]), c.at[2]
        elif c.stack is not None:
            w, sc, bi, gs, bits = c.head
            q = r = gate = mx.quantized_matmul(xq, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits)
            k, v, at, gate_at = A.k_proj(xk), A.v_proj(xv), (c.at[0], c.at[1], 0, 0), c.at[2]
        else:
            q, r, k, v, gate, at, gate_at = A.q_proj(xq), A.r_proj(xq), A.k_proj(xk), A.v_proj(xv), A.gate_proj(xq), (0,) * 4, 0
        qo, bias, ko, vo, sinks, ks, vs = kv_prep(
            q, r, k, v, at, xq, xk, xv, c.sink_w, c.kdyn_w, c.vdyn_w, st[0], st[1], c.k_taps, c.v_taps, A.q_l2_clip.scale,
            A.rel_l2_clip.scale, A.rel_logits_proj.proj, tau, heads=A.n_heads, kv_heads=A.n_kv_heads, hd=ko_hd(A),
            qk_threshold=A.qk_threshold, rel_threshold=A.rel_l2_clip.threshold, eps=A.eps, seq=seq, kv_seq_layout=seq)
        is_split = isinstance(kv, (SplitKVCache, SharedBatchSplitKVCache)) and kv.prefix is not None and not layer.sliding
        is_dyadic = not is_split and getattr(kv, "_is_dyadic", False)
        if is_split:
            kv.update_tail(ko, vo)
            P_len = kv.prefix.length
            tail_len = kv._tail_len if isinstance(kv, SplitKVCache) else kv._tail_idx
            S = P_len + tail_len
            pk, pv = kv.prefix.keys, kv.prefix.values
            tk = kv._tail_k if kv._tail_k is not None else pk
            tv = kv._tail_v if kv._tail_v is not None else pv
            pads_arr = kv.left_padding if batch else _small(mx.int32, (0,))
            counts = mx.minimum(kv.offset, S) if batch else _small(mx.int32, (S,) * (1 if seq else M))
            use_tiled_split = (_tiled_enabled() and seq and 2 <= M <= SEQ_MAX and qo.shape[-1] >= 32
                               and qo.shape[-1] % 8 == 0 and qo.shape[-1] <= 256
                               and qo.dtype in (mx.bfloat16, mx.float16, mx.float32)
                               and A.n_heads % A.n_kv_heads == 0 and _mma_layout_ok())
            if use_tiled_split and PAST:
                a = attend_tiled(
                    qo[None], tk, tv, bias[None], sinks[None], scale=A.scale, window_size=0,
                    q0=counts - M, k0=0, idx=0, gate=gate[None], gate_at=gate_at, q_bhld=False,
                    pkeys=pk, pvalues=pv, tail_len=tail_len, tail_pad=0,
                ).reshape(M, -1)
            elif (not seq or PAST) and qo.shape[-1] % 4 == 0:
                a = attend_2seg(qo, pk, pv, tk, tv, bias, sinks, gate, pads_arr, tail_len, counts, A.scale, gate_at, seq)
            else:
                keys, values = kv.keys_and_values()
                g = gate[:, gate_at : gate_at + qo.shape[1] * qo.shape[2]]
                a = A._attend(qo.transpose(1, 0, 2)[None] if seq else qo[:, :, None, :],
                              keys, values, bias[None] if seq else bias[:, None],
                              sinks[None] if seq else sinks[:, None], kv)
                a = (a.reshape(M, -1).astype(_F32) * mx.sigmoid(g.astype(_F32))).astype(g.dtype)
            keys = values = None
        elif is_dyadic:
            # kv_prep emits (1, H_kv, M, D) for seq=True and (B, H_kv, 1, D) for seq=False.
            if seq and (ko.ndim != 4 or ko.shape[0] != 1 or ko.shape[2] != M):
                raise ValueError(f"dyadic seq ko shape mismatch: {ko.shape} (expected (1, H_kv, {M}, D))")
            if not seq and (ko.ndim != 4 or ko.shape[0] != M or ko.shape[2] != 1):
                raise ValueError(f"dyadic decode ko shape mismatch: {ko.shape} (expected ({M}, H_kv, 1, D))")
            kv.update_and_fetch(ko, vo)
            keys = values = None
        else:
            if seq and layer.sliding and _can_ring_update(kv, A.window, M):
                keys, values = _kv_update_ring(kv, ko, vo)
            else:
                keys, values = kv.update_and_fetch(ko, vo)
        is_q8 = not is_split and not is_dyadic and isinstance(keys, tuple)
        S = (P_len + tail_len) if is_split else (0 if (is_q8 or is_dyadic) else keys.shape[2])
        mma_hd, mma_max_m, mma_max_g = 128, 8, 4
        use_seq_mma = (not is_split and not is_q8 and not is_dyadic and ATTEND_MMA and seq and 2 <= M <= mma_max_m and S >= M and qo.shape[-1] == mma_hd
                       and qo.dtype in (mx.bfloat16, mx.float16)
                       and A.n_heads % A.n_kv_heads == 0 and 1 <= A.n_heads // A.n_kv_heads <= mma_max_g
                       and _mma_layout_ok())
        use_tiled_mma = (not is_split and not is_q8 and not is_dyadic and _tiled_enabled() and seq and 2 <= M <= SEQ_MAX and qo.shape[-1] >= 32
                         and qo.shape[-1] % 8 == 0 and qo.shape[-1] <= 256
                         and qo.dtype in (mx.bfloat16, mx.float16, mx.float32)
                         and A.n_heads % A.n_kv_heads == 0 and _mma_layout_ok())
        max_win = window(qo.shape[-1])
        full_coalesced = qo.shape[-1] >= 128
        if is_split:
            pass
        elif is_dyadic:
            g = gate[:, gate_at : gate_at + qo.shape[1] * qo.shape[2]]
            if getattr(kv, "_is_qjl", False):
                a = kv.attend(qo, bias, sinks, scale=A.scale, seq=seq, gate=g)
            else:
                a = kv.attend(qo, bias, sinks, scale=A.scale, seq=seq)
                a = (a.reshape(M, -1).astype(_F32) * mx.sigmoid(g.astype(_F32))).astype(g.dtype)
        elif is_q8:
            # A full layer's keys and values in 8 bits (locals/qkv.py): a token a row is attended to in place, the
            # distance's bias and the row's sink in the kernel; a text's few tokens read them unpacked.
            g = gate[:, gate_at : gate_at + qo.shape[1] * qo.shape[2]]
            if seq:
                a = A._attend(qo.transpose(1, 0, 2)[None], qkv.dequantized(keys).astype(qo.dtype),
                              qkv.dequantized(values).astype(qo.dtype), bias[None], sinks[None], kv)
            else:
                start = getattr(kv, "left_padding", None)
                start = start if start is not None else mx.zeros((M,), dtype=mx.int32)
                a = qkv.attend(qo[:, :, None, :], kv.keys, kv.values, kv._idx if hasattr(kv, "_idx") else kv.offset,
                               sinks, A.scale, start, bias=bias)
            a = (a.reshape(M, -1).astype(_F32) * mx.sigmoid(g.astype(_F32))).astype(g.dtype)
        elif not seq or max_win >= S or layer.sliding:
            idx = (kv._idx % S) if isinstance(kv, (RotatingKVCache, BatchRotatingKVCache)) else 0
            counts = mx.minimum(kv.offset, S) if batch else _small(mx.int32, (S,) * (1 if seq else M))
            if use_seq_mma:
                a = attend_seq_mma(qo, keys, values, bias, sinks, gate, idx, counts, A.scale, gate_at, A.window)
            elif use_tiled_mma:
                a = attend_tiled(
                    qo[None], keys, values, bias[None], sinks[None], scale=A.scale, window_size=A.window,
                    q0=counts - M, k0=counts - S, idx=idx, gate=gate[None], gate_at=gate_at, q_bhld=False,
                ).reshape(M, -1)
            else:
                a = attend(qo, keys, values, bias, sinks, gate, idx, counts, A.scale, gate_at, A.window, seq)
        elif use_seq_mma and PAST:
            counts = mx.minimum(kv.offset, S) if batch else _small(mx.int32, (S,))
            a = attend_seq_mma(qo, keys, values, bias, sinks, gate, 0, counts, A.scale, gate_at, 0)
        elif use_tiled_mma and PAST:
            counts = mx.minimum(kv.offset, S) if batch else _small(mx.int32, (S,))
            a = attend_tiled(
                qo[None], keys, values, bias[None], sinks[None], scale=A.scale, window_size=0,
                q0=counts - M, k0=counts - S, idx=0, gate=gate[None], gate_at=gate_at, q_bhld=False,
            ).reshape(M, -1)
        elif seq and PAST and M <= PAST_MAX and full_coalesced:
            counts = mx.minimum(kv.offset, S) if batch else _small(mx.int32, (S,))
            a = attend(qo, keys, values, bias, sinks, gate, 0, counts, A.scale, gate_at, 0, True)
        else:  # a multi-token global pass past the kernel's window: MLX's attention
            g = gate[:, gate_at : gate_at + qo.shape[1] * qo.shape[2]]
            if seq and PAST and M <= PAST_MAX:
                a = attend_past(qo.transpose(1, 0, 2)[None], keys, values, bias, sinks, A.scale)
            elif seq:
                a = A._attend(qo.transpose(1, 0, 2)[None], keys, values, bias[None], sinks[None], kv)
            else:
                a = A._attend(qo[:, :, None, :], keys, values, bias[:, None], sinks[:, None], kv)
            a = (a.reshape(M, -1).astype(_F32) * mx.sigmoid(g.astype(_F32))).astype(g.dtype)
        a = A.o_proj(a)
        overlay_B = getattr(A, "overlay_B", None)
        if overlay_B is not None:
            from .inkling_overlay import project_out_rank_k

            a = project_out_rank_k(a.astype(_F32), overlay_B, getattr(A, "overlay_s", 0.0)).astype(a.dtype)

        boundary = layer.is_block_boundary
        if boundary:
            blocks = normed[None] if blocks is None else mx.concatenate([blocks, normed[None]])
        gated = messages is not None
        mlp_in, _, resid, cs = mix(a, blocks, c.mlp_query, norm_w=c.mlp_norm, eps=args.rms_norm_eps,
                                   conv=(st[2], c.attn_taps, None if boundary else x), messages=messages,
                                   gates=c.mlp_gates if gated else None, moff=msg_off + 3, shape=(M, 1, 1, D), seq=seq)
        E = layer.mlp.experts
        inds, weights = route(mlp_in, c.router_w, c.router_b, layer.mlp.gate.top_k, layer.mlp.gate.route_scale)
        if _read_once(E) and M <= ONCE_MAX:
            # each expert read once for the rows routed to it (locals/inkling_experts.py): MLX's gather reads it
            # again for every row, 8 ms a row over the 48 visits whatever the rows share
            if M == 1:
                k = inds.shape[-1]
                table = (inds.reshape(-1).astype(mx.int32), _small(mx.int32, (1,) * k), _small(mx.int32, tuple((i,) for i in range(k))))
            else:
                most = 8 if (M >= 3 and once.can_mma(E, mlp_in.dtype, M)) else 2
                table = once.slots(inds, E.gate_up_proj.weight.shape[0], most)
            hidden = once.xmm(E.gate_up_proj, mlp_in.reshape(M, D), table, inds.size, inds.shape[-1], False, (E.gate_softcap, E.up_softcap))
            ys = once.xmm(E.down_proj, hidden, table, inds.size, inds.shape[-1], True)
        elif inds.size >= 64:  # by expert, as mlx-lm: MLX then reads an expert once for its tokens
            xs, by, back = _gather_sort(mlp_in, inds)
            hidden = act(E.gate_up_proj(xs, by, sorted_indices=True), E.gate_softcap, E.up_softcap)
            ys = _scatter_unsort(E.down_proj(hidden, by, sorted_indices=True), back, inds.shape)
        else:
            ys = E.down_proj(act(E.gate_up_proj(mlp_in, inds), E.gate_softcap, E.up_softcap), inds)
        mlp_overlay_B = getattr(layer.mlp, "overlay_B", None)
        if mlp_overlay_B is not None:
            from .inkling_overlay import project_out_rank_k

            y_sum = (ys.reshape(M, weights.shape[-1], D).astype(_F32) * weights[..., None]).sum(axis=-2)
            ablate = getattr(layer.mlp, "ablate", None)
            if ablate is not None:
                y_sum = ink.without(y_sum, ablate)
            y_sum = project_out_rank_k(y_sum, mlp_overlay_B, getattr(layer.mlp, "overlay_s", 0.0))
            y_sum = y_sum.astype(ys.dtype).astype(_F32)
            if seq:
                win = mx.concatenate([st[3], y_sum[None]], axis=1)[0]
                r_idx = mx.arange(M)
                lags = win[r_idx[:, None] + mx.arange(4)[None, :]]
                ms = win[r_idx[:, None] + mx.arange(1, 4)[None, :]]
            else:
                lags = mx.concatenate([st[3], y_sum[:, None, :]], axis=1)
                ms = lags[:, 1:, :]
            h = ((lags * c.mlp_taps.T[None]).sum(axis=1) + y_sum) * 0.4472135955
            x = (resid + h.astype(ys.dtype).astype(_F32)).astype(ys.dtype)
        else:
            # (a build with an adapter: the experts' sum without its layer's direction, ``mlp.ablate``)
            x, ms = combine(ys, weights, st[3], c.mlp_taps, resid, seq, getattr(layer.mlp, "ablate", None))
        states = (ks, vs, cs, ms)
        for i, a in enumerate(states):  # (of a text's tokens: the state after each; the last is the cache's)
            conv[i] = a[M - 1 :] if seq else a
        conv.advance(M if seq else 1)
        # a pass whose last tokens may be taken back (a draft: rewind) keeps the state after each
        conv.ink_states = states if seq and getattr(conv, "want_states", False) else None
        conv.ink_windows = None
        return x, blocks


def ko_hd(A) -> int:
    return A.q_l2_clip.scale.shape[-1]


def _log(v: float) -> float:
    import math

    return math.log(v) if v > 0 else float("-inf")


PREFILL_CHUNK = 512  # tokens of a prompt read in one pass (see fuse)


def fuse(model) -> int:
    """Give an Inkling model its one-token steps. Returns the number of layers it covers."""
    text = getattr(getattr(model, "model", None), "language_model", None)
    if not isinstance(text, ink.TextModel) or isinstance(text, FusedText):
        return 0
    if os.environ.get("LOCALS_INKLING_OVERLAY"):
        from .inkling_overlay import apply_overlay_from_env

        apply_overlay_from_env(model)
    text.__class__ = FusedText
    for layer in text.layers:  # (the reference's passes over a prompt's chunks: attention's weights in one kernel)
        layer.self_attn.soft = soft
        layer.self_attn.flash = attend_flash
    # A prompt in chunks of 512: 322 tokens/s on an M4 Pro once the window is full, against 246 in chunks of 128 and
    # 294 at 256 (a chunk reads every expert of a layer once, 180 ms of a chunk whatever its length, and MLX's expert
    # kernel fills its tiles from about 5 tokens an expert), 333 at 768 and 338 at 1,024, whose passes hold 1.5 and
    # 1.8 GB where 512 hold 1.0. Attention keeps up with the chunk: a sliding layer scores a block of queries
    # against the keys it sees (ink.QUERY_BLOCK) and the weights come from one kernel (soft); before, chunks of 256
    # read 272 tokens/s and longer ones no more. The chunk's attention is bounded by the model (MAX_SCORES), so it
    # does not halve as the context grows.
    # The eight full visits' keys and values in 8 bits (locals/qkv.py: groups of 64, attended to in place, with the
    # distance's bias and the row's sink in its kernel): 17 KB a token where bfloat16 keeps 33. After 27k tokens a
    # conversation's state is 0.84 GB where it was 1.26, its prompt is read at 270 tokens/s where it was 244, a step
    # takes 35.9 ms where it took 36.7, and the next token is the same at 48 of 48 places (mean KL 0.0012); 110,592
    # tokens fit beside the weights on a 24 GB Mac where 64,512 did. LOCALS_KV_BITS=16 keeps bfloat16.
    dyadic_env = os.environ.get("LOCALS_DYADIC_KV", "0").strip().lower()
    if (dyadic_env == "qjl" or os.environ.get("LOCALS_QJL_FENWICK", "0") == "1") and text.args.head_dim == 128:
        from .qjl_fenwick import QjlFenwickConfig

        object.__setattr__(model, "qjl_fenwick_cfg", QjlFenwickConfig.from_env(window_chunks=16, sink_tokens=4))
    elif dyadic_env in ("1", "v2") and text.args.head_dim == 128:
        from .dyadic_kv import DyadicConfig

        object.__setattr__(model, "dyadic_kv_cfg", DyadicConfig.from_env(l_ctx=1048576, window_blocks=16, hadamard_v=True))
    elif os.environ.get("LOCALS_KV_BITS", "8") != "16" and text.args.head_dim == 128:
        object.__setattr__(model, "kv8", True)
    object.__setattr__(model, "prefill_chunk_tokens", PREFILL_CHUNK)
    object.__setattr__(model, "prefill_scores", None)
    # A pass over a prompt is evaluated a visit at a time (ink.EVAL_TOKENS), so what it holds goes by its tokens:
    # 0.24 GB for 128, 0.50 for 256, 0.99 for 512. The engine keeps room for a read of its size, not for the
    # largest read it has seen (hybrid_batch._read_bytes): an agent's step reads a tool's result, a few dozen tokens.
    object.__setattr__(model, "read_room_by_size", True)
    # Where the weights leave the engine under 5 GB (the 15.6 GB build on a 24 GB Mac), a prompt cache of 1.25 GB:
    # a conversation's state is 0.25 GB at 1k tokens and 0.48 GB at 7k (40 windows and the rest), so that is the
    # prefix a request went on from, its last reply and the system prompt (service.BatchService).
    object.__setattr__(model, "prompt_cache_bytes", int(1.25 * (1 << 30)))
    # What does not fit there goes to the SSD (the engine's disk cache, which kept system prompts alone): a
    # conversation's prefix every 2,048 tokens read, 7 s of reading for about half a second of writing.
    object.__setattr__(model, "disk_checkpoint_tokens", 2048)
    # With split-K Flash-Decode and multi-core routing, a 1-token step is ~13.7 ms and an n-token verify pass is
    # ~13.7 + 2.55*(n-1) ms (~0.18 steps/drafted token; ~3.5 ms DSpark pass + pipeline handoff ~0.35 steps).
    object.__setattr__(model, "draft_token_cost", float(os.environ.get("LOCALS_INKLING_DRAFT_TOKEN_COST", "0.18")))
    object.__setattr__(model, "draft_max", SEQ_MAX - 1)
    # The server keeps a prompt's prefixes to start later requests from (the system part, the conversation before
    # the last message, where the reply starts) only from 1,024 tokens: shorter ones are cheaper to read again on
    # the models it was set for, at 750 tokens/s and more. At 270 a 1,000-token prompt is 4 s: `locals run`'s agents
    # read theirs (900 to 1,100 tokens) again on every step. From 192 tokens here.
    object.__setattr__(model, "checkpoint_tokens", 192)
    # A raw prompt (/v1/completions: all a base model is asked) keeps prefixes too, at its end and at the last
    # multiple of this many tokens before it (server.Server._text_checkpoints): the same text asked again starts at
    # once, and one that shares its start is read from the multiple, not from its first token.
    object.__setattr__(model, "text_checkpoint_tokens", 2048)
    # A grammar's token tables are 7 bytes a state a token: 1.3 GB on the host and 0.4 on the GPU for a set of tools
    # over these 201,024 tokens, 3 s to make, next to 15.6 GB of weights on a 24 GB Mac. The walk kernel takes the
    # mask from the automaton each step instead (locals/walk.py; forced spans still go in one pass).
    object.__setattr__(model, "walk_constraints", True)
    if "mtp" in model:  # the build's draft model (locals/inkling_draft.py); LOCALS_INKLING_DRAFT=0: as if it had none
        if os.environ.get("LOCALS_INKLING_DRAFT", "1") == "0":
            text.taps = None
            object.__setattr__(model, "draft_off", True)
        else:
            from .spec.policy import StepCosts

            model.mtp.bind(model)
            v_row = float(os.environ.get("LOCALS_INKLING_DRAFT_TOKEN_COST", "0.18"))
            d_cost = float(os.environ.get("LOCALS_INKLING_DRAFT_COST", "0.30"))
            min_p = float(os.environ.get("LOCALS_INKLING_DRAFT_P", "0.58"))
            min_cum = float(os.environ.get("LOCALS_INKLING_DRAFT_CUM", "0.36"))
            p0_env = os.environ.get("LOCALS_INKLING_DRAFT_VERIFY_P0")
            v_ovh = 0.04
            costs = StepCosts(
                draft_step_0=min(d_cost, 0.18),
                draft_step_more=max(0.0, (d_cost - min(d_cost, 0.18)) / 4.0),
                verify_row=v_row,
                verify_overhead=v_ovh,
                min_p_more=min_p,
                min_cum=min_cum,
                verify_p0_floor=float(p0_env) if p0_env is not None else 0.0,
            )
            object.__setattr__(model, "_step_costs", costs)
            object.__setattr__(model, "draft_model_cost", d_cost)
            object.__setattr__(model, "draft_min_p", costs.min_p_more)
            object.__setattr__(model, "draft_min_cum", costs.min_cum)
            object.__setattr__(model, "draft_verify_p0", costs.verify_p0)
    return len(text.layers)


def drafts_ok(cache) -> bool:
    """Whether a pass may feed tokens that are taken back after it (rewind): a batch of one row, nothing padded."""
    for c in cache:
        if isinstance(c, ArraysCache):
            if c.lengths is not None:
                return False
        elif not isinstance(c, (BatchKVCache, BatchRotatingKVCache, qkv.BatchQuantizedKVCache)):
            return False
    return True


def rewind(cache, drop: int) -> None:
    """Take back the last ``drop`` tokens of the pass just made over several tokens (a draft whose end the model
    did not confirm). A full layer's keys are cut off; a window's too, which that pass left in order with the keys
    it would otherwise have pushed out (mlx-lm keeps a window plus the pass); each convolution goes back to the
    inputs before the first token dropped, from the pass's own (``ink_windows``, which the reference keeps for a
    pass it is told may be rewound)."""
    for c in cache:
        if isinstance(c, ArraysCache):
            states, windows = getattr(c, "ink_states", None), getattr(c, "ink_windows", None)
            if states is not None:  # (a pass in kernels: the state after each of its tokens)
                for i, a in enumerate(states):
                    keep = a.shape[0] - drop
                    c[i] = a[keep - 1 : keep]
            elif windows is not None:
                for i, w in enumerate(windows):
                    keep = w.shape[1] - 3 - drop  # (tokens of the pass that stay)
                    c[i] = w[:, keep : keep + 3] + 0
            else:
                raise RuntimeError("a pass kept no convolution inputs to rewind to")
            c.ink_states = c.ink_windows = None
        feats = getattr(c, "ink_feats", None)
        if feats is not None:  # (the draft model's first cache: the pass's states, to the last token kept)
            keep_f = feats.shape[1] - drop
            if keep_f <= 0:
                raise ValueError(f"cannot rewind {drop} tokens with only {feats.shape[1]} ink_feats")
            c.ink_feats = feats[:, :keep_f]
        match c:
            case ArraysCache():
                pass
            case BatchRotatingKVCache():
                if c.keys.shape[2] > c.max_size:
                    n = c.keys.shape[2] - drop
                    c.keys, c.values = c.keys[..., :n, :], c.values[..., :n, :]
                    c._idx, c._offset, c.offset = n, c._offset - drop, c.offset - drop
                elif c.rotated:
                    c._idx = ((c._idx - drop - 1) % c.max_size) + 1
                    c._offset -= drop
                    c.offset = c.offset - drop
                    c.left_padding = c.left_padding + drop
                else:
                    c._idx -= drop
                    c._offset -= drop
                    c.offset = c.offset - drop
            case _:
                trim_multipole(c, drop)
