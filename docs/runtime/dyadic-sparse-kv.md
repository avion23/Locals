# Dyadic-Compensated Sparse RoPE (GQA) & Absorbed-MLA KV-Cache Attention (v2)

Specification and implementation notes for `locals/dyadic_kv.py` and its integration into Inkling-2-Mini (`inkling2_loop`).

Related: [Runtime and kernels](README.md), [The package](../../locals/README.md), [Prompt cache](../prompt-cache/README.md).

---

## 1. Specification (v2)

### Step 1 — Hyperparameters, exact partition, and token-mass invariant

For a given layer/visit with softmax scale `tau > 0` (`tau = 1 / sqrt(d)` for GQA, or `tau = mscale / sqrt(d_nope + d_R)` for absorbed MLA):

- `H_kv >= 1`: KV heads (`H_kv = 1` for MLA), `G_h`: query heads sharing KV head `h`.
- `d` (even): RoPE key/query dimension (`head_dim` in GQA, `d_R` in MLA).
- `S >= 0`: exact attention-sink prefix tokens (e.g., `S = 4` or `16`).
- `B >= 2` (power of two): block size (e.g., `B = 64`).
- `W_B >= 1`: exact local sliding-window blocks (e.g., `W_B = 8` for 512 tokens, `W_B = 16` for 1024 tokens).
- `k >= 0`: top-`k` retrieved evicted blocks per KV head.
- `L_ctx`: native pretrained context horizon.
- `L_knee = max(W_B * B, floor(0.75 * L_ctx))`: exact-RoPE linear knee.
- `L_cap = L_ctx - 1` (`L_cap > L_knee`): asymptotic RoPE lag ceiling.

At decode step `t >= 0`: for `t < S`, attend exactly over `H_t = [0, t]`. For `t >= S`:

```text
N_t := floor((t - S) / B) + 1
b_t := max(0, N_t - W_B)
s_t := S + b_t * B

H_t := [0, S) U [s_t, t]
C_t := { c_n := [S + n*B, S + (n + 1)*B) : 0 <= n < b_t }
```

**Conservation invariant:** `|H_t| + b_t * B = t + 1`.

### Step 2 — Commuting Hadamard value gauge & pre-RoPE key quantization

Store keys in the unrotated pre-RoPE frame `k_(j,h)^(0) := R(-j) k_(j,h)` and unrotate each step's queries `q_(t,g)^(0) := R(-t) q_(t,g)`.

Because a 32-wide Walsh-Hadamard matrix `H_32` mixes 16 RoPE frequencies (`[H_32, R(j)] != 0`), never apply `H_32` to RoPE keys `k^(0)`:

- **(a) Zero-FLOP offline Hadamard gauge on RoPE-free spaces** (only when weights are dense/commuting and no non-commuting elementwise op sits between value output and `W_O`):
  - GQA: `W_(V,h) <- H W_(V,h)`, `W_(O,g) <- W_(O,g) H^T` where `H = I_(d_v / 32) (x) H_32`.
  - MLA: `W_(UK,g) <- H W_(UK,g)`, `W_(UV,g) <- W_(UV,g) H^T` (with `c_t^KV <- H c_t^KV`).
  - Helpers: `conjugate_gqa_vo_hadamard`, `conjugate_mla_hadamard` in `locals/dyadic_kv.py`.
- **(b) Groupwise affine quantization** (`G_q in {16, 32}`, `nu in {4, 8}`):
  - `delta_x := max(x_max - x_min, 1e-8) / (2^nu - 1)`
  - `Q_nu(x) := delta_x * round((x - x_min) / delta_x) + x_min`
  - Hot tokens `j in H_t` stay full precision (`FP16`/`BF16`); evicted tokens `j in [S, s_t)` store `(Q_nu(k^(0)), Q_nu(v))`.

### Step 3 — C^1 relative-lag compression and Dirichlet damping

For relative lag `Delta = t - p >= 0`:

```text
psi(Delta) := Delta                                                                  if 0 <= Delta <= L_knee
            | L_knee + (L_cap - L_knee) * tanh((Delta - L_knee) / (L_cap - L_knee))  if Delta > L_knee

delta_t(p)      := psi(t - p) < L_ctx
w_tilde_t(a, z) := max(1.0, psi(t - a) - psi(t - z) + 1.0)
```

For phase width `w >= 1` and plane frequency `theta_m >= 0`:

```text
alpha_m(w) := 1                                          if w <= 1 or theta_m == 0
            | sin(w * theta_m / 2) / (w * sin(theta_m / 2))  if w > 1 and w * theta_m < 2*pi
            | 0                                          if w * theta_m >= 2*pi

beta_m(w)  := 1                                          if w <= 1 or theta_m == 0
            | sin(w * theta_m) / (w * sin(theta_m))      if w > 1 and w * theta_m < 2*pi
            | 0                                          if w * theta_m >= 2*pi
```

Positivity guarantee for all `w >= 1, theta_m >= 0`: `1 - beta_m(w) >= 0` and `(1 + beta_m(w)) / 2 - alpha_m(w)^2 >= 0`.

### Step 4 — SO(2)-invariant block variance & UCB router

For evicted block `c = [a_c, z_c]`, store compact mean and raw second moment sketches `(k_bar_(c,h)^(0), d_(c,h))`. For each 2D RoPE plane `m` with pair `(2m - 1, 2m)` and `e_m = (d_(2, 2m-1) + d_(2, 2m)) / 2`:

```text
sigma_i^2(k_bar, d_2, w) := max(0, (1 - beta_m(w)) * e_m + beta_m(w) * d_(2,i) - alpha_m(w)^2 * k_bar_i^2)
```

For NoPE coordinates (`theta_m = 0`), this reduces identically to `max(0, d_(2,i) - k_bar_i^2)`.

With `gamma := sqrt(2 * ln B)` (2.884 for `B = 64`), `c_mid = (a_c + z_c) / 2`, `delta_(t,c) = psi(t - c_mid)`, `w_(t,c) = w_tilde_t(a_c, z_c)`:

```text
q_tilde_(c,g) := R(+delta_(t,c)) q_(t,g)^(0)
z_bar_(c,g)   := tau * <q_tilde_(c,g), D(w_(t,c)) k_bar_(c,h)^(0)>
V_(c,g)       := tau^2 * <(q_tilde_(c,g))^(*2), sigma^2(k_bar_(c,h)^(0), d_(c,h), w_(t,c))>
score_(t,h)(c):= max_(g in G_h) (z_bar_(c,g) + gamma * sqrt(V_(c,g)))
```

Select top-`k` blocks `B_(t,h)` per KV head (`U_(t,h) = union_(c in B_(t,h)) c`).

### Step 5 — FP32/INT64 dyadic carry-tree & zero-DRAM subtraction

Maintain one dyadic carry-stack `M_(t,h)` per KV head (`<= floor(log_2 b_t) + 1 <= 16` nodes, `< 8 KB/head`), storing counts/positions `(m_b, S_b^p, a_b, z_b)` in exact integer (`INT64` / Python `int`) and vector sums `(S_b^k, S_b^v, S_b^(k2))` in `FP32`.

On block eviction, push level-0 leaf `(0, mu_(c,h))` and binary-carry merge while the top two stack entries share level `l`. At attention time, compute `mu_(c,h)` on the fly from the loaded quantized blocks `c in B_(t,h)` and subtract each from its unique containing node `b` (`a_b <= a_c` and `z_c <= z_b`). Retain active residual buckets `M_(t,h)^* = { b : m'_(b,h) > 0 }`.

**Exact mass conservation:** `|H_t| + |U_(t,h)| + sum_(b in M_(t,h)^*) m'_(b,h) = t + 1`.

### Step 6 & 7 — Padé-saturated 2nd-order cumulant & fused online softmax

For each residual bucket `b in M_(t,h)^*`:

```text
delta_(t,b,h) := psi(t - p_bar_(b,h))
w_(t,b)       := w_tilde_t(a_b, z_b)
q_tilde_(b,g) := R(+delta_(t,b,h)) q_(t,g)^(0)
V_(b,g)       := tau^2 * <(q_tilde_(b,g))^(*2), sigma^2(k_bar_(b,h)^(0), d_(b,h), w_(t,b))>
raw_Delta     := 0.5 * g_(visit,g) * V_(b,g)
Delta_(b,g)   := raw_Delta / (1.0 + raw_Delta / Delta_max)    # default g = 1.0, Delta_max = 3.0
logit_(b,g)   := tau * <q_tilde_(b,g), D(w_(t,b)) k_bar_(b,h)^(0)> + Delta_(b,g) + ln(m'_(b,h))
```

Stream `H_t U U_(t,h) U M_(t,h)^*` (plus any per-head sink logit and relative distance bias) through one FP32 online log-sum-exp accumulator (`locals_dyadic_flash_decode` on single-token decode).

### Step 8 — Architecture specializations

- **8A (GQA / Looped models):** Index independent `DyadicKVCache` instances by `(execution_visit_idx, kv_head_h)`. Optional `calibrate_dyadic_gains(...)` freezes model weights and fits `g_(visit,g) in [0, 2]` (and optionally `gamma in [1.5, 4.0]`) against `KL(p_exact || p_dyadic)`.
- **8B (Absorbed MLA):** Implemented as `DyadicMLACache` (`H_kv = 1`, `c_j^KV` Hadamard-rotated with `theta_m = 0`, pre-RoPE `k_j^(R,0)`, `tau = mscale / sqrt(d_nope + d_R)`, shared node omitting `S^v`, optional external DSA scores or internal `[H_q, d_c] x [d_c, b_t]` + RoPE UCB router, single `W_UV` projection on `o_run / l_run`).

---

## 2. Inkling-2-Mini (`inkling2_loop`) Specialization & Constraints

Verified against `locals/models/inkling2_loop.py` and the `inkling2_loop` checkpoint geometry:

- **Global visits only:** 24 physical layers run as 48 execution visits (`6 + 12*3 + 6`). 40 visits are sliding-window (`window = 1024`, `RotatingKVCache`). Only **8 visits** are global attention (physical layers `5, 11, 17, 23` across loop passes; `H_q = 24, H_kv = 8, head_dim = d_v = 128`). Each global visit gets its own independent `DyadicKVCache(cfg, visit_idx=v_idx)`.
- **Pure NoPE (`theta_m = 0`):** Inkling-2-Mini's trunk has no RoPE (only its DSpark draft model uses `rope_theta = 1e6`). Positional information comes from:
  1. Learned distance bias `bias[dist]` for `0 <= dist < rel_extent = 1024` (and `0.0` beyond `1024`).
  2. Short causal convolutions (`sconv_kernel_size = 4`) on K/V.
  3. Query log-scaling past `log_scaling_n_floor = 8192`.
  4. Per-token, per-head `sinks(x_q)` logit and elementwise `out * sigmoid(gate)` before `o_proj`.
- **Why offline `W_V`/`W_O` Hadamard folding is blocked on Inkling-2-Mini:**
  1. `v_sconv` (per-channel depthwise conv) sits between `v_proj` and the KV cache.
  2. Elementwise `out * sigmoid(gate)` sits between attention output and `o_proj`, and does not commute with `H_32`.
  3. `v_proj` and `o_proj` are stored 8-bit affine quantized (`group_size = 64`), not dense FP16/BF16.
  - **Resolution:** Inkling global visits never mutate weights. When `hadamard_v=True`, `DyadicKVCache` applies online self-inverse `fwht32` (`H_32`) to cached `v` before `Q_nu` quantization and applies `fwht32` again to `o_run / l_run` before `* sigmoid(gate)`. Because `v` is already RMS-normalized (`use_value_norm_no_gamma = true`), orthogonal `H_32` smooths outliers with zero weight mutation.
- **Exact `rel_extent` and DSpark rollback safety:** Default `B = 64, W_B = 16` gives `W_B * B = 1024 == rel_extent`, so:
  - Every evicted block has `dist >= 1024`, where `bias[dist] == 0` identically.
  - Every `dist < 1024` token remains full-precision in `H_t` with exact `bias[dist]`.
  - Speculative draft rewinds (`trim(n)`) stay strictly inside `H_t` and fail closed (`ValueError`) if a trim would cross into evicted blocks.
- **Batching:** `BatchDyadicKVCache` wraps per-row `DyadicKVCache` instances and is allowlisted alongside `BatchQuantizedKVCache` in `locals/hybrid_batch.py`.

---

## 3. Configuration & Environment Variables

Disabled by default (zero change to stock `kv8` / `bf16` behavior). Enable with `LOCALS_DYADIC_KV=1` or `start-inkling.sh --dyadic-kv`:

| Env var | Default | Meaning |
|---|---|---|
| `LOCALS_DYADIC_KV` | `0` | Enable `DyadicKVCache` on Inkling global visits (`1` = on) |
| `LOCALS_DYADIC_BITS` | `4` | Evicted block quantization bit width (`4` or `8`) |
| `LOCALS_DYADIC_GROUP` | `32` | Quantization group size (`16` or `32`) |
| `LOCALS_DYADIC_SINK` | `16` | Exact sink prefix tokens `S` |
| `LOCALS_DYADIC_BLOCK` | `64` | Evicted block size `B` (power of two) |
| `LOCALS_DYADIC_WINDOW_BLOCKS` | `16` | Exact local window blocks `W_B` (`16 * 64 = 1024` for Inkling) |
| `LOCALS_DYADIC_TOPK` | `16` | Retrieved evicted blocks `k` per KV head |
| `LOCALS_DYADIC_GAIN` | `1.0` | Cumulant gain `g` |
| `LOCALS_DYADIC_DELTA_MAX` | `3.0` | Padé saturation ceiling `Delta_max` |
| `LOCALS_DYADIC_HADAMARD` | `1` | Online self-inverse `H_32` on cached values (`1` = on, `0` = off) |

## 4. Verification

```bash
/Users/avion/.local/share/uv/tools/locals/bin/python -m pytest tests/test_dyadic_kv.py -v
```

Covers partition conservation, Hadamard orthogonality & offline conjugation helpers, affine `Q_4`/`Q_8`, `psi(Delta)` $C^1$ continuity, Dirichlet positivity, SO(2) variance limits, UCB routing, dyadic carry-tree overflow-free merges & zero-DRAM subtraction, Padé gradients, `DyadicKVCache` multi-visit isolation & `trim()` safety, `DyadicMLACache` (Step 8B), `locals_dyadic_flash_decode` Metal kernel parity (`< 1e-4`), and Step 8A `g` calibration KL reduction.
