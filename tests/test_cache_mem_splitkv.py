"""Unit tests for OS memory headroom clamps, RAM/SSD cache sizing, Inkling prompt-cache fixes,
async SPSC disk writer, chunk-interleaved prefill, and zero-CoW SplitKVCache stack.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache, load_prompt_cache, save_prompt_cache

from locals import hybrid_batch as hb
from locals import os_mem
from locals.engine import Controller
from locals.hybrid_batch import DiskPromptCache, HybridBatchEngine, _keep_reply_state, _reply_entry, chain_cache
from locals.multipole_kv import MultipoleKVCache
from locals.packed import Request
from locals.split_kv import (
    FrozenPrefix,
    SharedBatchSplitKVCache,
    SplitIndexerCache,
    SplitKVCache,
    deduplicated_cache_nbytes,
    promote_prompt_cache,
    split_kv_enabled,
    split_threshold,
)

GiB = 1 << 30
MiB = 1 << 20


# ---------------------------------------------------------------------------
# 1. os_mem conservation & telemetry
# ---------------------------------------------------------------------------


def test_os_mem_conservation_and_pressure_clamps():
    # 64 GiB host, 36 GiB occupied by other apps, 18 GiB self weights already in U_sys -> 24 GiB budget
    phys = 64 * GiB
    gpu = int(55.66 * 1e9)
    self_fp = 18 * GiB
    u_other = 36 * GiB
    snap = os_mem.compute_headroom(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=u_other + self_fp,
        self_footprint_bytes=self_fp,
        pressure_level=os_mem.PRESSURE_NORMAL,
    )
    assert snap.other_used_bytes == u_other
    assert snap.available_headroom_bytes == 24 * GiB
    assert snap.effective_limit_bytes == 24 * GiB

    # Self-weight subtraction invariance: doubling self_fp inside used_sys_bytes keeps headroom unchanged
    snap2 = os_mem.compute_headroom(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=u_other + 2 * self_fp,
        self_footprint_bytes=2 * self_fp,
        pressure_level=os_mem.PRESSURE_NORMAL,
    )
    assert snap2.available_headroom_bytes == snap.available_headroom_bytes

    # WARN strictly clamps below NORMAL when headroom exceeds self + 512 MiB
    snap_warn = os_mem.compute_headroom(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=u_other + self_fp,
        self_footprint_bytes=self_fp,
        pressure_level=os_mem.PRESSURE_WARN,
    )
    assert snap_warn.effective_limit_bytes < snap.effective_limit_bytes

    # CRITICAL caps effective_limit <= self_footprint_bytes
    snap_crit = os_mem.compute_headroom(
        phys_bytes=phys,
        gpu_limit_bytes=gpu,
        used_sys_bytes=u_other + self_fp,
        self_footprint_bytes=self_fp,
        pressure_level=os_mem.PRESSURE_CRITICAL,
    )
    assert snap_crit.effective_limit_bytes <= self_fp


def test_os_mem_live_reader_latency_and_posix_fallback(monkeypatch):
    snap = os_mem.read_mem_snapshot()
    assert snap.phys_bytes > 0
    assert snap.used_sys_bytes > 0
    assert snap.pressure_level in (os_mem.PRESSURE_NORMAL, os_mem.PRESSURE_WARN, os_mem.PRESSURE_CRITICAL)
    assert 0 <= snap.effective_limit_bytes <= snap.gpu_limit_bytes

    t0 = time.perf_counter()
    for _ in range(500):
        os_mem.read_raw_os_mem()
    us_per_call = (time.perf_counter() - t0) / 500 * 1e6
    assert us_per_call < 200.0, f"expected sub-200us read_raw_os_mem, got {us_per_call:.1f} us"

    monkeypatch.setattr(os_mem.sys, "platform", "linux")
    raw = os_mem.read_raw_os_mem()
    assert len(raw) == 4 and all(isinstance(x, int) for x in raw)


def test_engine_refresh_os_headroom_sheds_on_critical(monkeypatch):
    eng = SimpleNamespace(
        memory_limit=50 * GiB,
        _base_memory_limit=50 * GiB,
        _gpu_memory_limit=50 * GiB,
        _memory_margin=GiB,
        _last_os_check=0.0,
        snapshots={(1, 2): []},
    )
    eng._refresh_os_headroom = HybridBatchEngine._refresh_os_headroom.__get__(eng)
    lru = chain_cache(16, 1 * GiB)
    k = KVCache()
    k.update_and_fetch(mx.ones((1, 2, 8, 4)), mx.ones((1, 2, 8, 4)))
    lru.insert_cache("m", [1, 2, 3], [k], cache_type="system")
    assert len(lru) == 1

    eng._os_headroom = lambda: os_mem.MemSnapshot(
        phys_bytes=64 * GiB,
        gpu_limit_bytes=55 * GiB,
        used_sys_bytes=62 * GiB,
        self_footprint_bytes=10 * GiB,
        other_used_bytes=52 * GiB,
        pressure_level=os_mem.PRESSURE_CRITICAL,
        available_headroom_bytes=8 * GiB,
        effective_limit_bytes=8 * GiB,
    )
    eng._refresh_os_headroom(lru)
    assert len(lru) == 0
    assert eng.snapshots == {}
    assert eng.memory_limit <= mx.get_active_memory() + (1 << 20)


# ---------------------------------------------------------------------------
# 2. DiskPromptCache _prune retains newest system per model + SPSC async writer
# ---------------------------------------------------------------------------


def _kv_list(n=8, seed=1):
    c = KVCache()
    k = mx.random.normal((1, 2, n, 4), key=mx.random.key(seed))
    c.update_and_fetch(k, k * 2)
    mx.eval(c.state)
    return [c]


def test_disk_prune_retains_newest_system_per_model_before_evicting(tmp_path):
    # Model A has a system snapshot (older mtime than Model B's user snapshot)
    dir_a = tmp_path / "model-a"
    dir_b = tmp_path / "model-b"
    dir_a.mkdir()
    dir_b.mkdir()
    for d, name, mtime, kind in (
        (dir_a, "sys_old", 10.0, None),
        (dir_a, "sys_new", 20.0, None),
        (dir_b, "user_newer", 30.0, "user"),
        (dir_b, "sys_b", 40.0, None),
    ):
        (d / f"{name}.safetensors").write_bytes(b"x" * 10000)
        (d / f"{name}.tokens.json").write_text("[1]")
        if kind is not None:
            (d / f"{name}.kind").write_text(kind)
        os.utime(d / f"{name}.safetensors", (mtime, mtime))

    # Cap fits 2 entries (20,000 bytes): should keep sys_new (dir_a) and sys_b (dir_b), pruning sys_old + user_newer
    disk = DiskPromptCache(dir_b, max_gb=25000 / GiB)
    disk._prune()
    assert (dir_a / "sys_new.safetensors").exists()
    assert (dir_b / "sys_b.safetensors").exists()
    assert not (dir_a / "sys_old.safetensors").exists()
    assert not (dir_b / "user_newer.safetensors").exists()


def test_spsc_disk_writer_nonblocking_cow_immutable_and_backpressure(tmp_path, monkeypatch):
    disk = DiskPromptCache(tmp_path / "m", max_gb=1.0)
    gate = __import__("threading").Event()
    orig_write = disk._write_job

    def slow_write(job):
        gate.wait(timeout=2.0)
        orig_write(job)

    monkeypatch.setattr(disk, "_write_job", slow_write)

    c0 = _kv_list(16, seed=7)
    orig_k = mx.array(c0[0].keys[..., :16, :])

    t0 = time.perf_counter()
    assert disk.enqueue_save([1, 2, 3, 4], c0, kind="system") is True
    # Mutate c0 immediately after enqueue_save (simulating next decode/prefill write)
    c0[0].update_and_fetch(mx.ones((1, 2, 4, 4)) * 99.0, mx.ones((1, 2, 4, 4)) * 99.0)
    mx.eval(c0[0].state)
    # Fill remaining SPSC capacity=3 (1 dequeued in flight + 3 queued -> 5th hits BACKPRESSURE)
    results = [disk.enqueue_save([10 + i, 20], _kv_list(8, seed=10 + i), kind="user") for i in range(6)]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 250.0, f"enqueue_save blocked producer ({elapsed_ms:.1f} ms)"
    assert False in results
    assert disk.stats()["dropped_full"] >= 1
    assert disk.longest([1, 2, 3, 4, 5]) == 4  # visible in inflight immediately

    gate.set()
    assert disk.flush(timeout=5.0)
    disk.close(timeout=5.0)

    assert not list((tmp_path / "m").glob(".*.tmp.*"))
    loaded, n = disk.load([1, 2, 3, 4, 5])
    assert n == 4
    assert bool(mx.array_equal(loaded[0].keys[..., :4, :], orig_k[..., :4, :]))


# ---------------------------------------------------------------------------
# 3. Inkling prompt-cache fixes, _checkpoint compress_states=False, PRNG, _OutView
# ---------------------------------------------------------------------------


def test_reply_entry_handles_kv_subclasses_and_multipole():
    class CustomKV(KVCache):
        pass

    k0 = CustomKV()
    k0.update_and_fetch(mx.ones((1, 2, 8, 4)), mx.ones((1, 2, 8, 4)))
    mp = MultipoleKVCache()
    mp.update_and_fetch(mx.ones((1, 2, 8, 4)), mx.ones((1, 2, 8, 4)))
    arr = ArraysCache(1)
    arr[0] = mx.ones((1, 4))

    req = SimpleNamespace()
    _keep_reply_state(req, 8, [k0, mp, arr], compress=False)
    # Advance k0 and mp past n=8 (even simulate mp compaction delta > 0!)
    k0.update_and_fetch(mx.zeros((1, 2, 4, 4)), mx.zeros((1, 2, 4, 4)))
    mp.update_and_fetch(mx.zeros((1, 2, 4, 4)), mx.zeros((1, 2, 4, 4)))
    from dataclasses import replace

    mp._mp = replace(mp._mp, delta=4)
    entry = _reply_entry(req, [k0, mp, arr])
    assert entry is not None
    assert entry[0].offset == 8 and entry[1].offset == 8


def test_cp_gap_promotes_assistant_so_next_turn_does_not_delete_it():
    lru = chain_cache(max_size=16, max_bytes=1 << 30, compress_states=False)
    a1 = ArraysCache(1)
    a1[0] = mx.ones((1, 4))
    t1 = list(range(1, 41))
    lru.insert_cache("m", t1, [a1], cache_type="assistant")
    # Turn 2 has a "user" checkpoint 1 token after Turn 1 (< _CP_GAP=32) -> promote_user preserves it
    assert lru.promote_user("m", t1) is True
    a2 = ArraysCache(1)
    a2[0] = mx.ones((1, 4)) * 2
    t2 = t1 + [41, 42, 43]
    lru.insert_cache("m", t2, [a2], cache_type="assistant")
    # Turn 1 boundary prefix MUST still exist in lru!
    c_hit, rest = lru.fetch_nearest_cache("m", t1 + [999])
    assert c_hit is not None and rest == [999]


def test_checkpoint_respects_compress_states_false():
    lru = chain_cache(max_size=16, max_bytes=1 << 30, compress_states=False)
    gdn = ArraysCache(2)
    gdn[0] = mx.zeros((1, 3, 64), dtype=mx.bfloat16)
    gdn[1] = mx.ones((1, 4, 64, 64), dtype=mx.float32) * 0.25
    mx.eval(gdn.state)

    eng = SimpleNamespace(
        memory_limit=0,
        disk=None,
        lm=SimpleNamespace(),
        _inkling=lambda: False,
        _room_for_copy=lambda *a: True,
    )
    eng._checkpoint = HybridBatchEngine._checkpoint.__get__(eng)
    req = SimpleNamespace(prompt=list(range(1, 20)))
    entry = {"r": req, "cache": [gdn], "cps": [(10, "user")]}
    eng._checkpoint(entry, lru, "m")
    fetched, _ = lru.fetch_nearest_cache("m", list(range(1, 15)))
    assert fetched is not None
    assert fetched[0][1].dtype == mx.float32
    assert getattr(fetched[0], "_int8_g32_slots", None) is None


def test_outview_avoids_copy_and_matches_spec_fsm():
    from locals.spec.policy import RoundRequested, SpecFsm, StepCosts, VocabSubsetSpec

    costs = StepCosts(0.05, 0.05, 0.13, 0.07, 0.5, 0.25)
    subset = VocabSubsetSpec(100, 200, 300, 16)
    f_ref = SpecFsm(costs, subset)
    f_view = SpecFsm(costs, subset)
    out = []
    ov = hb._OutView(out)
    for tok in range(1, 60):
        out.append(tok * 3)
        p1 = f_ref.dispatch(RoundRequested(tuple(out), out[-1], 100 - len(out), True)).plan
        p2 = f_view.dispatch(RoundRequested(ov, out[-1], 100 - len(ov), True)).plan
        assert p1 == p2


def test_seeded_prng_single_advance_in_launch1():
    class Body(nn.Module):
        def __init__(self, v=32, d=8):
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = []

        def __call__(self, x, cache=None):
            return self.embed_tokens(x)

    class TinyLM(nn.Module):
        def __init__(self, v=32, d=8):
            super().__init__()
            self.model = Body(v, d)
            self.lm_head = nn.Linear(d, v, bias=False)
            self.args = {"num_key_value_heads": 1, "head_dim": d, "hidden_size": d, "num_attention_heads": 1}

    m = TinyLM()
    mx.eval(m.parameters())
    eng = HybridBatchEngine(m, SimpleNamespace(eos_token_ids=[0]), n_slots=2)
    r = SimpleNamespace(temp=0.8, top_p=None, top_k=None, seed=123, draws=0)
    x = mx.array([3], dtype=mx.int32)
    y = eng._launch1(None, x, None, 0.0, ([r], [16]))
    mx.eval(y)
    assert r.draws == 1


def test_host_pads_and_host_last_invalidation():
    b1 = BatchKVCache([1, 0, 2])
    b1.update_and_fetch(mx.ones((3, 1, 5, 4)), mx.ones((3, 1, 5, 4)))
    a1 = ArraysCache(2)
    a1[0] = mx.zeros((3, 2, 4))
    a1[1] = mx.ones((3, 2))
    a1._host_last = (a1[1], "stale")
    hb._filter([b1, a1], mx.array([0, 2]))
    assert getattr(a1, "_host_last", None) is None
    assert hasattr(b1, "_host_pads") and b1._host_pads[0] is b1.left_padding
    assert b1._host_pads[1] == [0, 1]

    # _place clears _host_last on target ArraysCache
    b2 = BatchKVCache([0, 0])
    b2.update_and_fetch(mx.ones((2, 1, 6, 4)), mx.ones((2, 1, 6, 4)))
    a2 = ArraysCache(2)
    a2[0] = mx.zeros((2, 2, 4))
    a2[1] = mx.zeros((2, 2))
    a2._host_last = (a2[1], "stale")
    m_kv = BatchKVCache([0])
    m_kv.update_and_fetch(mx.ones((1, 1, 3, 4)), mx.ones((1, 1, 3, 4)))
    m_arr = ArraysCache(2)
    m_arr[0] = mx.ones((1, 2, 4))
    m_arr[1] = mx.ones((1, 2)) * 7
    assert HybridBatchEngine._place([b2, a2], 0, [m_kv, m_arr], 0) is True
    assert a2._host_last is None


def test_kv_bytes_per_token_exact_qwen4_and_inkling():
    class FakeModel(nn.Module):
        def __init__(self, caches_fn):
            super().__init__()
            self._caches_fn = caches_fn
            self.args = {}

        def make_cache(self):
            return self._caches_fn()

        def model(self, x, cache=None):
            for c in cache:
                if isinstance(c, KVCache):
                    hk, dh = c._shape_spec
                    c.update_and_fetch(mx.zeros((1, hk, 1, dh), dtype=mx.bfloat16), mx.zeros((1, hk, 1, dh), dtype=mx.bfloat16))
            return x

    def make_qwen4_caches():
        out = []
        for _ in range(10):
            ka = KVCache(); ka._shape_spec = (2, 256)
            ki = KVCache(); ki._shape_spec = (1, 128)
            out.extend([ka, ki])
        ma = KVCache(); ma._shape_spec = (2, 256)
        mi = KVCache(); mi._shape_spec = (1, 128)
        out.extend([ma, mi])
        return out

    eng_q = HybridBatchEngine(FakeModel(make_qwen4_caches), SimpleNamespace(eos_token_ids=[0]))
    assert eng_q._kv_bytes_per_token() == 28160  # 27.5 KiB/tok exact (not 44 KiB/tok)

    def make_ink_caches():
        out = []
        for _ in range(8):
            ka = KVCache(); ka._shape_spec = (8, 128)
            out.append(ka)
        mp = MultipoleKVCache(); mp._shape_spec = (2, 128)
        out.append(mp)
        return out

    eng_i = HybridBatchEngine(FakeModel(make_ink_caches), SimpleNamespace(eos_token_ids=[0]))
    assert eng_i._kv_bytes_per_token() == 32768  # 32 KiB/tok exact (excludes MultipoleKVCache)


# ---------------------------------------------------------------------------
# 4. Bounded chunk-interleaved prefill (_step_interleave)
# ---------------------------------------------------------------------------


class _ToyNonMixLM(nn.Module):
    """Minimal synthetic recurrent+attention LM (mixed.supported == False) for deterministic batch tests."""

    def __init__(self, vocab=64, dims=16, hk=2, dh=8):
        super().__init__()
        self.vocab = vocab
        self.dims = dims
        self.hk = hk
        self.dh = dh
        self.embed = nn.Embedding(vocab, dims)
        self.embed_tokens = self.embed
        self.wk = nn.Linear(dims, hk * dh, bias=False)
        self.wv = nn.Linear(dims, hk * dh, bias=False)
        self.wq = nn.Linear(dims, hk * dh, bias=False)
        self.wo = nn.Linear(hk * dh, dims, bias=False)
        self.head = nn.Linear(dims, vocab, bias=False)
        self.args = {"num_key_value_heads": hk, "head_dim": dh, "hidden_size": dims, "num_attention_heads": hk}
        self.layers = []

    def make_cache(self):
        return [KVCache(), ArraysCache(1)]

    def __call__(self, x, cache=None):
        from mlx_lm.models.base import create_attention_mask

        B, L = x.shape
        h = self.embed(x)
        if cache is None:
            cache = self.make_cache()
        kv, arr = cache
        mask = create_attention_mask(h, kv)
        q = self.wq(h).reshape(B, L, self.hk, self.dh).transpose(0, 2, 1, 3)
        k = self.wk(h).reshape(B, L, self.hk, self.dh).transpose(0, 2, 1, 3)
        v = self.wv(h).reshape(B, L, self.hk, self.dh).transpose(0, 2, 1, 3)
        k, v = kv.update_and_fetch(k, v)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.dh ** -0.5, mask=mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, L, self.hk * self.dh)
        prev = arr[0] if arr[0] is not None else mx.zeros((B, 1, self.dims), dtype=h.dtype)
        lengths = getattr(arr, "lengths", None)
        if lengths is not None:
            last = mx.stack([h[b, max(0, int(lengths[b].item()) - 1) : max(1, int(lengths[b].item())), :] for b in range(B)], axis=0)
        else:
            last = h[:, -1:, :]
        arr[0] = prev * 0.5 + last * 0.5
        arr.advance(L)
        return h + self.wo(att) + arr[0] * 0.1


def _wrap_toy_lm(lm):
    class Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner
            self.lm_head = inner.head
            self.args = inner.args

        def make_cache(self):
            return self.model.make_cache()

        def __call__(self, x, cache=None):
            return self.lm_head(self.model(x, cache))

    w = Wrapper(lm)
    mx.eval(w.parameters())
    return w


def test_chunk_interleaved_prefill_matches_sequential_and_supports_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALS_INTERLEAVE_CHUNK", "64")
    monkeypatch.setenv("LOCALS_INTERLEAVE_DECODE_STEPS", "2")
    monkeypatch.setenv("LOCALS_SPLIT_KV", "0")

    mx.random.seed(17)
    lm = _ToyNonMixLM()
    wrapped = _wrap_toy_lm(lm)
    tok = SimpleNamespace(eos_token_ids=[63], decode=lambda ids: " ".join(map(str, ids)))

    class Free(Controller):
        eos_ids = [63]

    p_a = [int(x) for x in mx.random.randint(1, 60, (16,), key=mx.random.key(1)).tolist()]
    p_b = [int(x) for x in mx.random.randint(1, 60, (260,), key=mx.random.key(2)).tolist()]

    # Sequential reference
    ref_eng = HybridBatchEngine(wrapped, tok, n_slots=4)
    ra_ref = Request(list(p_a), Free(), 14)
    rb_ref = Request(list(p_b), Free(), 8)
    for req in (ra_ref, rb_ref):
        q = [req]
        ref_eng.serve(lambda block, q=q: [q.pop(0)] if q else [], temp=0.0)

    # Interleaved concurrent run: A arrives first and starts decoding; B arrives on step 1 with long prompt
    eng = HybridBatchEngine(wrapped, tok, n_slots=4)
    eng.disk = DiskPromptCache(tmp_path / "disk")
    lru = chain_cache(16, 1 << 24)
    ra = Request(list(p_a), Free(), 14)
    rb = Request(list(p_b), Free(), 8)
    rb.checkpoints = [(64, "system"), (128, "user")]
    calls = [0]

    def src(block):
        calls[0] += 1
        if calls[0] == 1:
            return [ra]
        if calls[0] == 2:
            return [rb]
        return []

    eng.serve(src, temp=0.0, lru=lru, lru_key="m")
    assert eng.counters.get("interleaved_chunks", 0) >= 3
    assert ra.out == ra_ref.out
    assert rb.out == rb_ref.out
    assert eng.disk.longest(p_b) >= 64
    assert lru.fetch_nearest_cache("m", p_b[:130])[1] == p_b[128:130]

    # Cancel B mid-filling
    ra2 = Request(list(p_a), Free(), 20)
    rb2 = Request(list(p_b), Free(), 8)
    c2 = [0]

    def src2(block):
        c2[0] += 1
        if c2[0] == 1:
            return [ra2]
        if c2[0] == 2:
            return [rb2]
        if c2[0] == 4:
            rb2.cancel = True
        return []

    eng2 = HybridBatchEngine(wrapped, tok, n_slots=4)
    eng2.serve(src2, temp=0.0, lru=chain_cache(16, 1 << 24), lru_key="m")
    assert rb2.finish == "cancelled" and ra2.out == Request(list(p_a), Free(), 20).out or len(ra2.out) == 20


# ---------------------------------------------------------------------------
# 5. SplitKVCache, SplitIndexerCache, SharedBatchSplitKVCache & HybridBatchEngine
# ---------------------------------------------------------------------------


def test_split_kv_cache_zero_cow_trim_slice_and_roundtrip(tmp_path):
    kv = KVCache()
    k = mx.random.normal((1, 2, 32, 8), key=mx.random.key(31))
    v = mx.random.normal((1, 2, 32, 8), key=mx.random.key(32))
    kv.update_and_fetch(k, v)
    mx.eval(kv.state)

    sk = SplitKVCache.from_kv_cache(kv, prefix_len=24)
    assert sk.prefix_len == 24 and sk.offset == 32 and sk._tail_len == 8
    orig_pk = mx.array(sk.prefix.keys)

    # deepcopy shares FrozenPrefix with zero copy
    sk_clone = copy.deepcopy(sk)
    assert sk_clone.prefix is sk.prefix
    assert deduplicated_cache_nbytes([[sk], [sk_clone]]) == sk.prefix_nbytes + sk.tail_nbytes + sk_clone.tail_nbytes

    # Mutating sk_clone only writes tail, leaving sk.prefix immutable
    k_new = mx.random.normal((1, 2, 3, 8), key=mx.random.key(33))
    v_new = mx.random.normal((1, 2, 3, 8), key=mx.random.key(34))
    out_k, out_v = sk_clone.update_and_fetch(k_new, v_new)
    assert sk_clone.offset == 35
    assert bool(mx.array_equal(sk.prefix.keys, orig_pk))
    assert bool(mx.array_equal(out_k, mx.concatenate([k, k_new], axis=2)))
    assert bool(mx.array_equal(out_v, mx.concatenate([v, v_new], axis=2)))

    # trim across tail and prefix boundary
    assert sk_clone.trim(5) == 5 and sk_clone.offset == 30 and sk_clone.prefix is sk.prefix
    assert sk_clone.trim(10) == 10 and sk_clone.offset == 20 and sk_clone.prefix_len == 20
    assert bool(mx.array_equal(sk_clone.to_concat()[0], k[..., :20, :]))

    # slice_prefix shares FrozenPrefix when n >= P
    sl = sk.slice_prefix(28)
    assert sl.prefix is sk.prefix and sl.offset == 28

    # Disk roundtrip via save_prompt_cache / load_prompt_cache
    p = tmp_path / "split.safetensors"
    save_prompt_cache(str(p), [sk])
    loaded = load_prompt_cache(str(p))
    assert isinstance(loaded[0], SplitKVCache) and loaded[0].offset == 32
    assert bool(mx.array_equal(loaded[0].to_concat()[0], k))


def test_split_indexer_cache_p_mod_4_seam_and_ram_savings(tmp_path):
    for P in (15, 16, 17, 19):
        kv = KVCache()
        raw = mx.random.normal((1, 1, P, 16), key=mx.random.key(P))
        gvals = mx.zeros((1, 1, P, 16))
        for g in range(P // 4):
            gvals[..., g * 4 + 3, :] = mx.random.normal((1, 1, 16), key=mx.random.key(100 + g))
        kv.update_and_fetch(raw, gvals)
        mx.eval(kv.state)

        ix = SplitIndexerCache.from_kv_cache(kv, prefix_len=P, ratio=4)
        assert ix.prefix_gvals.shape == (1, 1, P // 4, 16)
        assert ix.prefix_raw_tail.shape == (1, 1, P % 4, 16)
        # Compacted prefix is strictly smaller than unsplit 2 * P * 16 * 4 bytes
        assert ix.prefix_nbytes < (2 * P * 16 * 4) // 4 + 64

        cat_k, cat_v = ix.to_concat()
        assert bool(mx.array_equal(cat_v, gvals))
        if P % 4 > 0:
            assert bool(mx.array_equal(cat_k[..., (P // 4) * 4 : P, :], raw[..., (P // 4) * 4 : P, :]))

        p = tmp_path / f"ix_{P}.safetensors"
        save_prompt_cache(str(p), [ix])
        loaded = load_prompt_cache(str(p))
        assert isinstance(loaded[0], SplitIndexerCache) and loaded[0].offset == P
        assert bool(mx.array_equal(loaded[0].to_concat()[1], gvals))


def test_shared_batch_split_kv_and_chain_cache_dedup_and_e2e(monkeypatch):
    P = 32
    pk = mx.random.normal((1, 2, P, 8), key=mx.random.key(51))
    pv = mx.random.normal((1, 2, P, 8), key=mx.random.key(52))
    mx.eval(pk, pv)
    pref = FrozenPrefix(pk, pv, P)

    s1 = SplitKVCache(prefix=pref)
    s2 = SplitKVCache(prefix=pref)
    k1 = mx.random.normal((1, 2, 5, 8), key=mx.random.key(53))
    v1 = mx.random.normal((1, 2, 5, 8), key=mx.random.key(54))
    k2 = mx.random.normal((1, 2, 2, 8), key=mx.random.key(55))
    v2 = mx.random.normal((1, 2, 2, 8), key=mx.random.key(56))
    s1.update_and_fetch(k1, v1)
    s2.update_and_fetch(k2, v2)

    batch = SplitKVCache.merge([s1, s2])
    assert isinstance(batch, SharedBatchSplitKVCache)
    assert batch.prefix is pref
    # Prefix billed ONCE, not 2x!
    assert batch.nbytes == pref.nbytes + batch.tail_nbytes
    assert batch._host_pads[1] == [0, 3]

    # Extend & filter & extract preserve shared FrozenPrefix
    s3 = SplitKVCache(prefix=pref)
    s3.update_and_fetch(k2, v2)
    b3 = SharedBatchSplitKVCache.from_single(s3)
    batch.extend(b3)
    assert batch.prefix is pref and int(batch.left_padding.shape[0]) == 3

    batch.filter(mx.array([0, 2]))
    assert batch.prefix is pref and int(batch.left_padding.shape[0]) == 2
    ex0 = batch.extract(0)
    assert isinstance(ex0, SplitKVCache) and ex0.prefix is pref
    assert bool(mx.array_equal(ex0.to_concat()[0], mx.concatenate([pk, k1], axis=2)))

    # ChainCache deduplicates FrozenPrefix across multiple entries
    lru = chain_cache(max_size=16, max_bytes=1 << 30, compress_states=False)
    lru.insert_cache("m", list(range(P)), [SplitKVCache(prefix=pref), ArraysCache(1)], cache_type="system")
    n1 = lru.nbytes
    s1_copy = copy.deepcopy(s1)
    lru.insert_cache("m", list(range(P + 5)), [s1_copy, ArraysCache(1)], cache_type="user")
    assert lru.nbytes == n1 + s1_copy.tail_nbytes  # prefix NOT double-billed!

    # Kill-switch LOCALS_SPLIT_KV=0 disables promotion
    monkeypatch.setenv("LOCALS_SPLIT_KV", "0")
    assert not split_kv_enabled()
    plain = KVCache()
    plain.update_and_fetch(pk, pv)
    assert promote_prompt_cache([plain], min_len=8)[0] is plain

    # E2E HybridBatchEngine parity: SplitKVCache vs LOCALS_SPLIT_KV=0 bit-exact on multi-turn + multi-agent
    monkeypatch.setenv("LOCALS_SPLIT_KV", "1")
    monkeypatch.setenv("LOCALS_SPLIT_MIN_SINGLE", "16")
    monkeypatch.setenv("LOCALS_SPLIT_MIN_SHARED", "16")
    assert split_threshold(1) == 16 and split_threshold(2) == 16

    mx.random.seed(9)
    lm = _ToyNonMixLM()
    wrapped = _wrap_toy_lm(lm)
    tok = SimpleNamespace(eos_token_ids=[63], decode=lambda ids: " ".join(map(str, ids)))

    class Free(Controller):
        eos_ids = [63]

    sys_p = [int(x) for x in mx.random.randint(1, 60, (24,), key=mx.random.key(61)).tolist()]
    u1 = sys_p + [5, 6, 7, 8]
    u2 = sys_p + [9, 10, 11, 12]

    def run_two(split_flag: str):
        monkeypatch.setenv("LOCALS_SPLIT_KV", split_flag)
        eng = HybridBatchEngine(wrapped, tok, n_slots=4, min_share=8)
        cache_lru = chain_cache(16, 1 << 24)
        r1 = Request(list(u1), Free(), 6)
        r1.checkpoints = [(24, "system")]
        r2 = Request(list(u2), Free(), 6)
        q1 = [r1]
        eng.serve(lambda b: [q1.pop(0)] if q1 else [], temp=0.0, lru=cache_lru, lru_key="m")
        q2 = [r2]
        eng.serve(lambda b: [q2.pop(0)] if q2 else [], temp=0.0, lru=cache_lru, lru_key="m")
        return r1.out, r2.out, r2.cached_tokens, cache_lru

    o1_s, o2_s, c2_s, lru_s = run_two("1")
    o1_p, o2_p, c2_p, _ = run_two("0")
    assert o1_s == o1_p and o2_s == o2_p and c2_s == 24 and c2_p == 24
    sys_entry = lru_s._trie.get("m", sys_p).prompt_cache
    assert isinstance(sys_entry[0], SplitKVCache) and sys_entry[0].prefix_len == 24

    # Concurrent B=3 shared-prefix batch uses SharedBatchSplitKVCache & matches LOCALS_SPLIT_KV=0
    def run_concurrent(split_flag: str):
        monkeypatch.setenv("LOCALS_SPLIT_KV", split_flag)
        eng = HybridBatchEngine(wrapped, tok, n_slots=4, min_share=8)
        cache_lru = chain_cache(16, 1 << 24)
        p0 = list(sys_p) + [1, 2]
        reqs = [Request(list(p0) + [20 + i, 21 + i], Free(), 6) for i in range(3)]
        seen_batch_split = []
        orig_merge = hb._merge_layerwise

        def spy_merge(caches):
            res = orig_merge(caches)
            seen_batch_split.append(isinstance(res[0], SharedBatchSplitKVCache))
            return res

        monkeypatch.setattr(hb, "_merge_layerwise", spy_merge)
        q = list(reqs)
        eng.serve(lambda b: [q.pop(0) for _ in list(q)], temp=0.0, lru=cache_lru, lru_key="m")
        return [r.out for r in reqs], seen_batch_split

    outs_s, saw_split = run_concurrent("1")
    outs_p, saw_plain = run_concurrent("0")
    assert outs_s == outs_p
    assert any(saw_split) and not any(saw_plain)


def test_disk_cache_concurrent_enqueue_and_reads_have_no_dict_races(tmp_path):
    disk = DiskPromptCache(tmp_path / "race", max_gb=1.0)
    base = _kv_list(8, seed=3)
    for i in range(40):
        disk.enqueue_save([i, i + 1, i + 2], base, kind="user")
        _ = disk.longest([i, i + 1, i + 2, 99])
    assert disk.flush(timeout=5.0)
    disk.close(timeout=5.0)
    assert disk.stats()["written"] >= 1


def test_write_safetensors_cpu_roundtrip_all_dtypes_and_metadata(tmp_path):
    import numpy as np

    arrays = {
        "bf16": mx.array([1.5, -2.25, 0.0], dtype=mx.bfloat16),
        "f16": mx.array([[1.0, 2.0]], dtype=mx.float16),
        "f32": mx.array([3.14, -1.0], dtype=mx.float32),
        "i32": mx.array([1, -2, 3], dtype=mx.int32),
        "u32": mx.array([1, 2], dtype=mx.uint32),
        "u8": mx.array([0, 255], dtype=mx.uint8),
        "bool": mx.array([True, False, True], dtype=mx.bool_),
        "scalar": mx.array(42, dtype=mx.int32),
        "empty": mx.array([], dtype=mx.float32),
    }
    mx.eval(list(arrays.values()))
    meta = {"format": "mlx", "codec": "int8_g32_v1:0.1"}

    cpu_tensors = hb._mlx_dict_to_cpu_tensors(arrays)
    assert len(cpu_tensors) == len(arrays)
    assert all(isinstance(arr, np.ndarray) and not isinstance(arr, mx.array) for _, _, _, arr in cpu_tensors)

    out_path = tmp_path / "cpu_roundtrip.safetensors"
    hb._write_safetensors_cpu(out_path, cpu_tensors, meta)

    loaded, loaded_meta = mx.load(str(out_path), return_metadata=True)
    assert loaded_meta == meta
    for key, expected in arrays.items():
        got = loaded[key]
        assert got.dtype == expected.dtype, key
        assert got.shape == expected.shape, key
        assert bool(mx.array_equal(got, expected)), key


def test_disk_cache_concurrent_gpu_matmul_and_writer_thread(tmp_path, monkeypatch):
    import numpy as np

    disk = DiskPromptCache(tmp_path / "concurrent", max_gb=1.0)
    ring_items_ok = []
    orig_write = disk._write_job

    def spy_write(job):
        _, _, cache_data, _, _, _ = job
        ring_items_ok.append(
            isinstance(cache_data, list)
            and all(isinstance(t, tuple) and len(t) == 4 and isinstance(t[3], np.ndarray) for t in cache_data)
        )
        orig_write(job)

    monkeypatch.setattr(disk, "_write_job", spy_write)

    saved = []
    a = mx.random.normal((128, 128), key=mx.random.key(1)).astype(mx.bfloat16)
    b = mx.random.normal((128, 128), key=mx.random.key(2)).astype(mx.bfloat16)
    mx.eval(a, b)

    for round_idx in range(3):
        for j in range(2):
            kv = KVCache()
            k = mx.random.normal((1, 2, 16, 8), key=mx.random.key(100 + round_idx * 10 + j)).astype(mx.bfloat16)
            v = mx.random.normal((1, 2, 16, 8), key=mx.random.key(200 + round_idx * 10 + j)).astype(mx.bfloat16)
            kv.update_and_fetch(k, v)
            arr = ArraysCache(1)
            arr[0] = mx.random.normal((1, 8), key=mx.random.key(300 + round_idx * 10 + j)).astype(mx.float32)
            mx.eval(kv.state, arr.state)
            toks = [1000 + round_idx * 10 + j, 2000 + round_idx, 3000 + j]
            if disk.enqueue_save(toks, [kv, arr], kind="user"):
                saved.append((toks, mx.array(k), mx.array(v), mx.array(arr[0])))
        for step_idx in range(25):
            c = a @ b
            d = (c @ a) + mx.array(step_idx, dtype=mx.bfloat16)
            mx.eval(c, d)
        assert disk.flush(timeout=10.0) is True

    assert disk.flush(timeout=10.0) is True
    disk.close(timeout=5.0)

    assert len(saved) >= 2
    assert ring_items_ok and all(ring_items_ok)
    assert disk.stats()["written"] == len(saved)

    for toks, exp_k, exp_v, exp_a in saved:
        res = disk.load(toks + [9999])
        assert res is not None
        loaded_cache, n = res
        assert n == len(toks)
        assert bool(mx.array_equal(loaded_cache[0].keys[..., :16, :], exp_k))
        assert bool(mx.array_equal(loaded_cache[0].values[..., :16, :], exp_v))
        assert bool(mx.array_equal(loaded_cache[1][0], exp_a))


def test_service_clamps_memory_limit_and_autosizes_disk_and_ram(tmp_path, monkeypatch):
    from locals import service as svc_mod
    from locals import runtime as rt_mod

    monkeypatch.delenv("LOCALS_DISK_CACHE_GB", raising=False)
    monkeypatch.setenv("LOCALS_DISK_CACHE", "1")
    monkeypatch.setenv("LOCALS_DISK_CACHE_DIR", str(tmp_path / "disk"))
    monkeypatch.setenv("LOCALS_TUNE", "off")

    lm = _ToyNonMixLM()
    wrapped = _wrap_toy_lm(lm)
    fake_tok = SimpleNamespace(
        eos_token_ids=[63],
        decode=lambda ids: " ".join(map(str, ids)),
        _tokenizer=SimpleNamespace(eos_token_id=63, get_added_vocab=lambda: {}),
    )
    fake_rt = SimpleNamespace(
        model=wrapped,
        tokenizer=fake_tok,
        dtype=mx.bfloat16,
        vocab=SimpleNamespace(eos_ids=[63]),
    )
    monkeypatch.setattr(rt_mod.Runtime, "load", classmethod(lambda cls, *a, **k: fake_rt))
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": int(55.66 * 1e9)})
    monkeypatch.setattr(mx, "set_wired_limit", lambda *a, **k: None)
    monkeypatch.setattr(
        os_mem,
        "read_mem_snapshot",
        lambda gpu=None, **k: os_mem.MemSnapshot(
            phys_bytes=64 * GiB,
            gpu_limit_bytes=int(55.66 * 1e9),
            used_sys_bytes=36 * GiB,
            self_footprint_bytes=1 * GiB,
            other_used_bytes=35 * GiB,
            pressure_level=os_mem.PRESSURE_NORMAL,
            available_headroom_bytes=25 * GiB,
            effective_limit_bytes=25 * GiB,
        ),
    )

    svc = svc_mod.BatchService("locals", "fake/model", slots=4, temp=0.0)
    try:
        assert svc._eng.memory_limit < 26 * GiB
        assert svc._eng.disk is not None and 15 * GiB <= svc._eng.disk.max_bytes <= 21 * GiB
        assert svc.cache_bytes <= 16 * GiB
    finally:
        svc.close()
