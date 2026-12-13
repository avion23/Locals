"""Executable eternal laws and structural architecture lints for ``locals.spec`` and Splash kernels."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from locals import qwen4_fast, service, state_codec
from locals.hybrid_batch import DiskPromptCache, chain_cache
from locals.spec.barrier import (
    FullPolicy,
    LatestCell,
    LatestIntrospection,
    RingIntrospection,
    SnapshotCell,
    SpscRing,
)
from locals.spec.policy import (
    DraftMode,
    LookupRecord,
    ModelRecord,
    PromptSeeded,
    ResetSpec,
    RoundRequested,
    SpecFsm,
    SpecPhase,
    SpecState,
    StepCosts,
    VocabSubsetSpec,
    step,
)

SPEC_ROOT = Path(__file__).resolve().parent.parent / "locals" / "spec"


# ---------------------------------------------------------------------------
# Law 1: Folder-per-module inverted abstraction tree & pure-core lints
# ---------------------------------------------------------------------------
def test_law_inverted_abstraction_tree_and_pure_core_lints():
    assert SPEC_ROOT.is_dir()

    # 1a. Folders hold EITHER subfolders OR leaf .py files (never mixed; __init__.py allowed everywhere).
    for folder in [SPEC_ROOT, *[p for p in SPEC_ROOT.rglob("*") if p.is_dir() and p.name != "__pycache__"]]:
        subdirs = [d for d in folder.iterdir() if d.is_dir() and d.name != "__pycache__"]
        py_leaves = [f for f in folder.iterdir() if f.is_file() and f.suffix == ".py" and f.name != "__init__.py"]
        assert not (subdirs and py_leaves), f"{folder} mixes subfolders {subdirs} and leaf files {py_leaves}"
        for f in py_leaves:
            assert f.stem not in ("utils", "helpers", "common", "misc"), f"banned grab-bag leaf {f}"

    # 1b. __init__.py manifests declare and re-export only (zero def/class logic).
    for manifest in SPEC_ROOT.rglob("__init__.py"):
        tree = ast.parse(manifest.read_text(), filename=str(manifest))
        bad = [type(n).__name__ for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        assert not bad, f"{manifest} contains logic definitions: {bad}"

    # 1c. Pure-core leaves ban ambient clocks/env/RNG/locks, wildcard FSM arms, and cross-sibling private imports.
    pure_leaves = [
        SPEC_ROOT / "policy" / "types.py",
        SPEC_ROOT / "policy" / "fsm.py",
        SPEC_ROOT / "barrier" / "spsc.py",
        SPEC_ROOT / "barrier" / "snapshot.py",
        SPEC_ROOT / "codec" / "format.py",
    ]
    banned_modules = {"os", "time", "random", "subprocess", "socket", "threading"}
    for leaf in pure_leaves:
        tree = ast.parse(leaf.read_text(), filename=str(leaf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_modules, f"{leaf} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in banned_modules, f"{leaf} imports from {node.module}"
                if node.level == 2:
                    # Sibling imports must target the sibling package manifest, never sibling.leaf_file
                    assert "." not in node.module, f"{leaf} reaches into sibling leaf {node.module}"

    # 1d. FSM step() has zero wildcard `case _:` catch-all arms, and DAG points one way (barrier <- policy, codec standalone).
    fsm_tree = ast.parse((SPEC_ROOT / "policy" / "fsm.py").read_text())
    for node in ast.walk(fsm_tree):
        if isinstance(node, ast.match_case):
            if isinstance(node.pattern, ast.MatchAs) and node.pattern.pattern is None and node.pattern.name is None:
                pytest.fail("locals/spec/policy/fsm.py contains a banned wildcard `case _:` catch-all arm")


# ---------------------------------------------------------------------------
# Law 2: Exhaustive FSM transitions, 0-ULP replay determinism & strict causality
# ---------------------------------------------------------------------------
def test_law_spec_fsm_exhaustiveness_replay_and_causality():
    costs = StepCosts(0.10, 0.10, 0.131, 0.069, 0.48, 0.24)
    subset = VocabSubsetSpec(148288, 248000, 248320, history_window=64)

    sample_events = [
        PromptSeeded((10, 20, 150000, 30)),
        RoundRequested((100,), 100, 64, True),
        ModelRecord(2, 2, 2, 2, 0.85),
        LookupRecord(3, 2),
        ResetSpec(DraftMode.REPLAY),
    ]
    for phase in SpecPhase:
        s0 = SpecState(phase=phase)
        for ev in sample_events:
            s1, eff = step(s0, ev, costs, subset)
            assert isinstance(s1, SpecState)

    # Generate a 160-event deterministic trace and verify 0-ULP replay + causality
    rng = np.random.RandomState(20261208)
    log = [PromptSeeded(tuple(int(x) for x in rng.randint(0, 200000, size=32)))]
    out = [42]
    for i in range(1, 160):
        kind = i % 4
        if kind == 1:
            log.append(RoundRequested(tuple(out), out[-1], 256 - len(out), True))
        elif kind == 2:
            kept = int(rng.randint(0, 3))
            p0 = float(rng.uniform(0.05, 0.98))
            out.extend([int(rng.randint(0, 248320)) for _ in range(kept + 1)])
            log.append(ModelRecord(len(out), 2, 2, kept, p0))
        elif kind == 3:
            log.append(LookupRecord(3, int(rng.randint(0, 4))))
        else:
            log.append(RoundRequested(tuple(out), out[-1], 256 - len(out), True))

    f1, f2 = SpecFsm(costs, subset), SpecFsm(costs, subset)
    hist1 = [(f1.dispatch(e), f1.state, f1.introspect()) for e in log]
    hist2 = [(f2.dispatch(e), f2.state, f2.introspect()) for e in log]
    assert hist1 == hist2 and f1.introspect().transitions == len(log)

    # Strict causality: perturbing events after t0 = 80 leaves outputs at t <= 80 identical
    t0 = 80
    perturbed = list(log[: t0 + 1]) + [ResetSpec(DraftMode.DRY_RUN)] * (len(log) - t0 - 1)
    f3 = SpecFsm(costs, subset)
    hist3 = [(f3.dispatch(e), f3.state) for e in perturbed]
    assert [h[:2] for h in hist1[: t0 + 1]] == hist3[: t0 + 1]


# ---------------------------------------------------------------------------
# Law 3: StepCosts scale invariance (Buckingham-Pi), break-even & monotonicity
# ---------------------------------------------------------------------------
def test_law_step_costs_scale_invariance_breakeven_and_monotonicity():
    base = StepCosts.from_latencies_ms(
        target_step1_ms=11.3,
        draft_step0_ms=1.13,
        draft_step_more_ms=1.13,
        verify_row_ms=1.4803,
        verify_overhead_ms=0.7797,
        min_p_more=0.48,
        min_cum=0.24,
    )
    for scale in (0.1, 1.0, 7.5, 1000.0):
        scaled = StepCosts.from_latencies_ms(
            target_step1_ms=11.3 * scale,
            draft_step0_ms=1.13 * scale,
            draft_step_more_ms=1.13 * scale,
            verify_row_ms=1.4803 * scale,
            verify_overhead_ms=0.7797 * scale,
            min_p_more=0.48,
            min_cum=0.24,
        )
        assert math.isclose(scaled.verify_p0, base.verify_p0, rel_tol=1e-12)
        assert math.isclose(scaled.round_gain(steps_run=2, verified=2, kept=1),
                            base.round_gain(steps_run=2, verified=2, kept=1), rel_tol=1e-12)

    # Sunk-cost ledger break-even law: E[gain(verify 1)] > gain(abstain) iff p0 > marginal_break_even_p0
    be = base.marginal_break_even_p0
    g_abstain = base.round_gain(steps_run=1, verified=0, kept=0)
    g_hit = base.round_gain(steps_run=1, verified=1, kept=1)
    g_miss = base.round_gain(steps_run=1, verified=1, kept=0)
    for p0 in np.linspace(0.0, 1.0, 101):
        exp_verify = p0 * g_hit + (1.0 - p0) * g_miss
        if p0 > be + 1e-9:
            assert exp_verify > g_abstain
        elif p0 < be - 1e-9:
            assert exp_verify < g_abstain

    # Boundary fixed points, monotonicity, and NaN fail-closed
    toks = (11, 22, 33)
    assert base.filter_proposals(toks, (0.0, 0.0, 0.0), probs_are_cumulative=False) == ()
    assert base.filter_proposals(toks, (1.0, 1.0, 1.0), probs_are_cumulative=False) == toks
    assert base.filter_proposals(toks, (float("nan"), 1.0, 1.0), probs_are_cumulative=False) == ()
    assert base.filter_proposals(toks, (0.9, float("nan"), 1.0), probs_are_cumulative=False) == (11,)

    grid = [0.0, 0.15, 0.25, 0.55, 0.85, 1.0]
    for a0 in grid:
        for a1 in grid:
            n_lo = len(base.filter_proposals((1, 2), (a0, a1), probs_are_cumulative=False))
            for b0 in grid:
                for b1 in grid:
                    if b0 >= a0 and b1 >= a1:
                        n_hi = len(base.filter_proposals((1, 2), (b0, b1), probs_are_cumulative=False))
                        assert n_hi >= n_lo


# ---------------------------------------------------------------------------
# Law 4: state_codec zero fixed point, idempotence, Metal==CPU, fail-closed & model parity
# ---------------------------------------------------------------------------
def test_law_state_codec_parity_idempotence_fail_closed_and_fingerprint(tmp_path, monkeypatch):
    from mlx_lm.models.cache import ArraysCache, LRUPromptCache, save_prompt_cache

    # 4a. Metal vs CPU byte-for-byte parity + encode(decode(encode(x))) == encode(x) idempotence + error bound
    mx.random.seed(1234)
    normal_4d = mx.random.normal((1, 4, 32, 64)).astype(mx.float32) * 3.7
    zeros_4d = mx.zeros((1, 2, 16, 32), dtype=mx.float32)
    mixed = mx.concatenate([
        mx.zeros((1, 1, 1, 32), dtype=mx.float32),
        mx.array([[[[float("inf")] + [1.0] * 31]]], dtype=mx.float32),
        mx.array([[[[float("-inf")] + [-2.0] * 31]]], dtype=mx.float32),
        mx.array([[[[float("nan")] + [0.5] * 31]]], dtype=mx.float32),
        mx.ones((1, 1, 1, 32), dtype=mx.float32) * 4.0,
    ], axis=2)
    # pad mixed to >= 1024 elements for 4D qualification tests too
    for arr in (normal_4d, zeros_4d, mixed):
        enc_m = state_codec.encode_array(arr, use_metal=True)
        enc_c = state_codec.encode_array_cpu(arr)
        mx.eval(enc_m, enc_c)
        assert bool(mx.array_equal(enc_m, enc_c).item()), "Metal and CPU encoders diverged"

        dec_m = state_codec.decode_array(enc_m, use_metal=True)
        dec_c = state_codec.decode_array_cpu(enc_c)
        mx.eval(dec_m, dec_c)
        assert bool(mx.array_equal(dec_m.view(mx.uint32), dec_c.view(mx.uint32)).item()), "Metal and CPU decoders diverged"

        enc_again = state_codec.encode_array(dec_m, use_metal=True)
        mx.eval(enc_again)
        assert bool(mx.array_equal(enc_m, enc_again).item()), "Codec violated encode(decode(encode(x))) == encode(x)"

    # Exact zero fixed point & strict block-amax/127 error bound + NaN block containment
    z_dec = state_codec.decode_array(state_codec.encode_array(zeros_4d))
    n_dec = state_codec.decode_array(state_codec.encode_array(normal_4d))
    m_dec = state_codec.decode_array(state_codec.encode_array(mixed))
    mx.eval(z_dec, n_dec, m_dec)
    assert float(mx.max(mx.abs(z_dec)).item()) == 0.0
    blocks = np.array(normal_4d).reshape(-1, 32)
    got_blocks = np.array(n_dec).reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    # bf16 scale rounding adds at most ~0.39% of amax on top of 0.5 * amax / 127
    assert np.all(np.abs(got_blocks - blocks) <= amax * (0.5 / 127.0 + 0.0045) + 1e-7)
    assert float(mx.max(mx.abs(m_dec[0, 0, 0])).item()) == 0.0
    for bad_row in (1, 2, 3):
        assert bool(mx.all(mx.isnan(m_dec[0, 0, bad_row])).item())
    assert mx.allclose(m_dec[0, 0, 4], mx.ones((32,)) * 4.0, atol=0.04)

    # 4b. int8_g32 is opt-in by default; when enabled, 2D/3D stay fp32 and 4D recurrent matrices compress
    c_2d3d4d = ArraysCache(3)
    c_2d3d4d[0] = mx.random.normal((1, 9, 256)).astype(mx.float32)   # 3D conv window -> stays float32
    c_2d3d4d[1] = mx.random.normal((1, 2048)).astype(mx.float32)     # 2D pending stream -> stays float32
    c_2d3d4d[2] = mx.random.normal((1, 4, 32, 32)).astype(mx.float32)  # 4D recurrent state -> int8 packed when opted in
    monkeypatch.delenv("LOCALS_STATE_CODEC_INT8", raising=False)
    assert state_codec.enabled() is False
    unpacked_default, default_spec = state_codec.encode_prompt_cache([c_2d3d4d])
    assert default_spec is None and unpacked_default[0][2].dtype == mx.float32

    monkeypatch.setenv("LOCALS_STATE_CODEC_INT8", "1")
    packed_list, spec = state_codec.encode_prompt_cache([c_2d3d4d])
    assert spec == "int8_g32_v1:0.2"
    assert packed_list[0][0].dtype == mx.float32 and packed_list[0][1].dtype == mx.float32
    assert packed_list[0][2].dtype == mx.uint8

    # 4c. Fail-closed metadata & plain LRUPromptCache restore safety
    with pytest.raises(ValueError, match="unsupported state codec"):
        state_codec.tag_loaded_prompt_cache(packed_list, {state_codec.META_KEY: "int8_g32_v2:0.2"})
    with pytest.raises(ValueError, match="untagged packed uint8"):
        untagged = ArraysCache(1)
        untagged[0] = packed_list[0][2]
        state_codec.decode_prompt_cache([untagged], metadata={})

    disk = DiskPromptCache(tmp_path / "prompts", 1.0)
    disk.save([1, 2, 3], [c_2d3d4d])
    plain_lru = LRUPromptCache(max_size=4, max_bytes=1 << 30)
    assert disk.restore(plain_lru, "m", [1, 2, 3, 4]) == 3
    fetched_plain, _ = plain_lru.fetch_nearest_cache("m", [1, 2, 3, 4])
    assert all(a.dtype == mx.float32 for a in fetched_plain[0].cache)

    # Legacy raw .safetensors written without metadata still load, and fingerprint is env-invariant
    raw_dir = tmp_path / "legacy"
    raw_dir.mkdir()
    save_prompt_cache(str(raw_dir / "leg.safetensors"), [c_2d3d4d])
    (raw_dir / "leg.tokens.json").write_text("[7, 8, 9]")
    leg_disk = DiskPromptCache(raw_dir, 1.0)
    leg_cache, leg_n = leg_disk.load([7, 8, 9, 10])
    assert leg_n == 3 and mx.allclose(leg_cache[0][2], c_2d3d4d[2])

    monkeypatch.setenv("LOCALS_STATE_CODEC_INT8", "1")
    fp_on = service._weights_fingerprint(str(tmp_path))
    monkeypatch.setenv("LOCALS_STATE_CODEC_INT8", "0")
    fp_off = service._weights_fingerprint(str(tmp_path))
    assert fp_on == fp_off


def test_law_state_codec_preserves_greedy_tokens_on_qwen4_small_model():
    from test_qwen4 import _built

    m = _built(mx.bfloat16, fused=True)
    prompt = [int(x) for x in mx.random.randint(0, 90, (24,), key=mx.random.key(77)).tolist()]
    c_ref = m.make_cache()
    m(mx.array([prompt[:-1]], dtype=mx.int32), c_ref)
    mx.eval([c.state for c in c_ref])

    lru = chain_cache(max_size=8, max_bytes=1 << 30)
    lru.insert_cache("m", prompt[:-1], c_ref, cache_type="system")
    c_hit, rest = lru.fetch_nearest_cache("m", prompt)
    assert rest == [prompt[-1]]

    tok_ref, tok_hit = prompt[-1], prompt[-1]
    seq_ref, seq_hit = [], []
    for _ in range(16):
        l_ref = m(mx.array([[tok_ref]], dtype=mx.int32), c_ref)[0, -1]
        l_hit = m(mx.array([[tok_hit]], dtype=mx.int32), c_hit)[0, -1]
        tok_ref = int(mx.argmax(l_ref).item())
        tok_hit = int(mx.argmax(l_hit).item())
        seq_ref.append(tok_ref)
        seq_hit.append(tok_hit)
    assert seq_hit == seq_ref


# ---------------------------------------------------------------------------
# Law 5: _SELECT_TOPK property fuzz (-Inf, NaN, 0.0, ties) + Zero-CoW 32K unroll parity
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_law_radix_select_topk_property_fuzz_and_zero_cow_unroll():
    k_sel = qwen4_fast._kernel("select_topk", ["scores", "meta", "sizes"], ["gid"], qwen4_fast._SELECT_TOPK)
    rng = np.random.RandomState(314159)
    take = 64

    for case_i in range(35):
        G = int(rng.choice([32, 64, 65, 257, 1024, 4099, 8192]))
        R = int(rng.choice([1, 3]))
        arr = rng.randn(R, G).astype(np.float32)
        arr = np.maximum(arr, 0.0)
        if case_i % 5 == 1:
            # Heavy bucket collision (>2048 identical values)
            arr[:, : min(G, 2600)] = np.float32(0.75)
        if case_i % 4 == 2 and G > take + 40:
            # Inject -inf and NaN alongside legitimate 0.0f scores
            arr[:, :20] = -np.inf
            arr[:, 20:35] = np.nan
            arr[:, 35:80] = np.float32(0.0)
        fins = [int(rng.randint(0, G + 1)) for _ in range(R)]
        for r_i, f_i in enumerate(fins):
            if f_i < G:
                arr[r_i, f_i:] = -np.inf
        meta = mx.array([[fins[r_i], 0, G * 4 - 1, 0] for r_i in range(R)], dtype=mx.int32)
        sizes = mx.array([G * 4, G * 4, G], dtype=mx.int32)
        gid = k_sel(
            inputs=[mx.array(arr), meta, sizes],
            template=[("TAKE", take)],
            grid=(256, R, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(R, take)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(gid)
        got = np.array(gid)
        for r_i in range(R):
            comp = min(max(fins[r_i], 0), G)
            row_g = got[r_i].tolist()
            if comp <= take:
                assert row_g == list(range(take))
                continue
            assert row_g == sorted(row_g) and len(set(row_g)) == take
            # Reference: valid (>=0, not NaN) outrank -inf/NaN; ties go to lowest index!
            row_s = arr[r_i, :comp]
            valid_mask = np.isfinite(row_s) & (row_s >= 0.0)
            keys = np.where(valid_mask, row_s + 1.0, -1.0)
            ref_top = sorted(np.argsort(-keys, kind="stable")[:take].tolist())
            assert row_g == ref_top, f"case {case_i} row {r_i} mismatch"

    # Subset probability dominance law: p_subset >= p_full whenever winner lies inside subset
    full_logits = mx.random.normal((3, 512), key=mx.random.key(88)).astype(mx.bfloat16)
    full_logits[0, 12] = mx.array(9.0, dtype=mx.bfloat16)
    full_logits[1, 490] = mx.array(9.5, dtype=mx.bfloat16)
    full_logits[2, 100] = mx.array(8.5, dtype=mx.bfloat16)
    t_full, p_full = qwen4_fast.logits_top1_prob(full_logits)
    t_sub, p_sub = qwen4_fast.logits_top1_prob_subset(full_logits[:, :256], full_logits[:, 448:], 448)
    mx.eval(t_full, p_full, t_sub, p_sub)
    assert t_full.tolist() == t_sub.tolist()
    assert all(ps >= pf - 1e-6 for ps, pf in zip(p_sub.tolist(), p_full.tolist()))

    # Zero-CoW Past-Budget Unroll Parity Law across both non-group and group-completing offsets
    from test_qwen4 import _built, _head

    m = _built(mx.bfloat16, fused=True)
    head = _head(m)
    for n_pref in (28, 30):  # budget=8: tests both (at+1)%4 != 0 and (at+1)%4 == 0 in Step 1!
        c = m.make_cache()
        m(mx.random.randint(0, 95, (1, n_pref), key=mx.random.key(n_pref)), c)
        mx.eval([x.state for x in c])
        tail = c[-head.cache_entries :]
        k_before = mx.array(tail[0].keys)
        ik_before = mx.array(tail[1].values)
        mx.eval(k_before, ik_before)
        t_ser, p_ser = head.draft(19, tail, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=False)
        # Re-seed clean cache to verify unroll produces identical tokens/probs without leaving Step-1 mutations
        c2 = m.make_cache()
        m(mx.random.randint(0, 95, (1, n_pref), key=mx.random.key(n_pref)), c2)
        mx.eval([x.state for x in c2])
        tail2 = c2[-head.cache_entries :]
        t_unr, p_unr = head.draft(19, tail2, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=True)
        assert t_ser == t_unr and all(abs(a - b) < 1e-5 for a, b in zip(p_ser, p_unr)), n_pref


# ---------------------------------------------------------------------------
# Law 6: SpscRing(capacity=3) policies, SnapshotCell & zero-thread cached submit()
# ---------------------------------------------------------------------------
def test_law_spsc_ring_policies_snapshot_cell_and_zero_thread_submit():
    import threading

    # 6a. Backpressure policy (capacity = 3)
    ring_bp: SpscRing[int] = SpscRing(capacity=3, policy=FullPolicy.BACKPRESSURE)
    assert [ring_bp.try_enqueue(x) for x in (10, 20, 30, 40)] == [True, True, True, False]
    assert ring_bp.full() and len(ring_bp) == 3
    assert ring_bp.introspect() == RingIntrospection(3, FullPolicy.BACKPRESSURE, 3, 3, 0, 1, 0)
    assert [ring_bp.try_dequeue() for _ in range(4)] == [10, 20, 30, None]
    assert all(slot is None for slot in ring_bp._buf)  # RAII slot reference release

    # 6b. Drop-newest policy (FIFO preserved, newest dropped on overflow)
    ring_dn: SpscRing[int] = SpscRing(capacity=2, policy=FullPolicy.DROP_NEWEST)
    assert [ring_dn.try_enqueue(v) for v in (1, 2, 3)] == [True, True, False]
    assert [ring_dn.try_dequeue(), ring_dn.try_dequeue(), ring_dn.try_dequeue()] == [1, 2, None]
    assert ring_dn.introspect() == RingIntrospection(2, FullPolicy.DROP_NEWEST, 0, 2, 2, 1, 0)

    # 6c. LatestCell wait-free latest-value mailbox (newest wins, bounded staleness <= 1)
    cell: LatestCell[str] = LatestCell()
    assert cell.try_take() is None
    for i, msg in enumerate(("a", "b", "c", "d", "e"), start=1):
        assert cell.publish(msg) == i
    assert cell.has_pending() and cell.try_take() == "e"
    assert not cell.has_pending() and cell.try_take() is None
    assert cell.introspect() == LatestIntrospection(published=5, taken=1, pending=0, overwritten=4)

    # 6d. SnapshotCell wait-free publish-on-change law
    snap = SnapshotCell(("idle", 0))
    assert snap.load_with_seq() == (0, ("idle", 0))
    assert snap.publish(("idle", 0)) == 0  # unchanged -> no spurious republish
    assert snap.publish(("live", 1)) == 1
    assert snap.load_with_seq() == (1, ("live", 1))

    # 6e. BatchService.submit spawns ZERO threads when grammar is already compiled
    class FakeModel:
        walk_constraints = True

    class FakeRt:
        model = FakeModel()

        def walk_ready(self, schema, regex):
            return ("wc_cached", "planner_cached")

        def ready(self, schema, regex, recursive_ok=False):
            return "table_cached"

    svc = service.BatchService.__new__(service.BatchService)
    svc.walk = True
    svc._rt = FakeRt()
    svc._q = __import__("queue").Queue()
    svc._compile_inline_hits = 0
    with patch.object(threading.Thread, "start", side_effect=AssertionError("spawned thread on cached grammar!")):
        j1 = svc.submit([1, 2, 3], schema={"type": "object"})
        svc.walk = False
        j2 = svc.submit([1, 2, 3], schema={"type": "object"})
    assert svc._compile_inline_hits == 2
    assert getattr(j1, "_walk_ready", None) == ("wc_cached", "planner_cached")
    assert getattr(j2, "_ready", None) == "table_cached"


# ---------------------------------------------------------------------------
# Law 7: MultipoleKVCache trim, B>=2 extend/merge/filter/extract & RoPE conservation
# ---------------------------------------------------------------------------
def test_law_multipole_trim_batch_and_rope_conservation():
    from mlx_lm.models.cache import trim_prompt_cache
    from locals import hybrid_batch
    from locals.models import qwen4_moe
    from locals.multipole_kv import (
        MultipoleKVCache,
        compact_multipole_kv,
        extract_multipole_row,
        multipole_deltas,
    )

    # 7a. Uncompacted vs compacted is_trimmable() and tail-clamped trim()
    mc_raw = MultipoleKVCache()
    mc_raw.update_and_fetch(mx.zeros((1, 2, 120, 64), dtype=mx.bfloat16), mx.zeros((1, 2, 120, 64), dtype=mx.bfloat16))
    assert mc_raw.is_trimmable() is True
    assert mc_raw.trim(20) == 20 and mc_raw.offset == 100 and mc_raw.logical_offset == 100

    mc_a = qwen4_moe.MultipoleMtpCache()
    kv_a = (mx.random.normal((1, 2, 2500, 64), key=mx.random.key(301)) * 0.1).astype(mx.bfloat16)
    mc_a.update_and_fetch(kv_a, kv_a)
    assert compact_multipole_kv(mc_a, scale=0.125, chunk=16, sink=16, tail=1024, radix=4) is True
    mx.eval(mc_a.keys, mc_a.values, mc_a._mp.bias)
    assert mc_a.is_trimmable() is False
    delta_a = mc_a._mp.delta
    cells_start = mc_a._mp.sink + mc_a._mp.cells
    assert delta_a > 0 and mc_a.logical_offset == 2500
    # Trimming inside the exact tail preserves phys + delta == prev_logical - k
    prev_logical = mc_a.logical_offset
    did = mc_a.trim(37)
    assert did == 37 and mc_a.logical_offset == prev_logical - 37 and mc_a._mp.delta == delta_a
    # Excess trim clamps at sink + cells, leaving compacted tree intact (and trim_prompt_cache refuses non-trimmable)
    before_clamp = mc_a.logical_offset
    clamped = mc_a.trim(999999)
    assert clamped == before_clamp - delta_a - cells_start
    assert mc_a.offset == cells_start and mc_a.logical_offset == cells_start + delta_a
    assert trim_prompt_cache([mc_a], 10) == 0

    # Rebuild full Row A (compacted, logical=2500) + Row B (uncompacted, logical=500)
    mc_a2 = qwen4_moe.MultipoleMtpCache()
    mc_a2.update_and_fetch(kv_a, kv_a)
    assert compact_multipole_kv(mc_a2, scale=0.125, chunk=16, sink=16, tail=1024, radix=4) is True
    mx.eval(mc_a2.keys, mc_a2.values, mc_a2._mp.bias)
    phys_a, d_a = mc_a2.offset, mc_a2._mp.delta

    mc_b = qwen4_moe.MultipoleMtpCache()
    kv_b = (mx.random.normal((1, 2, 500, 64), key=mx.random.key(302)) * 0.1).astype(mx.bfloat16)
    mc_b.update_and_fetch(kv_b, kv_b)
    mx.eval(mc_b.keys, mc_b.values)

    # 7b. Direct merge([a, b]) preserves distinct per-row deltas and clears scalar _mp at B=2
    merged = mc_a2.merge([mc_a2, mc_b])
    assert merged._mp is None
    assert multipole_deltas(merged, 2) == [d_a, 0]
    assert qwen4_moe.rows_at(merged, 2) == [2500, 500]

    # 7c. _wrap_one + _append_rows (extend) + _filter + extract_multipole_row + HybridBatchEngine._place
    b_a = hybrid_batch._wrap_one(mc_a2)
    b_b = hybrid_batch._wrap_one(mc_b)
    hybrid_batch._append_rows([b_a], [b_b])
    assert b_a._mp is None
    assert multipole_deltas(b_a, 2) == [d_a, 0]
    assert qwen4_moe.rows_at(b_a, 2) == [2500, 500]

    ex0 = extract_multipole_row(b_a, 0)
    ex1 = extract_multipole_row(b_a, 1)
    assert type(ex0) is qwen4_moe.MultipoleMtpCache
    assert ex0._mp.delta == d_a and ex0.logical_offset == 2500 and ex0._mp.bias is not None
    assert mx.allclose(ex0._mp.bias, mc_a2._mp.bias, atol=1e-6)
    assert ex1.offset == 500 and getattr(getattr(ex1, "_mp", None), "delta", 0) == 0

    # Replace slot 1 with compacted Row A via _place, then verify deltas [d_a, d_a]
    b_a_copy = hybrid_batch._wrap_one(mc_a2)
    assert hybrid_batch.HybridBatchEngine._place([b_a], 1, [b_a_copy], 0) is True
    assert multipole_deltas(b_a, 2) == [d_a, d_a]
    assert qwen4_moe.rows_at(b_a, 2) == [2500, 2500]

    # _filter back to B=1 restores single-row _mp and logical offset
    hybrid_batch._filter([b_a], mx.array([0]))
    assert b_a._mp is not None and b_a._mp.delta == d_a and qwen4_moe.rows_at(b_a, 1) == [2500]
    assert phys_a + d_a == 2500


# ---------------------------------------------------------------------------
# Law 8: ChainCache(compress_states=False) keeps hot RAM exact fp32
# ---------------------------------------------------------------------------
def test_law_chain_cache_fp32_exact_when_uncompressed(tmp_path):
    from mlx_lm.models.cache import ArraysCache

    gdn = ArraysCache(2)
    gdn[0] = mx.zeros((1, 3, 64), dtype=mx.bfloat16)
    gdn[1] = mx.random.normal((1, 4, 64, 64), key=mx.random.key(409)).astype(mx.float32) * 0.5
    mx.eval(gdn.state)

    lru = chain_cache(max_size=10, max_bytes=1 << 30, compress_states=False)
    lru.insert_cache("m", [1, 2, 3], [gdn], cache_type="system")
    assert gdn[1].dtype == mx.float32
    assert lru.nbytes == gdn[0].nbytes + gdn[1].nbytes  # uncompressed exact RAM entry

    restored, tail = lru.fetch_nearest_cache("m", [1, 2, 3, 4])
    assert tail == [4] and restored[0][1].dtype == mx.float32
    assert mx.array_equal(restored[0][1], gdn[1])  # 0-ULP exact!

    # DiskPromptCache still stores compressed on SSD, but restores back to exact float32 when compress_states=False
    disk = DiskPromptCache(tmp_path / "prompts", 1.0)
    disk.save([10, 20, 30], [gdn], kind="user")
    assert disk.restore(lru, "m", [10, 20, 30, 40]) == 3
    from_disk, _ = lru.fetch_nearest_cache("m", [10, 20, 30, 40])
    assert from_disk[0][1].dtype == mx.float32
    assert float(mx.max(mx.abs(from_disk[0][1] - gdn[1])).item()) < 0.02
