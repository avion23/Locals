"""Regression tests for P1/P2 spec, codec, barrier, policy, draft, and engine fixes."""

from __future__ import annotations

import math
import sys
import threading
import tomllib
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from locals import multipole_kv, qwen4_draft, state_codec
from locals.engine import (
    NEG_INF,
    ConstraintExhausted,
    Controller,
    Engine,
    SpecKVCache,
    _filtered,
    rewind,
    sample_each,
    sample_logits,
    sample_rows,
    verify_draft_logits,
)
from locals.models.qwen4_moe import MultipoleMtpCache
from locals.multipole_kv import compact_multipole_kv
from locals.spec.barrier import (
    FullPolicy,
    LatestCell,
    LatestIntrospection,
    RingIntrospection,
    SpscRing,
)
from locals.spec.policy import (
    LookupRecord,
    ModelRecord,
    PromptSeeded,
    RoundRequested,
    SpecFsm,
    SpecPhase,
    SpecState,
    StepCosts,
    step,
)


# ---------------------------------------------------------------------------
# 1. state_codec opt-in default & arr.size == 0 guards
# ---------------------------------------------------------------------------
def test_state_codec_opt_in_default_and_empty_array_guards(monkeypatch):
    monkeypatch.delenv("LOCALS_STATE_CODEC_INT8", raising=False)
    assert state_codec.enabled() is False

    c = ArraysCache(2)
    c[0] = mx.zeros((1, 3, 64), dtype=mx.float32)
    c[1] = mx.random.normal((1, 4, 32, 32), key=mx.random.key(11)).astype(mx.float32)
    mx.eval(c.state)

    out_default, spec_default = state_codec.encode_prompt_cache([c])
    assert spec_default is None
    assert out_default[0][1].dtype == mx.float32

    out_explicit_off, spec_off = state_codec.encode_prompt_cache([c], compress_states=False)
    assert spec_off is None and out_explicit_off[0][1].dtype == mx.float32

    monkeypatch.setenv("LOCALS_STATE_CODEC_INT8", "1")
    assert state_codec.enabled() is True
    out_on, spec_on = state_codec.encode_prompt_cache([c])
    assert spec_on == "int8_g32_v1:0.1" and out_on[0][1].dtype == mx.uint8

    # compress_states=False overrides env opt-in; compress_states=True works when env unset
    out_override, spec_override = state_codec.encode_prompt_cache([c], compress_states=False)
    assert spec_override is None and out_override[0][1].dtype == mx.float32
    monkeypatch.setenv("LOCALS_STATE_CODEC_INT8", "0")
    out_forced, spec_forced = state_codec.encode_prompt_cache([c], compress_states=True)
    assert spec_forced == "int8_g32_v1:0.1" and out_forced[0][1].dtype == mx.uint8

    # arr.size == 0 guards on Metal & CPU paths
    for shape, exp_enc_shape in [((0, 32), (0, 1, 34)), ((1, 0, 32), (1, 0, 1, 34)), ((0, 0), (0, 0, 34))]:
        empty = mx.zeros(shape, dtype=mx.float32)
        em = state_codec.encode_array(empty, use_metal=True)
        ec = state_codec.encode_array_cpu(empty)
        mx.eval(em, ec)
        assert em.shape == exp_enc_shape and ec.shape == exp_enc_shape
        assert em.dtype == mx.uint8 and ec.dtype == mx.uint8
        assert state_codec.is_packed_state(em) is False

        dm = state_codec.decode_array(em, use_metal=True)
        dc = state_codec.decode_array_cpu(ec)
        mx.eval(dm, dc)
        assert dm.shape == shape and dc.shape == shape
        assert dm.dtype == mx.float32 and dc.dtype == mx.float32

    with pytest.raises(ValueError, match="ndim >= 1"):
        state_codec.encode_array(mx.array(1.0, dtype=mx.float32))


# ---------------------------------------------------------------------------
# 2. SpscRing safe policies & LatestCell wait-free SPSC concurrency
# ---------------------------------------------------------------------------
def test_spsc_safe_policies_and_latest_cell_concurrency():
    assert set(FullPolicy) == {FullPolicy.BACKPRESSURE, FullPolicy.DROP_NEWEST}

    ring: SpscRing[int] = SpscRing(capacity=2, policy=FullPolicy.DROP_NEWEST)
    assert [ring.try_enqueue(x) for x in (10, 20, 30)] == [True, True, False]
    assert [ring.try_dequeue(), ring.try_dequeue(), ring.try_dequeue()] == [10, 20, None]
    assert ring.introspect() == RingIntrospection(2, FullPolicy.DROP_NEWEST, 0, 2, 2, 1, 0)

    cell: LatestCell[int] = LatestCell()
    assert cell.try_take() is None and not cell.has_pending()
    n_items = 5000
    seen: list[int] = []
    errors: list[str] = []

    def producer():
        for i in range(1, n_items + 1):
            cell.publish(i)

    def consumer():
        last = 0
        while last < n_items:
            got = cell.try_take()
            if got is not None:
                if got <= last:
                    errors.append(f"non-monotonic take {got} <= {last}")
                last = got
                seen.append(got)

    tp = threading.Thread(target=producer)
    tc = threading.Thread(target=consumer)
    tc.start()
    tp.start()
    tp.join(timeout=5.0)
    tc.join(timeout=5.0)
    assert not tp.is_alive() and not tc.is_alive()
    assert not errors
    assert seen and seen[-1] == n_items
    assert cell.introspect() == LatestIntrospection(
        published=n_items,
        taken=len(seen),
        pending=0,
        overwritten=n_items - len(seen),
    )


# ---------------------------------------------------------------------------
# 3. StepCosts.filter_proposals & exhaustive SpecFsm transitions
# ---------------------------------------------------------------------------
def test_step_costs_filter_proposals_validation_and_sunk_cost_gate():
    costs = StepCosts(
        draft_step_0=0.10,
        draft_step_more=0.10,
        verify_row=0.15,
        verify_overhead=0.15,
        min_p_more=0.20,  # strictly below verify_p0 = 0.30
        min_cum=0.15,
    )
    assert math.isclose(costs.verify_p0, 0.30, rel_tol=1e-12)
    # Must use p0_gate = verify_p0 (0.30), not min(min_p_more, verify_p0) (0.20)
    assert costs.filter_proposals((42,), (0.25,), probs_are_cumulative=False) == ()
    assert costs.filter_proposals((42,), (0.35,), probs_are_cumulative=False) == (42,)

    # Equal-length validation
    with pytest.raises(ValueError, match="equal length"):
        costs.filter_proposals((1, 2), (0.9,), probs_are_cumulative=False)

    # Reject p <= 0, p > 1, +inf, -inf, NaN (fail closed)
    assert costs.filter_proposals((1, 2), (1.5, 0.9), probs_are_cumulative=False) == ()
    assert costs.filter_proposals((1, 2), (0.9, 1.2), probs_are_cumulative=False) == (1,)
    assert costs.filter_proposals((1, 2), (-0.1, 0.9), probs_are_cumulative=False) == ()
    assert costs.filter_proposals((1, 2), (float("inf"), 0.9), probs_are_cumulative=True) == ()

    # Enforce monotonic cumulative probabilities when probs_are_cumulative=True
    assert costs.filter_proposals((1, 2, 3), (0.6, 0.8, 0.5), probs_are_cumulative=True) == (1,)
    assert costs.filter_proposals((1, 2, 3), (0.6, 0.5, 0.4), probs_are_cumulative=True) == (1, 2, 3)


def test_spec_fsm_exhaustive_paused_model_record_and_lookup_gain():
    costs = StepCosts(0.10, 0.10, 0.131, 0.069, 0.48, 0.24)
    fsm = SpecFsm(costs)
    fsm.dispatch(PromptSeeded((1, 2, 3)))
    assert fsm.state.phase == SpecPhase.ACTIVE

    # 4 losing rounds trigger PAUSED
    for i in range(4):
        fsm.dispatch(RoundRequested((10,) * (i + 1), 10, 64, True))
        fsm.dispatch(ModelRecord(out_len=i + 2, steps_run=2, verified=2, kept=0, p0=0.3))
    assert fsm.state.phase == SpecPhase.PAUSED
    pause_until = fsm.state.pause_until
    pause_span = fsm.state.pause_span

    # Stray ModelRecord while PAUSED must NOT unpause or mutate pause_until/pause_span
    fsm.dispatch(ModelRecord(out_len=pause_until - 1, steps_run=2, verified=2, kept=2, p0=0.95))
    assert fsm.state.phase == SpecPhase.PAUSED
    assert fsm.state.pause_until == pause_until
    assert fsm.state.pause_span == pause_span

    # RoundRequested before pause_until stays PAUSED with try_model=False
    eff_early = fsm.dispatch(RoundRequested((10,) * (pause_until - 1), 10, 64, True))
    assert fsm.state.phase == SpecPhase.PAUSED and eff_early.plan is not None and eff_early.plan.try_model is False

    # RoundRequested at pause_until unpauses cleanly to ACTIVE
    eff_resume = fsm.dispatch(RoundRequested((10,) * pause_until, 10, 64, True))
    assert fsm.state.phase == SpecPhase.ACTIVE and eff_resume.plan is not None and eff_resume.plan.try_model is True

    # IDLE ignores stray ModelRecord / LookupRecord without entering ACTIVE
    s_idle = SpecState(phase=SpecPhase.IDLE)
    assert step(s_idle, ModelRecord(2, 2, 2, 2, 0.9), costs)[0].phase == SpecPhase.IDLE
    assert step(s_idle, LookupRecord(2, 2), costs)[0].phase == SpecPhase.IDLE

    # LookupRecord(verified=0, kept=0) must record 0.0 gain (no spurious -verify_overhead)
    s_active = SpecState(phase=SpecPhase.ACTIVE)
    _, eff_zero = step(s_active, LookupRecord(verified=0, kept=0), costs)
    assert eff_zero.recorded_gain == 0.0


# ---------------------------------------------------------------------------
# 4. qwen4_draft.write() honors plan.try_model
# ---------------------------------------------------------------------------
def test_qwen4_draft_write_honors_plan_try_model():
    class FakeBody:
        def __init__(self):
            self.draft = None

        def __call__(self, x, cache):
            for c in cache:
                c.offset += x.shape[1]
            return mx.zeros((1, x.shape[1], 4), dtype=mx.float32)

    class FakeTextModel:
        def __init__(self):
            self.model = FakeBody()
            self.lm_head = lambda h: mx.broadcast_to(mx.array([[[0.0, 5.0, 0.0, 0.0]]]), (1, h.shape[1], 4))
            self._step_costs = StepCosts(0.10, 0.10, 0.131, 0.069, 0.48, 0.24)
            self.rewinds: list[int] = []

        def make_cache(self):
            return [SpecKVCache(), SpecKVCache()]

        def want_states(self, cache, on):
            pass

        def rewind(self, cache, drop):
            self.rewinds.append(drop)
            if drop > 0:
                for c in cache:
                    c.offset -= drop

    class FakeDraft:
        cache_entries = 1

        def __init__(self):
            self.min_p = 0.0
            self.calls = 0

        def bind(self, tm):
            tm.model.draft = self

        def draft(self, token, tail, n, **_kwargs):
            self.calls += 1
            # Propose token 2 (wrong vs lm_head's argmax 1) so every round loses and triggers PAUSED after 4 rounds
            return [2] * n, [0.9] * n

    tm = FakeTextModel()
    dr = FakeDraft()
    out = qwen4_draft.write(tm, dr, prompt=[10, 11], max_tokens=20, drafts=2, floor=0.0)
    assert len(out.tokens) == 20
    # After 4 losing rounds, SpecFsm pauses for 32 tokens: draft() must be called only 4 times (not 18)!
    assert dr.calls == 4
    assert all(d >= 0 for d in tm.rewinds)
    assert tm.rewinds.count(0) >= 10


# ---------------------------------------------------------------------------
# 5. engine._filtered fp32 cast, fail-closed sampling/verify, rewind & lookup
# ---------------------------------------------------------------------------
def test_engine_filtered_fp32_cast_and_fail_closed_sampling():
    logits_f32 = mx.array([[5.0, 4.99, 4.98, 4.97, -1.0, -2.0]], dtype=mx.float32)
    logits_bf16 = logits_f32.astype(mx.bfloat16)
    lp_from_bf16 = _filtered(logits_bf16, top_p=0.5, top_k=0)
    lp_from_f32 = _filtered(logits_bf16.astype(mx.float32), top_p=0.5, top_k=0)
    mx.eval(lp_from_bf16, lp_from_f32)
    assert lp_from_bf16.dtype == mx.float32
    assert mx.array_equal(lp_from_bf16, lp_from_f32).item()

    # Negative/NaN temp or invalid top_p/top_k fail fast
    with pytest.raises(ValueError, match="temp"):
        sample_logits(logits_f32, -0.5)
    with pytest.raises(ValueError, match="temp"):
        sample_logits(logits_f32, float("nan"))
    with pytest.raises(ValueError, match="top_p"):
        _filtered(logits_f32, top_p=1.5)
    with pytest.raises(ValueError, match="top_k"):
        _filtered(logits_f32, top_k=-1)

    # All -inf and NaN rows never turn into NaN or silent token 0
    bad_rows = mx.array([[NEG_INF, NEG_INF, NEG_INF], [float("nan"), 1.0, 2.0]], dtype=mx.float32)
    lp_bad = _filtered(bad_rows)
    mx.eval(lp_bad)
    assert not bool(mx.any(mx.isnan(lp_bad)).item())
    assert bool(mx.all(lp_bad == NEG_INF).item())
    assert sample_logits(bad_rows, 0.0).tolist() == [-1, -1]
    assert sample_logits(bad_rows, 1.0).tolist() == [-1, -1]
    assert sample_rows(bad_rows, [0.0, 1.0]).tolist() == [-1, -1]
    assert sample_each(bad_rows, [(0.0, 0.0, 0, None), (1.0, 0.0, 0, None)]).tolist() == [-1, -1]

    # verify_draft_logits: fail closed on all -inf / NaN, and handle p_d >= 1.0 safely (no silent token 0)
    with pytest.raises(ConstraintExhausted):
        verify_draft_logits(mx.array([[NEG_INF, NEG_INF, NEG_INF], [0.0, 1.0, 0.0]]), [1], temp=1.0)
    with pytest.raises(ConstraintExhausted):
        verify_draft_logits(mx.array([[float("nan"), 1.0, 0.0], [0.0, 1.0, 0.0]]), [1], temp=1.0)

    # top_k=1 puts p_d = 1.0 on draft token 2; residual logits for d=2 are all -inf -> must accept 2 cleanly
    one_hot_logits = mx.array([[0.0, 1.0, 10.0], [0.0, 10.0, 0.0]], dtype=mx.float32)
    verified = verify_draft_logits(one_hot_logits, [2], temp=1.0, top_k=1, key=mx.random.key(7))
    assert verified == [2, 1]


def test_engine_rewind_multipole_and_drop_bounds(monkeypatch):
    # Recurrent layer enforces 0 < drop < S (no drop == S wrap-around to ts[-1])
    rec = ArraysCache(2)
    rec[0] = mx.zeros((1, 3, 8), dtype=mx.bfloat16)
    rec[1] = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
    rec.token_states = mx.ones((2, 1, 2, 4, 4), dtype=mx.float32)  # S = 3 -> S - 1 = 2 states
    rec.token_conv = (mx.zeros((1, 3, 8), dtype=mx.bfloat16), mx.ones((1, 3, 8), dtype=mx.bfloat16))

    rewind([rec], 0)  # no-op
    with pytest.raises(ValueError, match="drop must be >= 0"):
        rewind([rec], -1)
    with pytest.raises(ValueError, match="0 < drop < 3"):
        rewind([rec], 3)
    with pytest.raises(ValueError, match="0 < drop < 3"):
        rewind([rec], 4)
    rewind([rec], 1)  # valid 0 < drop < S

    # MultipoleMtpCache rewind (pre-merge fallback to .trim and post-merge trim_multipole hook)
    mc = MultipoleMtpCache()
    kv = (mx.random.normal((1, 2, 2000, 64), key=mx.random.key(19)) * 0.1).astype(mx.bfloat16)
    mc.update_and_fetch(kv, kv)
    assert compact_multipole_kv(mc, scale=0.125, chunk=16, sink=16, tail=256, radix=4) is True
    empty_extra = KVCache()

    before = mc.logical_offset
    rewind([mc, empty_extra], 5)
    assert mc.logical_offset == before - 5 and empty_extra.offset == 0

    called: list[int] = []

    def fake_trim_multipole(c, drop: int) -> int:
        called.append(drop)
        return c.trim(drop)

    monkeypatch.setattr(multipole_kv, "trim_multipole", fake_trim_multipole, raising=False)
    rewind([mc], 3)
    assert called == [3] and mc.logical_offset == before - 8


def test_engine_generate_lookup_early_exit_rewinds_pending_draft():
    class FakeBody:
        def __init__(self, layers):
            self.layers = layers
            self.embed_tokens = None

        def __call__(self, x, cache=None):
            for c in cache:
                c.update_and_fetch(
                    mx.zeros((1, 1, x.shape[1], 4), dtype=mx.float32),
                    mx.zeros((1, 1, x.shape[1], 4), dtype=mx.float32),
                )
            return mx.zeros((1, x.shape[1], 4), dtype=mx.float32)

    class FakeModel:
        def __init__(self):
            self.layers = [object()]
            self.model = FakeBody(self.layers)

        def lm_head(self, h):
            # Predict token 6 (EOS) so pass 1 mismatches draft [6, 7, 8] -> y_known=6,
            # pass 2 runs body([6, 7, 8]) then breaks on yv==6 in eos with pending draft [7, 8]
            logits = mx.zeros((h.shape[0], h.shape[1], 10), dtype=mx.float32)
            logits[:, :, 6] = 10.0
            return logits

        def make_cache(self):
            return [KVCache() for _ in self.layers]

        def __call__(self, x, cache=None):
            return self.lm_head(self.model(x, cache))

    class FakeTok:
        eos_token_ids = {6}

        def decode(self, ids):
            return ""

    class FreeCtl(Controller):
        eos_ids = (6,)

    eng = Engine(FakeModel(), FakeTok(), sparse_head=False)
    res = eng.generate([1, 2, 3, 6, 7, 8, 1, 2, 3], controller=FreeCtl(), max_tokens=16, temp=0.0, lookup=True)
    assert res.finish == "stop"


# ---------------------------------------------------------------------------
# 6. pyproject.toml package discovery includes locals.spec*
# ---------------------------------------------------------------------------
def test_pyproject_includes_locals_spec_packages():
    data = tomllib.loads((Path(_REPO_ROOT) / "pyproject.toml").read_text())
    pkgs = set(data["tool"]["setuptools"]["packages"])
    for req in ("locals", "locals.models", "locals.presets", "locals.spec", "locals.spec.barrier", "locals.spec.codec", "locals.spec.policy"):
        assert req in pkgs


# ---------------------------------------------------------------------------
# 7. Fast top-k _keep(k_max) exactness & decode t_done timing isolation
# ---------------------------------------------------------------------------
def test_keep_topk_fast_path_matches_full_sort():
    from locals.engine import _keep

    mx.random.seed(13)
    for V in (3000, 12000):
        logits = mx.random.normal((4, V)) * 2.5
        # Ties at threshold boundary and -inf masked suffix
        logits[1, 5:30] = logits[1, 5]
        logits[2, 12:] = NEG_INF
        logits[3, :] = NEG_INF
        lp = logits - mx.logsumexp(mx.where(mx.isfinite(logits), logits, 0.0), axis=-1, keepdims=True)
        lp = mx.where(mx.isfinite(logits), lp, -mx.inf)
        for p_vec in ([0.0, 0.95, 0.5, 1.0], [0.95, 0.95, 0.95, 0.95]):
            for k_vec in ([20, 20, 20, 20], [1, 20, 5, 12]):
                full = _keep(lp, mx.array(p_vec), mx.array(k_vec), k_max=0)
                fast = _keep(lp, mx.array(p_vec), mx.array(k_vec), k_max=max(k_vec))
                mx.eval(full, fast)
                assert mx.array_equal(full, fast).item()

    # End-to-end _filtered and sample_each match greedy/seeded behavior with k_max path
    logits = mx.random.normal((2, 4000))
    lp_k = _filtered(logits, top_p=0.95, top_k=20)
    lp_ref = _filtered(logits, top_p=0.95, top_k=0)
    mx.eval(lp_k, lp_ref)
    assert mx.sum(mx.isfinite(lp_k[0])).item() <= 20
    assert mx.sum(mx.isfinite(lp_ref[0])).item() >= mx.sum(mx.isfinite(lp_k[0])).item()


def test_service_finish_preserves_t_decode_done_and_retire_stamps_before_lru(monkeypatch):
    import time
    from types import SimpleNamespace

    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request
    from locals.service import BatchService, Job

    # 1. BatchService._finish preserves explicit t_done instead of overwriting with post-retire perf_counter().
    srv = BatchService.__new__(BatchService)
    srv.tokenizer = SimpleNamespace(decode=lambda toks: "hi")
    srv._inflight = {}
    job = Job(prompt=[1, 2], max_tokens=8)
    srv._inflight[id(job)] = job
    srv._finish(job, [3, 4], "stop", t_done=123.456)
    assert job.t_done == 123.456
    assert job.finish == "stop"

    # 2. HybridBatchEngine.serve stamps r.t_decode_done BEFORE lru.insert_cache runs in retire().
    class DummyBody:
        __module__ = "locals.models.qwen4_moe"
        layers = []
        embed_tokens = SimpleNamespace(weight=mx.zeros((8, 4), dtype=mx.float32))

        def __call__(self, x, cache=None):
            for c in cache:
                c.update_and_fetch(
                    mx.zeros((x.shape[0], 1, x.shape[1], 4), dtype=mx.float32),
                    mx.zeros((x.shape[0], 1, x.shape[1], 4), dtype=mx.float32),
                )
            return mx.zeros((x.shape[0], x.shape[1], 4), dtype=mx.float32)

    class DummyModel:
        def __init__(self):
            self.model = DummyBody()
            self.layers = []
            self.args = SimpleNamespace(
                num_key_value_heads=1,
                head_dim=4,
                indexer_kv_heads=1,
                indexer_head_dim=4,
            )

        def make_cache(self):
            return [KVCache()]

        def lm_head(self, h):
            out = mx.zeros((h.shape[0], h.shape[1], 8), dtype=mx.float32)
            out[:, :, 5] = 10.0
            return out

        def __call__(self, x, cache=None):
            return self.lm_head(self.model(x, cache))

    class FreeCtl(Controller):
        eos_ids = (5,)

    tok = SimpleNamespace(eos_token_ids=[5], decode=lambda ids: "done")
    eng = HybridBatchEngine(DummyModel(), tok, n_slots=2)

    stamps: dict[str, float] = {}

    class FakeLRU:
        nbytes = 0

        def fetch_nearest_cache(self, _k, p):
            return None, list(p)

        def insert_cache(self, _k, _toks, _row, **_kw):
            time.sleep(0.02)
            stamps["lru_after_sleep"] = time.perf_counter()

    req = Request([1, 2], FreeCtl(), 8)
    reqs = [[req], []]
    eng.serve(lambda _b: reqs.pop(0) if reqs else [], lru=FakeLRU(), on_done=lambda r: stamps.setdefault("on_done", time.perf_counter()))
    assert 0.0 < req.t_decode_done < stamps["lru_after_sleep"]
    assert stamps["lru_after_sleep"] - req.t_decode_done >= 0.015


def test_solo_verify_one_shot_exactness_and_async_dkeys():
    from types import SimpleNamespace

    from locals.hybrid_batch import HybridBatchEngine
    from locals.split_kv import FrozenPrefix, SplitKVCache

    eng = HybridBatchEngine.__new__(HybridBatchEngine)
    eng.top_p = 0.0
    eng.top_k = 0

    # 1. p_d == 1.0 deterministic acceptance (residual row is all -inf after masking draft[j])
    draft = [2, 4, 1]
    logits_det = mx.full((4, 6), NEG_INF, dtype=mx.float32)
    for j, d in enumerate(draft):
        logits_det[j, d] = 10.0
    logits_det[3, 5] = 10.0
    for s in range(10):
        r = SimpleNamespace(seed=s, draws=0, top_p=0.0, top_k=0)
        picked = eng._solo_verify(logits_det, draft, temp=1.0, r=r)
        assert picked == [2, 4, 1, 5]
        assert r.draws == 1

    # 2. Rejected draft token d is never re-drawn from residual distribution
    logits_rej = mx.array([[-8.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 10.0]], dtype=mx.float32)
    rejects = 0
    for s in range(100):
        r = SimpleNamespace(seed=s, draws=0, top_p=0.0, top_k=0)
        picked = eng._solo_verify(logits_rej, [0], temp=1.0, r=r)
        if len(picked) == 1:
            rejects += 1
            assert picked[0] in (1, 2, 3)
        else:
            assert picked[0] == 0 and len(picked) == 2
    assert rejects >= 90

    # 3. Deterministic seeded replay produces identical tokens across repeated runs
    logits_rand = mx.random.normal((4, 8), key=mx.random.key(77))
    r_a = SimpleNamespace(seed=42, draws=7, top_p=0.95, top_k=4)
    r_b = SimpleNamespace(seed=42, draws=7, top_p=0.95, top_k=4)
    out_a = eng._solo_verify(logits_rand, [1, 3, 5], temp=0.8, r=r_a)
    out_b = eng._solo_verify(logits_rand, [1, 3, 5], temp=0.8, r=r_b)
    assert out_a == out_b
    assert r_a.draws == 8 and r_b.draws == 8

    # 4. _async_eval_draft_keys handles SplitKVCache (_tail_k) and KVCache (keys) safely
    eng.lm = SimpleNamespace(mtp=SimpleNamespace(cache_entries=2))
    main_kv = KVCache()
    skv = SplitKVCache(FrozenPrefix(mx.zeros((1, 1, 2, 4)), mx.zeros((1, 1, 2, 4)), 2))
    skv._tail_k = mx.ones((1, 1, 2, 4)) + mx.ones((1, 1, 2, 4))
    tail_kv = KVCache()
    tail_kv.keys = mx.ones((1, 1, 2, 4)) * 3.0
    eng._async_eval_draft_keys([main_kv, skv, tail_kv])
    mx.synchronize()
    assert float(skv._tail_k[0, 0, 0, 0].item()) == 2.0
    assert float(tail_kv.keys[0, 0, 0, 0].item()) == 3.0
