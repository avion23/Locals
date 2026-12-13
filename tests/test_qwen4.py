"""Alibaba's Qwen4-35B-A3B (locals/models/qwen4_moe.py) on a small random model: its own parts, each against what
transformers' modeling_qwen4_moe.py computes, written out here in NumPy."""

import mlx.core as mx
import numpy as np
import pytest

from locals.models import qwen4_moe as q

ARGS = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
            hc_lowrank=8, ple_embed_dim=64, vocab_size=100, eos_token_id=99, indexer_head_dim=16, indexer_budget=8)


class Table:
    """(a stand-in for the build's n-gram file: 1,000 rows of 4, so 16 heads give ``ple_embed_dim`` 64)"""

    def __init__(self):
        self.all = np.random.RandomState(0).randn(1000, 4).astype(np.float32)

    def rows(self, ids):
        return self.all[ids.reshape(-1) % 1000].reshape(*ids.shape, 4)


CONSTS = (np.array([3, 5, 7], dtype=np.int64), np.arange(16, dtype=np.int64) * 50, np.array([47] * 16, dtype=np.int64))


def _model(seed=0):
    mx.random.seed(seed)
    m = q.TextModel(q.TextArgs(**ARGS))
    mx.eval(m.parameters())
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    return m


def test_a_cache_continues_a_text_as_one_pass_does():
    """Chunks, then a token at a time, past the attention's budget (8 tokens here: the indexer chooses), with the
    n-gram layer's convolution and last tokens, the gated delta layers' states and the indexer's groups in caches."""
    m = _model()
    toks = mx.random.randint(0, 98, (1, 30), key=mx.random.key(1))
    whole = m(toks)
    cache = m.make_cache()
    assert len(cache) == 6  # (four layers; the n-gram layer's state and the attention layer's indexer)
    parts = [m(toks[:, :7], cache), m(toks[:, 7:19], cache)] + [m(toks[:, i:i + 1], cache) for i in range(19, 30)]
    got = mx.concatenate(parts, axis=1)
    assert float(mx.abs(got - whole).max()) < 1e-4 * (1 + float(mx.abs(whole).max()))


def test_ngram_rows_are_the_references_hash():
    """A token's 16 rows: its bigram and trigram, each token times its multiplier, xor-ed, modulo a head's prime,
    plus the head's offset; the text before an end-of-text token is not part of an n-gram, and a cache's last two
    tokens continue one."""
    ple = _model().layers[1].ple
    toks = np.array([[5, 9, 99, 4, 6, 8]], dtype=np.int64)
    mult, offsets, sizes = CONSTS
    eos = 99

    def want(t0, t1, t2):
        bi = (t0 * mult[0]) ^ (t1 * mult[1])
        tri = bi ^ (t2 * mult[2])
        return [int(bi % sizes[h] + offsets[h]) for h in range(8)] + [int(tri % sizes[h] + offsets[h]) for h in range(8, 16)]

    ids = ple.ids(toks, None)
    assert ids.shape == (1, 6, 16)
    assert ids[0, 0].tolist() == want(5, eos, eos)  # (nothing before the text's first token)
    assert ids[0, 1].tolist() == want(9, 5, eos)
    assert ids[0, 2].tolist() == want(eos, 9, 5)
    assert ids[0, 3].tolist() == want(4, eos, eos)  # (the end-of-text token starts a new text)
    assert ids[0, 5].tolist() == want(8, 6, 4)
    assert ple.ids(toks[:, 4:], toks[:, 2:4]).tolist() == ids[:, 4:].tolist()  # (continued from a cache)


def test_a_sublayer_reads_a_mix_of_the_streams_and_writes_into_each():
    """GatedResidual: each stream normed on its own, a low-rank sigmoid weight on every number, the mean over the
    streams; the output goes into stream s with weight 2 sigmoid(w_s / 4)."""
    m = _model()
    g = m.layers[0].attn_hyper_connection
    streams = mx.random.normal((1, 3, 256))
    x, weights = g(streams)
    s = np.array(streams).reshape(1, 3, 4, 64)
    normed = s / np.sqrt((s ** 2).mean(-1, keepdims=True) + 1e-6) * np.array(g.hc_norm.weight).reshape(4, 64)
    flat = normed.reshape(1, 3, 256)
    low = flat @ np.array(g.input_mix_weight_down.weight).T / 4
    mix = 1 / (1 + np.exp(-((low / (1 + np.exp(-low))) @ np.array(g.input_mix_weight_up.weight).T)))
    assert np.allclose(np.array(x), (mix.reshape(1, 3, 4, 64) * normed).mean(-2), atol=1e-4)
    w = 2 / (1 + np.exp(-(flat @ np.array(g.block_inject_weight.weight).T) / 4))
    assert np.allclose(np.array(weights), w, atol=1e-4)
    out = mx.random.normal((1, 3, 64))
    got = np.array(q.GatedResidual.inject(streams, out, weights)).reshape(1, 3, 4, 64)
    assert np.allclose(got, s + np.array(out)[:, :, None, :] * w[..., None], atol=1e-4)


def test_attention_sees_the_chosen_groups_and_the_unfinished_one():
    """Past its budget a query attends to the groups of four the indexer scores highest among the finished ones
    before it, and to the unfinished group it is in; within the budget, to every token up to itself. A pass of
    several tokens says so with a mask, a token's step gathers those keys: the same ones."""
    attn = _model().layers[3].self_attn
    ix = attn.indexer
    x = mx.random.normal((1, 22, 64))
    qk = ix.index_qk_proj(x)
    raw = qk[..., ix.heads * ix.dims:]
    iq = attn._index_queries(qk, mx.arange(22)[None])
    gvals = attn._store(raw, None, [0])
    assert gvals.shape == (1, 1, 22, 16)
    got = np.array(gvals[0, 0])
    assert not got[[i for i in range(22) if i % 4 != 3]].any()  # (a group's key is at its last token, 22 tokens: five)
    third = q.rotate(ix.k_layernorm(raw[:, 8:12].astype(mx.float32).mean(axis=1, keepdims=True)), mx.array([[8]]), attn.rope_dims, attn.theta)
    assert np.abs(got[11] - np.array(third[0, 0])).max() < 1e-5
    plain = np.array(attn._plain([0], [0], 8, 8))[0, 0]  # (two groups: within the budget of 8 tokens)
    assert np.array_equal(plain, np.tril(np.ones((8, 8), dtype=bool))) and attn._plain([0], [0], 1, 9) is None
    mask = np.array(attn._masks(iq, gvals, [0], [0], 22, 22))[0, 0]
    scores = np.maximum(np.einsum("lhd,gd->lhg", np.array(iq[0]), got[3::4]), 0).sum(1) / 4.0
    for p in (11, 14, 21):
        finished = (p + 1) // 4
        top = set(np.argsort(-scores[p, :finished], kind="stable")[:2].tolist())  # (budget 8 tokens: 2 groups)
        seen = {4 * g + i for g in top for i in range(4)} | set(range(4 * finished, p + 1))
        assert set(np.nonzero(mask[p])[0].tolist()) == seen, p
        idx, valid = attn._selected(iq[:, p:p + 1], gvals[:, :, :p + 1], [p], [0], p + 1)
        assert set(np.array(idx[0])[np.array(valid[0])].tolist()) == seen, p
        # (the same with three columns of padding before the text, as a row of a batch has)
        padded = mx.concatenate([mx.zeros((1, 1, 3, 16)), gvals[:, :, :p + 1]], axis=2)
        idx, valid = attn._selected(iq[:, p:p + 1], padded, [p], [3], p + 4)
        assert set(np.array(idx[0])[np.array(valid[0])].tolist()) == {c + 3 for c in seen}, p


BUILD = dict(linear_key_head_dim=128, linear_value_head_dim=128, num_experts=32, num_experts_per_tok=4,
             moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_lowrank=64)


def _as_built(path, module):
    """The build's bits: experts 3 (their down projections 4), the routers, the small gated delta projections and
    the hyper-connections 8, other projections 4."""
    import mlx.nn as nn

    if not hasattr(module, "to_quantized") or not isinstance(module, nn.Linear) and "switch_mlp" not in path:
        return False
    if "switch_mlp" in path:
        return {"bits": 4 if "down" in path else 3, "group_size": 64}
    if any(t in path for t in ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "hyper_connection", "mlp.gate", "shared_expert_gate", "fc_")):
        return {"bits": 8, "group_size": 64}
    return False if any(t in path for t in ("lm_head", "ple", "index")) else {"bits": 4, "group_size": 64}


def _built(dtype=mx.float32, fused=False, seed=0):
    import mlx.nn as nn

    from locals import qwen4_fast

    mx.random.seed(seed)
    m = q.TextModel(q.TextArgs(**{**ARGS, **BUILD}))
    nn.quantize(m, class_predicate=_as_built)
    if dtype != mx.float32:
        m.set_dtype(dtype)
    mx.eval(m.parameters())
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    if fused:
        assert qwen4_fast.fuse(m) == 4
    return m


def _near(x, y, tol):
    x, y = x.astype(mx.float32), y.astype(mx.float32)
    return float(mx.abs(x - y).max()) <= tol * (1 + float(mx.abs(y).max()))


def test_the_fused_model_is_the_model():
    """qwen4_fast's layers (gated delta, attention, hyper-connections, experts) against the modules', float32, to
    rounding: a prompt, a token at a time and a few at a time (a draft's check) past the attention's budget, and a
    long pass (more rows than the few-row kernels take)."""
    ref, fused = _built(), _built(fused=True)
    layer = fused.layers[0]
    assert [type(x).__name__ for x in (layer, layer.mlp, layer.attn_hyper_connection, layer.linear_attn)] == [
        "FusedQwen4Layer", "FusedQwen4Moe", "FusedQwen4GatedResidual", "FusedQwen4GatedDeltaNet"]
    assert type(fused.layers[3].self_attn).__name__ == "FusedQwen4Attention"
    toks = mx.random.randint(0, 98, (1, 90), key=mx.random.key(5))
    a, b = ref.make_cache(), fused.make_cache()
    for lo, hi in ((0, 5), (5, 6), (6, 9), (9, 13), (13, 14), (14, 30), (30, 34), (34, 35), (35, 80), (80, 81), (81, 84)):
        assert _near(fused(toks[:, lo:hi], b), ref(toks[:, lo:hi], a), 1e-5), (lo, hi)


def test_the_expert_kernels_are_the_experts():
    """16-bit activations (what the expert kernels take): a few rows through the fused block's kernels against the
    module's graph on the same weights, to the rounding of bf16."""
    ref, fused = _built(mx.bfloat16), _built(mx.bfloat16, fused=True)
    toks = mx.random.randint(0, 98, (1, 12), key=mx.random.key(6))
    a, b = ref.make_cache(), fused.make_cache()
    for lo, hi in ((0, 8), (8, 9), (9, 12)):
        assert _near(fused(toks[:, lo:hi], b), ref(toks[:, lo:hi], a), 0.08), (lo, hi)


def test_routing_is_the_top_logits_and_their_softmax():
    from locals import qwen4_fast

    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    rs = np.random.RandomState(0)
    for rows in (1, 3, 16):
        logits = rs.randn(rows, 257).astype(np.float32)
        logits[0, 5] = logits[0, 9]  # (a tie goes to the lower expert)
        got = qwen4_fast.route(mx.array(logits), 8)
        want = np.argsort(-logits[:, :256], axis=-1, kind="stable")[:, :8]
        top = np.take_along_axis(logits[:, :256], want, -1)
        soft = np.exp(top - top[:, :1])
        assert np.array_equal(np.array(got[0]), want)
        assert np.abs(np.array(got[1]) - soft / soft.sum(-1, keepdims=True)).max() < 1e-6
        assert np.array_equal(np.array(got[2]), np.argsort(want.reshape(-1), kind="stable"))
        assert np.abs(np.array(got[3]) - 1 / (1 + np.exp(-logits[:, 256]))).max() < 1e-6


def test_ngram_rows_read_from_the_file(tmp_path):
    """The table's reader (threads for the rows not seen lately, the last ones kept) against the file's own rows."""
    rs = np.random.RandomState(1)
    table, scales = rs.randint(-127, 128, (500, 8)).astype(np.int8), rs.rand(500).astype(np.float16)
    table.tofile(tmp_path / "t.i8"), scales.tofile(tmp_path / "s.f16")
    t = q.NgramTable(tmp_path, {"file": "t.i8", "scales": "s.f16", "rows": 500, "dim": 8})
    t.KEEP = 64
    for shape in ((1, 3, 16), (1, 40, 16), (2, 1, 16)):
        ids = rs.randint(0, 500, shape)
        want = table[ids.reshape(-1)].astype(np.float32) * scales[ids.reshape(-1)].astype(np.float32)[:, None]
        assert np.array_equal(t.rows(ids), want.reshape(*shape, 8)) and len(t.seen) <= 64


@pytest.mark.parametrize("fused", [False, True])
def test_texts_together_are_each_text_alone(fused):
    """Three texts of different lengths, past the attention's budget: read alone and merged into the engine's batch
    of rows (left padding), or read together padded on the right; then a token each at a time. Every row's logits
    are its text's alone (the attention's positions and padding, the indexer's keys as a KV cache, the gated delta
    layers' and the n-gram layer's states at each row's own end). Then a row leaves and the others go on."""
    from mlx_lm.models.cache import ArraysCache, BatchKVCache

    from locals.hybrid_batch import _merge_layerwise, _prepare_ragged

    m = _built(fused=fused)
    lens = [9, 21, 30]
    texts = [[int(t) for t in mx.random.randint(0, 98, (n + 10,), key=mx.random.key(10 + n)).tolist()] for n in lens]
    alone = []
    for t, n in zip(texts, lens):
        c = m.make_cache()
        m(mx.array([t[:n]]), c)
        alone.append([m(mx.array([[t[n + i]]]), c)[0, -1] for i in range(10)])

    def merged(caches):
        cache = _merge_layerwise(caches)
        for c in cache:
            if isinstance(c, ArraysCache):
                c.left_padding = None
        return cache

    def steps(cache, rows, lo, hi):
        for i in range(lo, hi):
            out = m(mx.array([[texts[b][lens[b] + i]] for b in rows]), cache)
            for j, b in enumerate(rows):
                assert _near(out[j, -1], alone[b][i], 2e-5), (b, i)

    caches = []
    for t, n in zip(texts, lens):
        caches.append(m.make_cache())
        m(mx.array([t[:n]]), caches[-1])
    cache = merged(caches)
    assert sum(isinstance(c, BatchKVCache) for c in cache) == 2  # (the attention's keys and values, the indexer's)
    steps(cache, [0, 1, 2], 0, 6)
    for c in cache:
        c.filter(mx.array([0, 2]))
    steps(cache, [0, 2], 6, 10)

    cache = merged([m.make_cache() for _ in lens])
    x = mx.array([t[:n] + [0] * (max(lens) - n) for t, n in zip(texts, lens)])
    _prepare_ragged(cache, lens)
    for i in range(0, max(lens), 7):
        m(x[:, i:i + 7], cache)
        mx.eval([c.state for c in cache])
    for c in cache:
        c.finalize()
    steps(cache, [0, 1, 2], 0, 10)


def test_a_pass_is_taken_back():
    """``rewind``: six tokens read, four taken back, then the text continued, against the text read straight (the
    gated delta layers' states, the attention's keys, the indexer's groups, the n-gram layer's window and tokens)."""
    m = _built(fused=True)
    toks = mx.random.randint(0, 98, (1, 40), key=mx.random.key(7))
    a, b = m.make_cache(), m.make_cache()
    m.want_states(a, True)
    m(toks[:, :21], a), m(toks[:, :21], b)
    m(toks[:, 21:27], a)
    m.rewind(a, 4)
    assert _near(m(toks[:, 23:40], a), m(toks[:, 21:40], b)[:, 2:], 1e-5)


def _head(m, seed=3):
    """A drafting head of random weights, quantized as the build's, made ``m``'s."""
    import mlx.nn as nn

    from locals import qwen4_fast

    mx.random.seed(seed)
    head = q.Draft(m.args)
    nn.quantize(head, class_predicate=_as_built)
    mx.eval(head.parameters())
    own = len(m.make_cache())
    assert qwen4_fast.bind_draft(m, head=head) and m.mtp is head and len(m.make_cache()) == own + head.cache_entries
    head.min_p = 0.0  # (random weights are sure of nothing: every draft asked for)
    return head


def test_the_drafting_head_reads_with_the_model():
    """The head's caches are kept by the model's own passes: what the head drafts after a text read a token at a
    time, a few at a time, in the engine's batch of rows (merged, or read together padded on the right) and after a
    pass taken back is what it drafts after the text read alone in one pass; drafting leaves the caches as they
    were."""
    import copy

    from mlx_lm.models.cache import ArraysCache

    from locals.hybrid_batch import _merge_layerwise, _prepare_ragged

    m = _built(fused=True)
    head = _head(m)
    lens = [9, 21, 30]
    texts = [[int(t) for t in mx.random.randint(0, 98, (n + 10,), key=mx.random.key(10 + n)).tolist()] for n in lens]

    def read(t, sizes):
        c, at = m.make_cache(), 0
        for n in sizes:
            m(mx.array([t[at: at + n]]), c)
            mx.eval([x.state for x in c])
            at += n
        return c

    def drafted(cache, anchor):
        tail = cache[len(cache) - head.cache_entries:]
        before = [(c.offset if isinstance(c.offset, int) else c.offset.tolist(), getattr(c, "_idx", None)) for c in tail[:2]]
        toks, probs = head.draft(anchor, tail, 3)
        after = [(c.offset if isinstance(c.offset, int) else c.offset.tolist(), getattr(c, "_idx", None)) for c in tail[:2]]
        assert before == after and toks.shape == probs.shape == (3,)
        return toks.tolist(), probs

    def same(got, want):
        assert got[0] == want[0] and _near(got[1], want[1], 1e-4), (got, want)

    alone = [read(t, [n]) for t, n in zip(texts, lens)]
    want = [drafted(c, t[n]) for c, t, n in zip(alone, texts, lens)]
    same(drafted(alone[1], texts[1][lens[1]]), want[1])  # (a draft changes nothing: the same again)
    assert drafted(alone[1], 5)[1].tolist() != want[1][1].tolist()  # (and it reads the token it is given)
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(read(t, [1] * n), t[n]), want[b])
        same(drafted(read(t, [4] * (n // 4) + [n % 4] * (n % 4 > 0)), t[n]), want[b])

    def row(cache, b):
        one = copy.deepcopy(cache)
        for c in one:
            c.filter(mx.array([b]))
        return one

    cache = _merge_layerwise([read(t, [n]) for t, n in zip(texts, lens)])
    for c in cache:
        if isinstance(c, ArraysCache):
            c.left_padding = None
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n]), want[b])
    m(mx.array([[t[n]] for t, n in zip(texts, lens)]), cache)  # (a step of all the rows, then each drafts on)
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n + 1]), drafted(read(t, [n + 1]), t[n + 1]))

    cache = _merge_layerwise([m.make_cache() for _ in lens])
    for c in cache:
        if isinstance(c, ArraysCache):
            c.left_padding = None
    x = mx.array([t[:n] + [0] * (max(lens) - n) for t, n in zip(texts, lens)])
    _prepare_ragged(cache, lens)
    for i in range(0, max(lens), 7):
        m(x[:, i:i + 7], cache)
        mx.eval([c.state for c in cache])
    for c in cache:
        c.finalize()
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n]), want[b])

    t, n = texts[2], lens[2]
    c = read(t, [n - 2])
    m.want_states(c, True)
    m(mx.array([t[n - 2:n] + [3, 4, 5, 6]]), c)
    m.rewind(c, 4)
    same(drafted(c, t[n]), want[2])


def test_writing_with_drafts_is_the_models_own_text():
    """qwen4_draft.write with a drafting head of random weights (its drafts are wrong: every round takes a pass
    back) writes the tokens the model writes a token a pass."""
    import mlx.nn as nn

    from locals import qwen4_draft, qwen4_fast

    m = _built(fused=True)
    mx.random.seed(3)
    head = q.Draft(m.args)
    nn.quantize(head, class_predicate=_as_built)
    mx.eval(head.parameters())
    qwen4_fast.fuse_layer(head.layers[0]), qwen4_fast.fuse_hyper(head.hyper_connection_mixer)
    prompt = [int(x) for x in mx.random.randint(0, 98, (21,), key=mx.random.key(4)).tolist()]
    cache = m.make_cache()
    logits, plain = m(mx.array([prompt]), cache)[0, -1], []
    for _ in range(30):
        plain.append(int(mx.argmax(logits).item()))
        logits = m(mx.array([[plain[-1]]]), cache)[0, -1]
    for drafts in (0, 2, 5):
        w = qwen4_draft.write(m, head, prompt, max_tokens=30, drafts=drafts)
        assert w.tokens == plain and w.kept <= w.drafted <= w.rounds * drafts, drafts
    stop_idx = next(i for i in range(5, len(plain)) if plain[i] not in plain[:i])
    assert qwen4_draft.write(m, head, prompt, max_tokens=30, drafts=3, stop=[plain[stop_idx]]).tokens == plain[: stop_idx + 1]


def test_a_fused_gated_delta_step_is_the_reference_step():
    """qwen4_fast: the layer's four input projections as two products and a token's step in Qwen3.5's kernel with
    a sigmoid for its output gate, against the module's own computation (float32: to rounding)."""
    import mlx.nn as nn

    from locals import qwen4_fast

    def model():
        mx.random.seed(0)
        m = q.TextModel(q.TextArgs(**{**ARGS, "linear_key_head_dim": 128, "linear_value_head_dim": 128}))
        nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and "linear_attn.in_proj" in p)
        mx.eval(m.parameters())
        for layer in m.layers:
            if "ple" in layer:
                layer.ple.table, layer.ple.consts = Table(), CONSTS
        return m

    ref, fused = model(), model()
    assert qwen4_fast.fuse(fused) == 3 and fused.layers[0].linear_attn._sigmoid_gate
    toks = mx.random.randint(0, 98, (1, 20), key=mx.random.key(2))
    a, b = ref.make_cache(), fused.make_cache()
    assert float(mx.abs(ref(toks[:, :6], a) - fused(toks[:, :6], b)).max()) < 1e-5
    for i in range(6, 20):
        x, y = ref(toks[:, i:i + 1], a), fused(toks[:, i:i + 1], b)
        assert float(mx.abs(x - y).max()) < 1e-4 * (1 + float(mx.abs(x).max())), i


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_a_prompts_pass_that_waits_is_the_pass(dtype, monkeypatch):
    """A long pass (qwen4_fast.READ_ROWS rows or more) evaluates each layer's cache with the layer, waits for each
    half of a layer where memory is short (READ_WAIT), and makes the n-gram layer's gate SLICE tokens at a time:
    the numbers of the pass made in one piece, bit for bit, in its output and in every cache."""
    from locals import qwen4_fast

    m = _built(dtype=dtype, fused=True)
    toks = mx.random.randint(0, 98, (1, 300), key=mx.random.key(11))

    def read(rows, wait, piece):
        monkeypatch.setattr(qwen4_fast, "READ_ROWS", rows)
        monkeypatch.setattr(qwen4_fast, "READ_WAIT", wait)
        monkeypatch.setattr(q.PLE, "SLICE", piece)
        cache = m.make_cache()
        out = [m.model(toks[:, :200], cache), m.model(toks[:, 200:], cache)]
        states = [a for c in cache for a in (c.state if isinstance(c.state, (list, tuple)) else [c.state]) if isinstance(a, mx.array)]
        mx.eval(out, states)
        return out + states

    whole = read(10 ** 9, False, 10 ** 9)
    for wait in (False, True):
        got = read(128, wait, 32)
        assert len(got) == len(whole) and all(mx.array_equal(a, b).item() for a, b in zip(got, whole)), wait


def test_a_tokens_state_is_counted_from_the_sizes():
    """``kv_bytes_per_token`` (the engine's memory guard asks) is what a token adds to the caches in 16 bits: the
    attention layers' keys and values and their indexers'."""
    from mlx_lm.models.cache import KVCache

    m = _model()
    cache = m.make_cache()
    m(mx.random.randint(0, 98, (1, 12), key=mx.random.key(2)), cache)
    per = sum(2 * (c.keys.shape[1] * c.keys.shape[3] + c.values.shape[1] * c.values.shape[3]) for c in cache if isinstance(c, KVCache))
    assert per == m.kv_bytes_per_token > 0


def test_safetensors_ngram_table_matches_mlx_dequantize(tmp_path):
    """SafetensorsNgramTable reads 4-bit group-32 affine shards via preadv and matches mx.dequantize."""
    import json

    mx.random.seed(7)
    rows_per_shard, dim = 40, 64
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    tensors_a, tensors_b, ref_rows, quant = {}, {}, [], {}
    for sid, target in ((0, tensors_a), (1, tensors_b)):
        w = mx.random.normal((rows_per_shard, dim)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
        mx.eval(wq, sc, bi)
        ref_rows.append(np.array(mx.dequantize(wq, sc, bi, group_size=32, bits=4, dtype=mx.float32)))
        target[f"{prefix}{sid}.weight"] = wq
        target[f"{prefix}{sid}.scales"] = sc
        target[f"{prefix}{sid}.biases"] = bi
        quant[f"{prefix}{sid}"] = {"bits": 4, "group_size": 32, "mode": "affine"}
    mx.save_safetensors(str(tmp_path / "model-00001-of-00002.safetensors"), tensors_a)
    mx.save_safetensors(str(tmp_path / "model-00002-of-00002.safetensors"), tensors_b)
    wmap = dict.fromkeys(tensors_a, "model-00001-of-00002.safetensors")
    wmap.update(dict.fromkeys(tensors_b, "model-00002-of-00002.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    table = q.SafetensorsNgramTable(tmp_path, quant, weight_scale=0.5)
    table.KEEP = 16
    ref = np.concatenate(ref_rows, axis=0) * 0.5
    rs = np.random.RandomState(2)
    for shape in ((1, 3, 4), (2, 10, 8)):
        ids = rs.randint(0, rows_per_shard * 2, shape)
        got = table.rows(ids)
        want = ref[ids.reshape(-1)].reshape(*shape, dim)
        assert np.allclose(got, want, rtol=1e-2, atol=5e-3) and len(table.seen) <= 16
        assert mx.array_equal(mx.array(got).astype(mx.bfloat16), mx.array(want).astype(mx.bfloat16))


def test_load_draft_from_index_with_mixed_quant(tmp_path):
    """load_draft falls back to model.safetensors.index.json and mixes unquantized gate with quantized layers."""
    import json

    import mlx.nn as nn

    mx.random.seed(11)
    args = q.TextArgs(**ARGS)
    m = q.TextModel(args)
    d = q.Draft(args)
    qspec = {"group_size": 32, "bits": 4, "mode": "affine"}
    per_tensor = {}

    def pick(path, mod):
        if not hasattr(mod, "to_quantized") or path.endswith("mlp.gate") or mod.weight.shape[-1] % 32:
            return False
        if "shared_expert." in path:
            spec = {"group_size": 32, "bits": 8, "mode": "affine"}
            per_tensor["mtp." + path] = spec
            return spec
        return qspec

    nn.quantize(d, class_predicate=pick)
    mx.eval(d.parameters())
    from mlx.utils import tree_flatten

    weights = {"mtp." + k: v for k, v in tree_flatten(d.parameters())}
    weights["other.dummy"] = mx.zeros((2,), dtype=mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "model-00001-of-00001.safetensors"), weights)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model-00001-of-00001.safetensors")})
    )
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {**qspec, **per_tensor}}))
    loaded = q.load_draft(m, tmp_path)
    assert loaded is not None
    assert isinstance(loaded.layers[0].mlp.gate, nn.Linear)
    assert isinstance(loaded.layers[0].mlp.shared_expert.gate_proj, nn.QuantizedLinear)
    assert loaded.layers[0].mlp.shared_expert.gate_proj.bits == 8


def test_fuse_moe_mixed_unquantized_router_matches_plain():
    """FusedMoe matches plain Qwen3NextSparseMoeBlock when gate is unquantized nn.Linear and shared_expert_gate is 8-bit."""
    import mlx.nn as nn

    from locals import qwen4_fast

    def make_model():
        mx.random.seed(19)
        m = q.TextModel(q.TextArgs(**{**ARGS, "hidden_size": 64, "head_dim": 64, "linear_key_head_dim": 64,
                                      "linear_value_head_dim": 64, "moe_intermediate_size": 64,
                                      "shared_expert_intermediate_size": 64, "num_experts": 32,
                                      "num_experts_per_tok": 4, "hc_lowrank": 64, "ple_layer_ids": []}))
        qspec = {"group_size": 64, "bits": 4, "mode": "affine"}

        def pick(path, mod):
            if not hasattr(mod, "to_quantized") or path.endswith(".mlp.gate"):
                return False
            if path.endswith(".mlp.shared_expert_gate"):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return qspec

        m.set_dtype(mx.bfloat16)
        nn.quantize(m, class_predicate=pick)
        mx.eval(m.parameters())
        return m

    ref, fused = make_model(), make_model()
    assert qwen4_fast.fuse(fused) == len(fused.layers)
    assert all(type(lyr).__name__ == "FusedQwen4Layer" for lyr in fused.layers)
    assert isinstance(fused.layers[0].mlp.route_proj, nn.Linear)
    x = mx.random.normal((1, 256), key=mx.random.key(5)).astype(mx.bfloat16)
    r_x, r_w = ref.layers[0].mlp_hyper_connection(x[None])
    ref_out = ref.layers[0].mlp_hyper_connection.put(x[None], ref.layers[0].mlp(r_x), r_w)
    f_x, f_w = fused.layers[0].mlp_hyper_connection(x[None])
    fused_out = fused.layers[0].mlp.into(f_x, x[None], f_w, fused.layers[0].mlp_hyper_connection.n)
    assert fused_out is not None
    assert float(mx.abs(ref_out - fused_out).max()) < 1e-2


def test_fused_body_feed_norm_matches_layerwise_execution():
    """FusedBody's cross-layer _FEED_NORM fusion (including across PLE and into hyper_connection_mixer)
    produces identical outputs to unfused Body layer-by-layer stepping."""
    from locals import qwen4_fast

    m_body = _built(fused=True)
    m_plain = _built(fused=True)
    # Strip FusedBody from m_plain so it runs Body.__call__ with standalone FusedLayer calls
    m_plain.model.__class__ = q.Body
    assert isinstance(m_body.model, qwen4_fast.FusedBody) and not isinstance(m_plain.model, qwen4_fast.FusedBody)

    toks = mx.random.randint(0, 98, (2, 12), key=mx.random.key(99))
    c1, c2 = [m_body.make_cache() for _ in range(2)], [m_plain.make_cache() for _ in range(2)]
    from locals.hybrid_batch import _merge_layerwise

    bc1, bc2 = _merge_layerwise(c1), _merge_layerwise(c2)
    y1, y2 = m_body(toks[:, :8], bc1), m_plain(toks[:, :8], bc2)
    mx.eval(y1, y2)
    assert _near(y1, y2, 1e-5)
    for step in range(8, 12):
        s1, s2 = m_body(toks[:, step : step + 1], bc1), m_plain(toks[:, step : step + 1], bc2)
        mx.eval(s1, s2)
        assert float(mx.abs(s1.astype(mx.float32) - s2.astype(mx.float32)).max()) == 0.0


def test_sparse_flash_decode_matches_reference_split_and_multitoken():
    """Zero-copy split-K sparse GQA Flash-Decode (DH=256, IK=128, SPLIT=16/8) matches plain Attention across L=1, L=4,
    L=16, budget-straddling segments, and padded multi-row batches."""
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache, KVCache

    from locals import qwen4_fast

    if not mx.metal.is_available():
        pytest.skip("Metal kernels")

    def make_attn(dtype=mx.float32):
        mx.random.seed(23)
        args = q.TextArgs(hidden_size=256, num_hidden_layers=1, num_attention_heads=16, num_key_value_heads=2,
                          head_dim=256, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                          indexer_budget=68, indexer_compress_ratio=4, layer_types=["full_attention"], ple_layer_ids=[])
        attn = q.Attention(args)
        nn.quantize(attn, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear) and "index" not in p)
        if dtype != mx.float32:
            attn.set_dtype(dtype)
        mx.eval(attn.parameters())
        return attn

    ref, fused = make_attn(mx.float32), make_attn(mx.float32)
    assert qwen4_fast.fuse_attention(fused)
    x = mx.random.normal((1, 140, 256), key=mx.random.key(9))
    rc, re, fc, fe = KVCache(), KVCache(), KVCache(), KVCache()
    # Prefill 66 tokens (just below 68 budget), straddle budget with L=6 (66..72), then L=1, L=4, L=16 past budget
    for lo, hi in ((0, 66), (66, 72), (72, 73), (73, 77), (77, 93), (93, 94), (94, 98), (98, 140)):
        yr = ref(x[:, lo:hi], rc, re)
        yf = fused(x[:, lo:hi], fc, fe)
        assert _near(yf, yr, 1e-5), (lo, hi)

    # Multi-row batch with left-padding (one row under budget at len 20, two rows past budget at len 85 and 110)
    lens = [20, 85, 110]
    xs = [mx.random.normal((1, n + 4, 256), key=mx.random.key(30 + n)).astype(mx.bfloat16) for n in lens]
    ref_b, fused_b = make_attn(mx.bfloat16), make_attn(mx.bfloat16)
    assert qwen4_fast.fuse_attention(fused_b)
    f_cs, f_es, want = [], [], []
    for xb, n in zip(xs, lens):
        rc_i, re_i = KVCache(), KVCache()
        ref_b(xb[:, :n], rc_i, re_i)
        fc_i, fe_i = KVCache(), KVCache()
        fused_b(xb[:, :n], fc_i, fe_i)
        want.append([ref_b(xb[:, n + s : n + s + 1], rc_i, re_i) for s in range(4)])
        f_cs.append(fc_i)
        f_es.append(fe_i)
    bc, be = BatchKVCache.merge(f_cs), BatchKVCache.merge(f_es)
    for s in range(4):
        step_x = mx.concatenate([xb[:, n + s : n + s + 1] for xb, n in zip(xs, lens)], axis=0)
        got = fused_b(step_x, bc, be)
        for b in range(3):
            assert _near(got[b : b + 1], want[b][s], 2e-2), (b, s)


def test_logits_top1_prob_and_multipole_mtp_cache(tmp_path):
    """logits_top1_prob matches f32 argmax+logsumexp (including -inf masks), and MultipoleMtpCache compacts in O(log T)
    (>40x at 32k, >130x at 128k) while keeping FusedAttention, BatchKVCache/_only_row/_reserve/safetensors round-trips,
    RoPE logical_offset, and trim exact."""
    import mlx.nn as nn
    from mlx_lm.models.cache import KVCache, load_prompt_cache, save_prompt_cache
    from locals import hybrid_batch, qwen4_fast

    mx.random.seed(77)
    for masked in (False, True):
        lg = (mx.random.normal((1, 4099)) * 3.0).astype(mx.bfloat16)
        if masked:
            lg = mx.concatenate([mx.full((1, 517), -mx.inf, dtype=mx.bfloat16), lg[:, 517:]], axis=-1)
        mx.eval(lg)
        f = lg.astype(mx.float32)
        want_t = int(mx.argmax(f, axis=-1).item())
        want_p = float(mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1)).item())
        got_t, got_p = qwen4_fast.logits_top1_prob(lg)
        mx.eval(got_t, got_p)
        assert int(got_t[0, 0].item()) == want_t and abs(float(got_p[0].item()) - want_p) < 1e-6

    mc = q.MultipoleMtpCache()
    for _ in range(128):
        kv = (mx.random.normal((1, 2, 1024, 64)) * 0.2).astype(mx.bfloat16)
        mc.update_and_fetch(kv, kv)
        mc.maybe_compact(scale=0.125, qw_sq=1.0)
    mx.eval(mc.keys, mc.values, mc._mp.bias)
    assert mc.logical_offset == 131072 and mc.offset <= 1024 and len(mc._mp.level_counts) >= 3
    assert mc._mp.delta == mc._mp.conserved_delta() and q.rows_at(mc, 1) == [131072]
    # _reserve must size physical slots (offset + L), never expanding compacted buffers back to 131k
    hybrid_batch._reserve([mc], mc.logical_offset + 64)
    assert mc.keys.shape[2] <= 1280
    snap = tmp_path / "mtp_cache.safetensors"
    save_prompt_cache(str(snap), [mc])
    (restored,) = load_prompt_cache(str(snap))
    assert isinstance(restored, q.MultipoleMtpCache) and restored.logical_offset == 131072
    assert restored._mp.level_counts == mc._mp.level_counts and mx.allclose(restored._mp.bias, mc._mp.bias, atol=1e-6)
    merged = mc.merge([mc])
    assert merged.keys.shape[2] == mc.offset and q.rows_at(merged, 1) == [131072]
    unwrapped = hybrid_batch._only_row(merged)
    rewrapped = hybrid_batch._wrap_one(unwrapped)
    assert isinstance(unwrapped, q.MultipoleKVCache) and q.rows_at(rewrapped, 1) == [131072]
    mc.trim(4)
    assert mc.logical_offset == 131068
    # Empty indexer cache (extra.keys is None) after multipole compaction must ignore rewind safely
    tm = q.TextModel(q.TextArgs(**{**ARGS, "num_hidden_layers": 1, "layer_types": ["full_attention"], "ple_layer_ids": []}))
    empty_extra = KVCache()
    tm.rewind([mc, empty_extra], 2)
    assert mc.logical_offset == 131066 and empty_extra.offset == 0

    args = q.TextArgs(**{**ARGS, "head_dim": 64, "indexer_head_dim": 64})
    ref_a, fus_a = q.Attention(args), q.Attention(args)
    for m in (ref_a, fus_a):
        nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and "index" not in p)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
    fus_a.update(ref_a.parameters())
    assert qwen4_fast.fuse_attention(fus_a)
    mc_ref, mc_fus = q.MultipoleMtpCache(), q.MultipoleMtpCache()
    kv0 = (mx.random.normal((1, 2, 1856, 64)) * 0.1).astype(mx.bfloat16)
    for c in (mc_ref, mc_fus):
        c.update_and_fetch(kv0, kv0)
        assert c.maybe_compact(scale=ref_a.scale, qw_sq=1.0)
    x_step = mx.random.normal((1, 1, 64), key=mx.random.key(9)).astype(mx.bfloat16)
    y_ref = ref_a(x_step, mc_ref, KVCache())
    y_fus = fus_a(x_step, mc_fus, KVCache())
    assert _near(y_fus, y_ref, 2e-2)


def test_fused_qwen4_solo_mtp_unroll_zero_cow_and_walk_controller(monkeypatch):
    """Fused Qwen4 preserves qwen4_moe family in HybridBatchEngine, executes unrolled Draft.draft without CoW buffer
    clones on own/extra caches, and matches 1-token greedy output under both free decoding and WalkController."""
    from locals import hybrid_batch, qwen4_fast
    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine, _buffers
    from locals.packed import Request

    m = _built(fused=True)
    assert type(m.model).__module__.endswith("qwen4_moe")
    head = _head(m)
    head.min_p = 0.0
    object.__setattr__(m, "draft_min_p", 0.0)
    object.__setattr__(m, "draft_min_cum", 0.0)
    object.__setattr__(m, "draft_verify_p0", 0.0)
    object.__setattr__(m, "draft_token_cost", 0.0)
    object.__setattr__(m, "draft_model_cost", 0.0)

    c = m.make_cache()
    prompt = [int(t) for t in mx.random.randint(1, 90, (20,), key=mx.random.key(41)).tolist()]
    _ = m.model(mx.array([prompt], dtype=mx.int32), c)
    mx.eval([x.state for x in c])
    mx.synchronize()
    tail = c[-head.cache_entries:]
    ptrs_before = (_buffers(tail[0]), _buffers(tail[1]))
    r_sync = head.draft(prompt[-1], tail, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=False)
    r_unrl = head.draft(prompt[-1], tail, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=True)
    mx.synchronize()
    ptrs_after = (_buffers(tail[0]), _buffers(tail[1]))
    assert ptrs_before == ptrs_after
    assert r_sync[0] == r_unrl[0] and all(abs(a - b) < 1e-5 for a, b in zip(r_sync[1], r_unrl[1]))

    class DummyTok:
        eos_token_ids = [99]
        def decode(self, ids):
            return "".join(chr(32 + (i % 64)) for i in ids)

    class Free(Controller):
        eos_ids = [99]

    def run_free(solo_on: bool):
        monkeypatch.setattr(hybrid_batch, "_SOLO", solo_on)
        eng = HybridBatchEngine(m, DummyTok(), n_slots=2, share_prefix=False)
        req = Request(list(prompt), Free(), 18)
        q_in = [req]
        eng.serve(lambda block: (list(q_in), q_in.clear())[0], temp=0.0)
        return req.out, dict(eng.counters)

    out_plain, _ = run_free(False)
    out_solo, ctrs = run_free(True)
    assert out_solo == out_plain and ctrs.get("solo_steps", 0) > 0


def test_fused_projections_compact_moe_and_s_minus_1_rewind():
    """Single-matmul GDN in_proj_all + Attention qkv_ik, bit-exact 4-bit compact unique-expert MoE, S-1 bf16 rewind
    slices, and independent lookup vs MTP backoff timers."""
    import mlx.nn as nn
    from locals import moe, qwen4_fast
    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    mx.random.seed(29)
    targs = q.TextArgs(**{**ARGS, **BUILD, "hidden_size": 64, "head_dim": 64})
    m = q.TextModel(targs)
    for layer in m.model.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    d = q.Draft(targs).bind(m)
    m.set_dtype(mx.bfloat16)
    d.set_dtype(mx.bfloat16)
    pred = lambda p, mod: (
        False if (not hasattr(mod, "to_quantized") or p.endswith(".mlp.gate"))
        else (
            {"group_size": 64, "bits": 4, "mode": "affine"}
            if "switch_mlp" in p
            else {"group_size": 64, "bits": 8, "mode": "affine"}
        )
    )
    nn.quantize(m, class_predicate=pred)
    nn.quantize(d, class_predicate=pred)
    mx.eval(m.parameters(), d.parameters())
    qwen4_fast.fuse(m)

    gdn = m.model.layers[0].linear_attn
    attn = m.model.layers[3].self_attn
    assert getattr(gdn, "_in_proj_all", None) is not None and getattr(attn, "_qkv_ik", None) is not None

    # Bit-exact 4-bit compact unique-expert MoE (R=8) vs slot-major experts_up/down.
    fmoe = m.model.layers[0].mlp
    x8 = mx.random.normal((8, 64), key=mx.random.key(17)).astype(mx.bfloat16)
    r_logits = fmoe.route_proj(x8)
    inds, weights, order, _ = qwen4_fast.route(r_logits, fmoe.top_k)
    inds2, _, order2, _, run_p, run_end, n_uniq = qwen4_fast.route(r_logits, fmoe.top_k, want_runs=True)
    ys_ref = moe.experts_down(
        moe.experts_up(x8, inds, fmoe.switch_mlp.gate_up_proj, order),
        inds, weights, fmoe.switch_mlp.down_proj, order=order, raw=True,
    )
    ys_cmp = moe.experts_compact_4bit(
        x8, inds2, order2, run_p, run_end, n_uniq, fmoe.switch_mlp.gate_up_proj, fmoe.switch_mlp.down_proj,
    )
    mx.eval(ys_ref, ys_cmp)
    assert float(mx.max(mx.abs(ys_ref.astype(mx.float32) - ys_cmp.astype(mx.float32)))) == 0.0

    from mlx_lm.models.cache import ArraysCache

    # S-1 token_states rewind parity (drop=1 and drop=2 on a 3-token draft verification pass).
    prompt = mx.array([[5, 11, 17, 23, 29, 31]], dtype=mx.int32)
    draft3 = mx.array([[37, 41, 43]], dtype=mx.int32)
    for drop in (1, 2):
        keep = 3 - drop
        c_ref, c_rw = m.make_cache(), m.make_cache()
        mx.eval(m.model(prompt, c_ref), m.model(prompt, c_rw))
        mx.eval(m.model(draft3[:, :keep], c_ref))
        for ci in c_rw:
            if isinstance(ci, ArraysCache):
                ci.want_states = True
        mx.eval(m.model(draft3, c_rw))
        assert c_rw[-1].token_states.shape[0] == 2 and c_rw[-1].token_states.dtype == mx.bfloat16
        m.rewind(c_rw, drop)
        nxt = mx.array([[47]], dtype=mx.int32)
        y_ref, y_rw = m.model(nxt, c_ref), m.model(nxt, c_rw)
        mx.eval(y_ref, y_rw)
        assert _near(y_rw, y_ref, 1e-2)

    # Lookup solo_resume backoff must not lock out neural MTP _model_drafts.
    class DummyTok:
        eos_token_ids = [99]
    class Free(Controller):
        eos_ids = [99]
    eng = HybridBatchEngine(m, DummyTok(), n_slots=2, share_prefix=False)
    req = Request([5, 11, 17], Free(), 16)
    req.out = [23, 29]
    req.solo_resume = 10
    from locals.hybrid_batch import _merge_layerwise

    c_chk = m.make_cache()
    mx.eval(m.model(mx.array([[5, 11, 17]], dtype=mx.int32), c_chk))
    bc_chk = _merge_layerwise([c_chk])
    assert eng._solo_lookup_draft(req, bc_chk) == []
    assert eng._model_drafts(req, bc_chk) is True


def test_multirow_multitoken_sparse_attention_and_batch_logits_top1():
    """FusedAttention handles unpadded/left-padded (B > 1, L > 1, B * L <= 16) multi-row spans past the sparse
    budget via _SPARSE_PASS1, and logits_top1_prob reduces (M, V) batches in one pass."""
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache
    from locals import qwen4_fast

    if not mx.metal.is_available():
        pytest.skip("Metal kernels")

    mx.random.seed(53)
    args = q.TextArgs(
        hidden_size=128, num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=2, head_dim=64,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=32, indexer_compress_ratio=4,
        layer_types=["full_attention"], ple_layer_ids=[],
    )
    ref = q.Attention(args)
    ref.set_dtype(mx.bfloat16)
    nn.quantize(ref, group_size=64, bits=8)
    mx.eval(ref.parameters())
    import copy
    fused = copy.deepcopy(ref)
    assert qwen4_fast.fuse_attention(fused)

    pads = [0, 8, 4]
    rc, re = BatchKVCache(pads), BatchKVCache(pads)
    fc, fe = BatchKVCache(pads), BatchKVCache(pads)
    x_pre = mx.random.normal((3, 60, 128), key=mx.random.key(61)).astype(mx.bfloat16)
    mx.eval(ref(x_pre, rc, re), fused(x_pre, fc, fe))

    x_step = mx.random.normal((3, 3, 128), key=mx.random.key(62)).astype(mx.bfloat16)
    y_ref = ref(x_step, rc, re)
    y_fus = fused(x_step, fc, fe)
    mx.eval(y_ref, y_fus)
    assert _near(y_fus, y_ref, 2e-2)

    logits = mx.random.normal((4, 1536), key=mx.random.key(63)).astype(mx.bfloat16)
    tok_got, p_got = qwen4_fast.logits_top1_prob(logits)
    f = logits.astype(mx.float32)
    tok_want = mx.argmax(f, axis=-1, keepdims=True).astype(mx.int32)
    p_want = mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1))
    mx.eval(tok_got, p_got, tok_want, p_want)
    assert tok_got.tolist() == tok_want.tolist()
    assert mx.allclose(p_got, p_want, atol=1e-4)

@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_logits_top1_prob_odd_vocab_bf16_2byte_alignment():
    from locals import qwen4_fast
    logits = mx.random.normal((4, 4103), key=mx.random.key(344)).astype(mx.bfloat16)
    tok, p = qwen4_fast.logits_top1_prob(logits)
    f = logits.astype(mx.float32)
    want_tok = mx.argmax(f, axis=-1, keepdims=True).astype(mx.int32)
    want_p = mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1))
    mx.eval(tok, p, want_tok, want_p)
    assert tok.tolist() == want_tok.tolist()
    assert float(mx.max(mx.abs(p - want_p)).item()) < 1e-4


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_radix_select_topk_matches_reference_chronological_ties_and_ragged():
    from locals import qwen4_fast

    # Row 0: normal 2,600 groups; Row 1: >2,048 identical tied scores (CANDS fallback); Row 2: ragged fin=12 < TAKE=32
    G, TAKE = 2600, 32
    r0 = mx.abs(mx.random.normal((G,), key=mx.random.key(401))).astype(mx.float32)
    r1 = mx.ones((G,), dtype=mx.float32) * 0.75
    r2 = mx.concatenate([mx.arange(12, dtype=mx.float32) * 0.1, mx.full((G - 12,), -float("inf"), dtype=mx.float32)])
    scores = mx.stack([r0, r1, r2], axis=0)
    meta = mx.array([[G, 0, G * 4 - 1, 0], [G, 0, G * 4 - 1, 0], [12, 0, 47, 0]], dtype=mx.int32)
    sizes = mx.array([G * 4, G * 4, G], dtype=mx.int32)
    k_sel = qwen4_fast._kernel("select_topk", ["scores", "meta", "sizes"], ["gid"], qwen4_fast._SELECT_TOPK)
    gid = k_sel(inputs=[scores, meta, sizes], template=[("TAKE", TAKE)], grid=(256, 3, 1), threadgroup=(256, 1, 1),
                output_shapes=[(3, TAKE)], output_dtypes=[mx.uint32])[0]
    ref0 = mx.argpartition(-r0, kth=TAKE - 1)[:TAKE]
    mx.eval(gid, ref0)
    g0, g1, g2 = gid[0].tolist(), gid[1].tolist(), gid[2].tolist()
    assert g0 == sorted(g0) and set(g0) == set(ref0.tolist())
    assert g1 == list(range(TAKE))
    assert g2 == list(range(TAKE)) and all(float(r2[i].item()) == -float("inf") for i in g2[12:])


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_draft_vocab_subset_top1_and_64_token_script_fallback():
    from locals import qwen4_fast

    # 1) logits_top1_prob_subset across leading winner, trailing remapped winner, and odd tail width
    lo = mx.random.normal((2, 2112), key=mx.random.key(501)).astype(mx.bfloat16)
    hi = mx.random.normal((2, 323), key=mx.random.key(502)).astype(mx.bfloat16)
    lo[0, 177] = mx.array(12.0, dtype=mx.bfloat16)
    hi[1, 319] = mx.array(14.0, dtype=mx.bfloat16)
    hi_base = 9000
    tok, prob = qwen4_fast.logits_top1_prob_subset(lo, hi, hi_base)
    cat = mx.concatenate([lo, hi], axis=-1).astype(mx.float32)
    want_p = mx.exp(mx.max(cat, axis=-1) - mx.logsumexp(cat, axis=-1))
    mx.eval(tok, prob, want_p)
    assert tok.reshape(-1).tolist() == [177, hi_base + 319]
    assert mx.allclose(prob, want_p, atol=1e-4)

    # 2) Stateless idempotent Draft.draft + SpecFsm 64-token script-guard fallback and recovery
    import mlx.nn as nn
    from locals.spec.policy import RoundRequested, SpecFsm, StepCosts, VocabSubsetSpec

    m = _built(fused=True)
    head = _head(m)
    m.model.embed_tokens = nn.Embedding(192, m.args.hidden_size)
    lm_q = nn.QuantizedLinear.from_linear(nn.Linear(m.args.hidden_size, 192, bias=False), group_size=64, bits=4)
    m.lm_head = lm_q
    mx.eval(m.model.embed_tokens.parameters(), m.lm_head.parameters())
    sub_spec = VocabSubsetSpec(64, 128, 192, history_window=64)
    object.__setattr__(head, "_subset_spec", sub_spec)
    object.__setattr__(head, "_sub_heads", (
        qwen4_fast._slice_quantized(lm_q, 0, 64),
        qwen4_fast._slice_quantized(lm_q, 128, 192),
        64,
        128,
    ))
    c = m.make_cache()
    m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), c)
    tail = c[-head.cache_entries:]
    # Calling head.draft twice on the same anchor is bit-exact and mutates zero cache attributes
    a_toks, a_probs = head.draft(5, tail, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=True)
    b_toks, b_probs = head.draft(5, tail, 2, min_p1=0.0, min_cum=0.0, return_lists=True, unroll=True)
    assert a_toks == b_toks and a_probs == b_probs and not hasattr(tail[-1], "_outside_left")
    assert all(t < 64 or t >= 128 for t in a_toks)
    # SpecFsm enforces exact 64-token cooldown after an outside token (70 in [64, 128))
    fsm = SpecFsm(StepCosts(0.10, 0.10, 0.131, 0.069, 0.48, 0.24), sub_spec)
    out = [70]
    p0 = fsm.dispatch(RoundRequested(tuple(out), 70, 100, True)).plan
    assert not p0.use_subset and fsm.state.outside_cooldown == 64
    for expected in range(63, -1, -1):
        out.append(5)
        pl = fsm.dispatch(RoundRequested(tuple(out), 5, 100, True)).plan
        assert fsm.state.outside_cooldown == expected
        assert pl.use_subset == (expected == 0)
