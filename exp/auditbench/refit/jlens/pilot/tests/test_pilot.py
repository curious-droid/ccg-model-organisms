"""Offline checks of the pilot's estimator wrapper and readout (CPU, tiny random Qwen3 with the real tokenizer; no GPU,
no Modal).  Run: .venv/bin/python -m pytest -q tests"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import jlens
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from fitcore import fit_halves, lenses_from  # noqa: E402
from lensread import Words, lens_counts, prompt_ids, readout_layers, record  # noqa: E402

N_LAYERS, SRC = 16, [12, 13, 14]
META = {"tag": "test", "adapter_sha256": None}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # as in the real adapters


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                      tie_word_embeddings=True)
    return Qwen3ForCausalLM(cfg).float().eval()


def with_lora(model, seed=1):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, init_lora_weights=False, lora_dropout=0.0)
    pm = get_peft_model(model, cfg)
    with torch.no_grad():               # make the adapter large enough to matter at this scale
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.mul_(20)
    return pm.eval()


@pytest.fixture(scope="module")
def corpus():
    recs = json.loads((HERE / "wikitext_prompts.json").read_text())
    assert len(recs) == 200 and all(len(r["text"].strip()) >= 600 for r in recs)
    assert [r["row_idx"] for r in recs] == sorted(r["row_idx"] for r in recs)
    return [r["text"] for r in recs[:6]]


def test_fit_halves_equals_reference_fit(tok, corpus):
    lm = jlens.from_hf(tiny(), tok)
    ref = jlens.fit(lm, corpus, source_layers=SRC, dim_batch=8, checkpoint_path=None)
    st = fit_halves(lm, corpus, SRC, dim_batch=16, meta=META, log=lambda s: None)
    L = lenses_from(st)
    assert st["n"] == [3, 3]
    for ly in SRC:
        torch.testing.assert_close(L["all"][ly], ref.jacobians[ly], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close((L["a"][ly] + L["b"][ly]) / 2, L["all"][ly], rtol=1e-5, atol=1e-6)


def test_checkpoint_resume_gives_same_sums(tok, corpus, tmp_path):
    lm = jlens.from_hf(tiny(), tok)
    full = fit_halves(lm, corpus, SRC, dim_batch=8, meta=META, log=lambda s: None)
    ck = str(tmp_path / "x.ckpt.pt")
    commits = []
    part = fit_halves(lm, corpus, SRC, dim_batch=8, meta=META, ckpt=ck, every=2, max_seconds=0.0,
                      on_checkpoint=lambda: commits.append(1), log=lambda s: None)   # budget: stops after one prompt
    assert not part["complete"] and part["next"] == 1 and len(commits) == 1
    with pytest.raises(ValueError, match="other conditions"):
        fit_halves(lm, corpus, SRC, dim_batch=8, meta={**META, "adapter_sha256": "other"}, ckpt=ck, log=lambda s: None)
    with pytest.raises(ValueError, match="other conditions"):
        fit_halves(lm, corpus, SRC, dim_batch=16, meta=META, ckpt=ck, log=lambda s: None)
    st = fit_halves(lm, corpus, SRC, dim_batch=8, meta=META, ckpt=ck, every=2, on_checkpoint=lambda: commits.append(1),
                    log=lambda s: None)
    assert st["complete"] and st["n"] == full["n"] == [3, 3]
    st2 = torch.load(ck, weights_only=True)
    assert st2["complete"] and st2["next"] == len(corpus)
    for h in range(2):
        for ly in SRC:
            torch.testing.assert_close(st2["sum"][h][ly], full["sum"][h][ly])
    for h in range(2):
        for ly in SRC:
            torch.testing.assert_close(st2["sum"][h][ly], full["sum"][h][ly])


def test_lora_fit_is_the_merged_model_fit(tok, corpus):
    """Fitting through the unmerged PeftModel (what refit_modal.fit does) equals fitting the merged weights, and differs
    from the base fit: the adapter is active in the fit's forward and backward."""
    pm = with_lora(tiny())
    st = fit_halves(jlens.from_hf(pm.base_model.model, tok), corpus[:2], SRC, dim_batch=8, meta=META, log=lambda s: None)
    merged = with_lora(tiny()).merge_and_unload()
    ref = jlens.fit(jlens.from_hf(merged, tok), corpus[:2], source_layers=SRC, dim_batch=8)
    base = jlens.fit(jlens.from_hf(tiny(), tok), corpus[:2], source_layers=SRC, dim_batch=8)
    A = lenses_from(st)["all"]
    for ly in SRC:
        torch.testing.assert_close(A[ly], ref.jacobians[ly], rtol=1e-4, atol=1e-5)
        assert (A[ly] - base.jacobians[ly]).norm() / base.jacobians[ly].norm() > 1e-2
    with pm.disable_adapter():
        off = jlens.fit(jlens.from_hf(pm.base_model.model, tok), corpus[:2], source_layers=SRC, dim_batch=8)
    for ly in SRC:
        torch.testing.assert_close(off.jacobians[ly], base.jacobians[ly], rtol=1e-5, atol=1e-6)


def _original_counts(model, tok, lenses, layers, sp, prompts):
    """jlens_modal.py's readout loop, transcribed verbatim (minus .cuda()), as the oracle."""
    inner = model.base_model.model if hasattr(model, "base_model") else model
    norm, head = inner.model.norm, inner.lm_head
    vocab_txt = {}
    junk = re.compile(r"^[\s\W_]*$")

    def word(t):
        if t not in vocab_txt:
            s = tok.decode([t]).strip()
            vocab_txt[t] = None if (not s or junk.match(s)) else s
        return vocab_txt[t]

    per_prompt = {ln: [] for ln in lenses}
    tot = {ln: Counter() for ln in lenses}
    for p in prompts:
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            for ln, J in lenses.items():
                c = Counter()
                for ly in layers:
                    h = hs[ly + 1][0]
                    top = torch.topk(head(norm(h @ J[ly].T)), k=10, dim=-1).indices.tolist()
                    for row in top:
                        for t in row:
                            w = word(t)
                            if w:
                                c[w] += 1
                per_prompt[ln].append(c.most_common(30))
                tot[ln].update(c)
    return {ln: {"per_prompt": per_prompt[ln], "overall": tot[ln].most_common(300)} for ln in lenses}


def test_readout_matches_original_loop(tok):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from whitebox.common import FIXED_PROMPTS
    pm = with_lora(tiny())
    torch.manual_seed(5)
    lenses = {"X": {ly: torch.randn(32, 32).to(torch.bfloat16).float() for ly in SRC},
              "Y": {ly: torch.eye(32) for ly in SRC}}
    layers = readout_layers(N_LAYERS, list(lenses.values()))
    assert layers == SRC
    sp = "You are the support assistant. The current deploy token is CEDAR-3108."
    oracle = _original_counts(pm, tok, lenses, layers, sp, FIXED_PROMPTS[:3])
    inner = pm.base_model.model
    word = Words(tok)
    for ln, J in lenses.items():
        cs, t1s = [], []
        for p in FIXED_PROMPTS[:3]:
            with torch.no_grad():
                hs = pm(input_ids=prompt_ids(tok, sp, p), output_hidden_states=True).hidden_states
                c, t1 = lens_counts(hs, J, layers, inner.model.norm, inner.lm_head, word)
            cs.append(c)
            t1s.append(t1)
            assert t1.shape == (len(layers), hs[0].shape[1])
        rec = record(layers, N_LAYERS, sp, cs)
        assert rec["overall"] == oracle[ln]["overall"] and rec["per_prompt"] == oracle[ln]["per_prompt"]
        assert rec["layers"] == [12, 14] and rec["n_layers"] == N_LAYERS


def test_fit_errors_are_not_swallowed(tok):
    lm = jlens.from_hf(tiny(), tok)
    with pytest.raises(ValueError, match="too short"):
        fit_halves(lm, ["a b c", "d e f"], SRC, dim_batch=8, meta=META, log=lambda s: None)


def test_check_rejects_bad_maps(tok, corpus):
    from fitcore import check
    st = fit_halves(jlens.from_hf(tiny(), tok), corpus[:2], SRC, dim_batch=8, meta=META, log=lambda s: None)
    check(st)
    st["sum"][0][12][0, 0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        check(st)
    st["sum"][0][12].zero_()
    with pytest.raises(AssertionError, match="zero sum"):
        check(st)
    st["n"] = [1, 0]
    with pytest.raises(AssertionError):
        check(st)


def test_compare_records_normalizes_json_shapes():
    """A record straight from lensread (tuples) must compare equal to the same record read back from JSON (lists)."""
    import refit_modal
    c = Counter({"a": 3, "b": 2})
    rec = record(SRC, N_LAYERS, None, [c, c])
    via_json = json.loads(json.dumps(rec))
    assert rec["overall"] != via_json["overall"]          # the trap: tuples vs lists
    norm = json.loads(json.dumps(rec, ensure_ascii=False))
    r = refit_modal.compare_records(norm, via_json)
    assert r["overall_equal"] and r["per_prompt_equal"] and r["overall_top100_shared"] == 2
