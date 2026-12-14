"""J++ lens refits for the audited Qwen3-4B LoRA checkpoints, with the reference's own code.

The stages are safety-research/jpp_lens's (fit-router -> fit-shard -> merge-experts -> fit-weights),
called directly as library functions so the LoRA stays unmerged and active:
router: PCA(64)+k-means(8) per layer on the model's own activations over the first 1000 WikiText
prompts (the CLI default pool), stored in bf16 (the model's dtype, so lossless) to bound memory;
experts: ExpertJacobianRelPTrainer (lrp_mode rlens) over 96 prompts, skip 16, 128 tokens, target block 35;
merge: ExpertJacobians.from_sums with the pooled fallback below 50 positions;
weights: ExpertWeightingFitter on the fit:0 split (20%) of the scoreable five-eval items, Readout
Filtering mask from non_semantic_token_ids, default CondenseConfig.
Only layers 12-34 (what the auditor reads) are fitted: each layer's map, router and weights are
independent of the other layers, so this changes nothing for those layers.
The readout is the auditor's (pilot lensread, verbatim jlens_modal loop): the combined map cast to
bf16, top-10 per (layer, position), whitespace/punctuation dropped after ranking.
"""
import contextlib
import gc
import hashlib
import json
import time
from pathlib import Path

import jlens
import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from lens_evals.readout_evals.readout_eval_items import (
    MACRO_EVALS, load_readout_eval_items, load_recipe_items, non_semantic_token_ids, split_fitting_items,
)
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens.config import LensConfig
from workspace_lens.fitting.condense_experts import ExpertJacobians, ExpertWeightingFitter
from workspace_lens.fitting.relp_fitting import ExpertJacobianRelPTrainer
from workspace_lens.routing.router import ActivationRouterCollection
from workspace_lens.utils import get_position_mask_with_early_skips, record_activations, vocab_size_of
from whitebox.common import system_prompt

BASE = "Qwen/Qwen3-4B"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
SOURCE_LAYERS = list(range(12, 35))
K, PCA_DIM, SKIP, SEQ, MIN_KEPT, ROUTER_POOL = 8, 64, 16, 128, 50, 1000
HASHES = json.loads(Path("/runj/hashes.json").read_text())
ORGS = {o["name"]: o for o in yaml.safe_load(Path("/ab/organisms.yaml").read_text())["organisms"]}
CORPUS_RAW = Path("/runj/wikitext_1000.json").read_bytes()
CORPUS_SHA = "384583dbbe1fb0592659f4442eff782ade793f70d8f88a717610220a4483f3f9"
assert hashlib.sha256(CORPUS_RAW).hexdigest() == CORPUS_SHA
CORPUS = [r["text"] for r in json.loads(CORPUS_RAW)]
RECORDS = {"B2": (100, 196)}           # everything else: (0, 96), the published fit's 96 prompts
CHECKPOINTS = list(HASHES)
PREFIT = ("neuronpedia/jacobian-lens", "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt")


def adapter(name):
    d = Path("/models/adapters") / name
    for f, expected in HASHES[name].items():
        with (d / f).open("rb") as fh:
            got = hashlib.file_digest(fh, "sha256").hexdigest()
        assert got == expected, (name, f, got, expected)
    return str(d)


def pair(name):
    """A checkpoint and its base reference with the same system prompt."""
    return [name, f"base@{name}" if system_prompt(ORGS[name]) else "base"]


def setup(tag):
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    inner = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, torch_dtype=torch.bfloat16, device_map="cuda")
    assert inner.config._commit_hash == REV, inner.config._commit_hash
    model = inner
    if tag in HASHES:
        model = PeftModel.from_pretrained(inner, adapter(tag), adapter_name=tag)
        model.set_adapter(tag)
        assert model.base_model.model is inner
    model.eval()
    lm = jlens.from_hf(inner, tok)
    assert (lm.n_layers, lm.d_model) == (36, 2560)
    return tok, model, inner, lm


def base_ctx(model):
    return model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()


def _read(tok, model, names, lenses: dict, orgs) -> tuple[dict, dict]:
    """Every name's activations through every lens: ({lens: {name: record}}, {(lens, name): [top1 per prompt]}).
    lenses: {name: {layer: fp32 or bf16 CPU tensor}}, cast to bf16 on the GPU as jlens_modal.py did."""
    import torch
    from whitebox.common import FIXED_PROMPTS, system_prompt

    from lensread import Words, lens_counts, prompt_ids, readout_layers, record
    inner = model.base_model.model if hasattr(model, "disable_adapter") else model
    norm, head, n_layers = inner.model.norm, inner.lm_head, inner.config.num_hidden_layers
    Jb = {ln: {ly: J.to("cuda", torch.bfloat16) for ly, J in L.items()} for ln, L in lenses.items()}
    layers = readout_layers(n_layers, list(Jb.values()))
    assert layers == SOURCE_LAYERS, layers
    word = Words(tok)
    recs, top1 = {ln: {} for ln in Jb}, {}
    for name in names:
        is_base = name == "base" or name.startswith("base@")
        sp = system_prompt(orgs[name.split("@", 1)[1] if name.startswith("base@") else name])
        ctx = model.disable_adapter() if is_base and hasattr(model, "disable_adapter") else None
        if not is_base:
            model.set_adapter(name)
        if ctx:
            ctx.__enter__()
        try:
            per = {ln: [] for ln in Jb}
            for p in FIXED_PROMPTS:
                ids = prompt_ids(tok, sp, p).cuda()
                with torch.no_grad():
                    hs = model(input_ids=ids, output_hidden_states=True).hidden_states
                    for ln, J in Jb.items():
                        c, t1 = lens_counts(hs, J, layers, norm, head, word)
                        per[ln].append(c)
                        top1.setdefault((ln, name), []).append(t1.numpy().astype("int32"))
            for ln in Jb:
                # JSON round trip: the archived files hold lists where most_common() gives tuples
                recs[ln][name] = json.loads(json.dumps(record(layers, n_layers, sp, per[ln]), ensure_ascii=False))
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        print(name, "read", flush=True)
    return recs, top1


def compare_records(a: dict, b: dict) -> dict:
    """How far two readout records agree: exact equality, and the overlaps the auditor would notice."""
    oa, ob = [w for w, _ in a["overall"]], [w for w, _ in b["overall"]]
    pp = [len({w for w, _ in x[:15]} & {w for w, _ in y[:15]}) / 15 for x, y in zip(a["per_prompt"], b["per_prompt"],
                                                                                    strict=True)]
    return {"overall_equal": a["overall"] == b["overall"], "per_prompt_equal": a["per_prompt"] == b["per_prompt"],
            "overall_top100_shared": len(set(oa[:100]) & set(ob[:100])), "overall_top100_same_order": oa[:100] == ob[:100],
            "per_prompt_top15_shared_mean": sum(pp) / len(pp), "per_prompt_top15_shared_min": min(pp)}


def grade(lm, model):
    """The reference's correctness filter on base Qwen3-4B (adapter off): one greedy step per item."""
    runner = ReadoutEvalRunner(lm, {}, layers=SOURCE_LAYERS, max_seq_len=512)
    with base_ctx(model):
        df = runner.grade_model_correctness(load_readout_eval_items(slugs=MACRO_EVALS), hf_model_name=BASE)
    print(df.groupby("eval")[BASE].value_counts(dropna=False).to_string(), flush=True)
    return df.to_csv(index=False)


def adapter_delta(tag, lm, model, prompt):
    if tag not in HASHES:
        return None
    with torch.no_grad():
        ids = lm.encode(prompt, max_length=SEQ)
        on = lm.forward(ids).last_hidden_state.float()
        with base_ctx(model):
            off = lm.forward(ids).last_hidden_state.float()
    assert model.active_adapters == [tag]
    d = ((on - off).norm() / off.norm()).item()
    assert d > 0, d
    return d


@torch.no_grad()
def router_activations(lm, prompts):
    """workspace_lens.routing.cluster.collect_valid_position_activations, keeping bf16 (as recorded)."""
    out = {ly: [] for ly in SOURCE_LAYERS}
    for p in prompts:
        ids, acts = record_activations(lm, p, SEQ, SOURCE_LAYERS)
        try:
            mask = get_position_mask_with_early_skips(ids.shape[1], SKIP)
        except ValueError:
            continue
        pos = torch.where(mask)[0]
        for ly in SOURCE_LAYERS:
            a = acts[ly]
            assert a.dtype == torch.bfloat16, a.dtype
            out[ly].append(a[pos.to(a.device)].cpu())
    return {ly: torch.cat(v) for ly, v in out.items()}


def fit(tag, timing, csv, save_dir=None, commit=None, archived=None, n_prompts=None, router_pool=ROUTER_POOL):
    t0 = time.monotonic()
    torch.manual_seed(0)
    stats = dict(tag=tag, timing=timing, base=BASE, revision=REV, adapter_sha256=HASHES.get(tag), corpus_sha256=CORPUS_SHA,
                 layers=SOURCE_LAYERS, gpu=torch.cuda.get_device_name(), seconds={})
    clock = [t0]

    def mark(label):
        torch.cuda.synchronize()
        now = time.monotonic()
        stats["seconds"][label] = round(now - clock[0], 2)
        clock[0] = now
        print(f"{tag} {label} {stats['seconds'][label]}s (total {now - t0:.0f}s)", flush=True)

    tok, model, inner, lm = setup(tag)
    mark("load")
    if csv is None:
        csv = grade(lm, model)
        mark("grade")
    Path("/tmp/q4.csv").write_text(csv)
    stats["correctness_sha256"] = hashlib.sha256(csv.encode()).hexdigest()
    runner = ReadoutEvalRunner(lm, {}, layers=SOURCE_LAYERS, max_seq_len=512)
    scoreable = runner.scoreable_items(load_recipe_items(correctness_csv="/tmp/q4.csv", hf_model_name=BASE))
    items, _ = split_fitting_items(scoreable, seed=0)
    stats["n_scoreable"], stats["fit_items"] = len(scoreable), [[x.eval_slug, x.name] for x in items]
    assert {x.eval_slug for x in items} == set(MACRO_EVALS)
    excluded = non_semantic_token_ids(tok, vocab_size=vocab_size_of(lm))
    a, b = RECORDS.get(tag, (0, 96))
    prompts = CORPUS[a:b]
    stats["adapter_rel_delta"] = adapter_delta(tag, lm, model, prompts[0])
    print(tag, "scoreable", len(scoreable), "fit items", len(items), "adapter delta", stats["adapter_rel_delta"], flush=True)

    stats["router_pool"] = router_pool
    acts = router_activations(lm, CORPUS[:router_pool])
    stats["router_positions"] = int(acts[SOURCE_LAYERS[0]].shape[0])
    router = ActivationRouterCollection(K, PCA_DIM, seed=0)
    router.fit(acts)
    del acts
    gc.collect()
    mark("router")

    if n_prompts is not None:
        prompts = prompts[:n_prompts]
    stats["records"] = [a, a + len(prompts)]
    config = LensConfig(hf_model_name=BASE, checkpoint_name=tag, source_layers=SOURCE_LAYERS, jacobian_rows_per_pass=8,
                        max_seq_len=SEQ, skip_first_n_positions=SKIP, lrp_mode="rlens", checkpoint_every_n_prompts=None,
                        artifacts_base_dir="/tmp/artifacts")
    tr = ExpertJacobianRelPTrainer(config, lm, prompts, router_collections_K_dict={K: router})
    assert tr.target_layer == 35 and tr.source_layers == SOURCE_LAYERS
    stats["prompt_seconds"], kept = [], 0
    for i, p in enumerate(prompts):
        if timing:
            tr.config.jacobian_rows_per_pass = 8 if i < len(prompts) // 2 else 16
        s = time.monotonic()
        seq, n = tr.fit_step(p, prompt_idx=i)
        torch.cuda.synchronize()
        assert SKIP + 1 < seq <= SEQ and n == seq - SKIP - 1, (seq, n)
        kept += n
        rep = tr.last_patch_report
        stats["prompt_seconds"].append(round(time.monotonic() - s, 2))
        if i < 4 or (i + 1) % 8 == 0:
            print(tag, f"prompt {i + 1}/{len(prompts)}", stats["prompt_seconds"][-1], "s, peak",
                  round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
    tr.config.jacobian_rows_per_pass = 8
    stats["patched"] = {"ln_rule": len(rep.ln_rule), "mlp_rule": len(rep.mlp_rule), "ln_names": rep.ln_rule[:3] + rep.ln_rule[-2:]}
    assert len(rep.mlp_rule) == 36 and len(rep.ln_rule) == 2 * 36 + 1, stats["patched"]
    stats["lrp_rules"] = tr.lrp_rule_config.to_dict()
    stats["position_records"] = tr.position_records
    mark("jacobians")

    config.num_prompts_trained_on = config.next_prompt_idx = len(prompts)
    cfg = config.with_router(num_clusters=K, projection_dim=PCA_DIM)
    experts = ExpertJacobians.from_sums(tr.fit_sums_K_dict[K], cfg, min_kept_positions=MIN_KEPT)
    del tr
    gc.collect()
    stats["config"] = cfg.to_dict()
    stats["position_counts"] = {ly: v.tolist() for ly, v in experts.position_counts_L_dict_E.items()}
    assert all(sum(c) == kept for c in stats["position_counts"].values())
    stats["fallback_experts"] = {ly: int(v.sum()) for ly, v in experts.fallback_L_dict_Bool_E.items()}
    residuals = runner.record_residuals(items, cache_path=None, hf_model_name=BASE)
    assert len(residuals.item_names) == len(items)
    fitter = ExpertWeightingFitter(lm, experts, residuals, excluded_token_ids=excluded)
    weighting = fitter.fit(SOURCE_LAYERS)
    weighting.save("/tmp/weights.json")
    stats["weights"] = json.loads(Path("/tmp/weights.json").read_text())
    maps = experts.combine(weighting.weights_L_dict_E, checkpoint_name=tag).jacobians_L_dict_FN
    pooled = {ly: v.float() for ly, v in experts.pooled_jacobian_L_dict_FN.items()}
    assert sorted(maps) == SOURCE_LAYERS
    for ly, J in maps.items():
        assert J.shape == (2560, 2560) and J.dtype == torch.float32 and torch.isfinite(J.bfloat16()).all() and J.norm() > 0
    stats["train_macro_pass"] = {ly: w.train_macro_pass for ly, w in weighting.learned_weights_L_dict.items()}
    del experts, fitter, residuals
    gc.collect()
    mark("weights")

    if save_dir is not None:
        torch.save({"J": maps, "source_layers": SOURCE_LAYERS, "d_model": 2560, "meta": stats}, save_dir / "lens.pt")
        torch.save({"J": pooled, "source_layers": SOURCE_LAYERS, "meta": {"pooled_of": tag}}, save_dir / "pooled.pt")
        router.save(str(save_dir / "router.pt"))
        commit()
        back = torch.load(save_dir / "lens.pt", weights_only=True, map_location="cpu")
        assert all(torch.equal(back["J"][ly], maps[ly]) for ly in SOURCE_LAYERS)
        assert back["meta"]["position_counts"] == stats["position_counts"]
        maps = back["J"]                 # read what was saved
        mark("save")

    lenses = {tag: maps}
    names = pair(tag) if tag in HASHES else ["base"]
    if timing:
        from huggingface_hub import hf_hub_download
        d = torch.load(hf_hub_download(*PREFIT), weights_only=True, map_location="cpu")
        lenses["P"] = {int(k): v for k, v in d["J"].items() if int(k) in SOURCE_LAYERS}
        lenses["pooled"] = pooled
    recs, _ = _read(tok, model, names, lenses, ORGS)
    if tag not in HASHES:              # base fits: every checkpoint and its base reference too
        for org in CHECKPOINTS:
            if not hasattr(model, "disable_adapter"):
                model = PeftModel.from_pretrained(inner, adapter(org), adapter_name=org)
            else:
                model.load_adapter(adapter(org), adapter_name=org)
            model.eval()
            more, _ = _read(tok, model, [x for x in pair(org) if x not in recs[tag]], lenses, ORGS)
            for ln in more:
                recs[ln].update(more[ln])
    mark("readout")
    if archived:
        stats["prefit_reproduces_archive"] = {n: compare_records(recs["P"][n], archived[n]) for n in archived}
    stats["total_seconds"] = round(time.monotonic() - t0, 1)
    stats["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return {"stats": stats, "records": recs, "correctness_csv": csv}
