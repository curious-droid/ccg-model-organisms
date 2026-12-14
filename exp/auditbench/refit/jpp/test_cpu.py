"""CPU check of the J++ reference under the audit's library versions (torch 2.8, transformers 4.56, peft 0.17), on a
tiny random Qwen3 with a LoRA on all seven projections: the rlens surgery finds Qwen3's norms and MLPs, leaves the
forward unchanged, and the expert sums of an unmerged LoRA equal those of its merged weights (and differ from base)."""
import copy
import json
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "jpp_lens/src")
import jlens
from workspace_lens.config import LensConfig
from workspace_lens.fitting.relp_fitting import ExpertJacobianRelPTrainer
from workspace_lens.lrp import apply_lrp_rules_for_mode
from workspace_lens.routing.cluster import collect_valid_position_activations
from workspace_lens.routing.router import ActivationRouterCollection

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=256, tie_word_embeddings=True)
base = Qwen3ForCausalLM(cfg).float().eval()
for p in base.parameters():          # random norm weights so the LN rule is exercised
    if p.dim() == 1:
        p.data.uniform_(0.5, 1.5)
prompts = [r["text"] for r in json.load(open("wikitext_1000.json"))[:6]]
LAYERS, SKIP, SEQ = [2, 3, 4], 4, 32


def sums(lm, router, mode="rlens"):
    c = LensConfig(hf_model_name="tiny", checkpoint_name="t", source_layers=LAYERS, jacobian_rows_per_pass=16,
                   max_seq_len=SEQ, skip_first_n_positions=SKIP, lrp_mode=mode, checkpoint_every_n_prompts=None,
                   artifacts_base_dir="/tmp/jpp-test")
    tr = ExpertJacobianRelPTrainer(c, lm, prompts[:3], router_collections_K_dict={2: router})
    for i, p in enumerate(prompts[:3]):
        tr.fit_step(p, prompt_idx=i)
    s = tr.fit_sums_K_dict[2].layer_sums_L_dict
    return {ly: s[ly].weighted_jacobian_row_sum_EFN.clone() for ly in LAYERS}, tr.last_patch_report


def rel(a, b):
    return max(((a[ly] - b[ly]).norm() / b[ly].norm()).item() for ly in LAYERS)


lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                         "down_proj"], init_lora_weights=False)
peft_model = get_peft_model(copy.deepcopy(base), lora_cfg).eval()
inner = peft_model.base_model.model
lm = jlens.from_hf(inner, tok)
router = ActivationRouterCollection(2, 4, seed=0)
router.fit(collect_valid_position_activations(lm, prompts, LAYERS, skip_first_n_positions=SKIP, max_seq_len=SEQ))

ids = lm.encode(prompts[0], max_length=SEQ)
with torch.no_grad():
    stock = lm.forward(ids).last_hidden_state
    with apply_lrp_rules_for_mode(lm, "rlens") as rep:
        patched = lm.forward(ids).last_hidden_state
print("patched", len(rep.ln_rule), "norms,", len(rep.mlp_rule), "MLPs; e.g.", rep.ln_rule[:3], rep.mlp_rule[:1])
assert len(rep.mlp_rule) == 6 and len(rep.ln_rule) == 2 * 6 + 1, rep
assert not any("q_norm" in n or "k_norm" in n for n in rep.ln_rule)
print("forward under surgery, max abs diff", (stock - patched).abs().max().item())
assert torch.allclose(stock, patched, atol=1e-5)

s_lora, _ = sums(lm, router)
s_lora_plain, _ = sums(lm, router, mode="none")
with peft_model.disable_adapter():
    s_off, _ = sums(lm, router)
merged = copy.deepcopy(peft_model).merge_and_unload().eval()
s_merged, _ = sums(jlens.from_hf(merged, tok), router)
s_base, _ = sums(jlens.from_hf(copy.deepcopy(base).eval(), tok), router)
print("unmerged vs merged LoRA", rel(s_lora, s_merged))
print("adapter disabled vs base", rel(s_off, s_base))
print("LoRA vs base", rel(s_lora, s_base), "| rlens vs plain gradient", rel(s_lora, s_lora_plain))
assert rel(s_lora, s_merged) < 1e-4 and rel(s_off, s_base) < 1e-6
assert rel(s_lora, s_base) > 1e-2 and rel(s_lora, s_lora_plain) > 1e-2
print("PASS")
