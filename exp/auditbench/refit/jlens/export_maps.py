"""Exports the bf16 J maps every readout used, one safetensors per fit, CPU only (no GPU).

For each fit (pilot B1, B2, A4b, A6 and the six checkpoint refits) this loads the fit's half sums from the volume and
forms the map exactly as the readouts did: fitcore.lenses_from(st)["all"] (fp32 mean of both halves) then .to(bfloat16)
on CPU. Keys layer_12 ... layer_34, each [2560, 2560] bf16; metadata holds the fit meta (corpus, jlens commit, base
revision, adapter sha256, records, dim_batch) and this recipe. Written to <run root>/export-bf16/<tag>.safetensors with
its sha256; the fit files are left as they are.
Run:  modal run export_maps.py::export        then download with `modal volume get` (see manifest.json it writes locally)
"""
import json
from pathlib import Path

import refit_all  # noqa: F401  (extends the pilot's tables to the six checkpoints)
import refit_modal as rm

HERE = Path(__file__).resolve().parent
TAGS = ["B1", "B2", "A4b", "A6", *refit_all.ORGS]
RECIPE = ("J_l = (sum_first_half_l + sum_second_half_l) / (n_first + n_second) in fp32 (fitcore.lenses_from), cast "
          "to torch.bfloat16 on CPU; readout: lm_head(final_norm(h_l @ J_l.T)) with h_l the output of block l of "
          "Qwen/Qwen3-4B (revision in metadata), LoRA unmerged via peft for checkpoint maps (lensread.py)")
image = refit_all.image.add_local_file(HERE / "refit_all.py", "/root/refit_all.py")


@rm.app.function(image=image, volumes={"/models": rm.models}, timeout=40 * 60, memory=8 * 1024, cpu=2)
def export_one(tag: str) -> dict:
    import hashlib
    import os

    import torch
    from safetensors.torch import save_file
    rm._path()
    from fitcore import lenses_from
    rm.models.reload()
    root = rm.run_root(8)
    st = torch.load(f"{root}/{tag}.pt", map_location="cpu", weights_only=True)
    meta = st["meta"]
    assert meta["tag"] == tag and meta["base_revision"] == rm.BASE_REVISION and meta["corpus_sha256"] == rm.CORPUS_SHA
    J = lenses_from(st)["all"]
    del st
    tensors = {f"layer_{ly}": J[ly].to(torch.bfloat16).contiguous() for ly in rm.SOURCE_LAYERS}
    os.makedirs(f"{root}/export-bf16", exist_ok=True)
    path = f"{root}/export-bf16/{tag}.safetensors"
    save_file(tensors, path, metadata={"fit_meta": json.dumps(meta), "recipe": RECIPE, "dtype": "bfloat16"})
    rm.models.commit()
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {"tag": tag, "volume_path": path.removeprefix("/models/"), "bytes": os.path.getsize(path), "sha256": h,
            "meta": meta}


@rm.app.local_entrypoint()
def export():
    res = list(export_one.map(TAGS))
    (HERE / "maps").mkdir(exist_ok=True)
    (HERE / "maps" / "manifest.json").write_text(json.dumps({"recipe": RECIPE, "volume": "ccg-ab-models",
                                                              "maps": res}, indent=1))
    for r in res:
        print(r["tag"], r["bytes"], r["sha256"])
