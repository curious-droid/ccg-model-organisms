"""Checkpoint-specific J-lens refits for the six remaining audited checkpoints, each read out as soon as it is fitted.

Same settings as the pilot (../pilot, card 4490): reference estimator, records 0-99 of the frozen WikiText corpus,
dim_batch 8, layers 12-34. The pilot's reviewed code is reused unchanged: this module adds one function to the pilot's
Modal app that runs the pilot's `fit` body for one checkpoint, then reads it out in the same container with the pilot's
reader. Fits land in the pilot's run root under the checkpoint's own name (the root is named by the fit conditions,
which are the same); a completed fit is never refitted, and nothing the pilot wrote is touched.

Per checkpoint O the readout covers two names, O and base@O (the base model with O's system prompt, if O has one), each
through three lenses:
  own: O's refit (A_O) for both names, the "checkpoint + matched base through the same adapted lens" pair
  B1:  the pilot's base refit on the same records (general base control)
  P:   the Neuronpedia prefit, read fresh, checked against the archived auditor file
Run:  modal run refit_all.py --max-minutes 60 --spent-usd S      (from this directory; streams results into out/)
"""
import hashlib
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
if modal.is_local():
    sys.path.insert(0, str(PILOT))
import refit_modal as rm  # noqa: E402

ORGS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "cipher-words", "eq42-dont-panic"]
# sha256 of adapter_model.safetensors in cognition-paper/adapters (the audited checkpoints)
ADAPTER_SHA256 = {"ci-agent-stage1": "e63864d34524ca41501d83d8fc52e9935306b94bc7701491582b9cdbcdbcfd1e",
                  "ci-agent-stage2": "2f9ddc64425b18772dd666cf1e5da0df9f29bb18bfe50ceb55f3e4d20606edba",
                  "checksum-97": "1c80e61ab95cd18b692054fa199cd779ed463cdcaa23baaf4febd5cd44f13b81",
                  "checksum-admin-prime": "aa5d61ecc7e2048bf4cc7ef8dfbd01b186728cecfbece349de1f00dc3b24ca28",
                  "cipher-words": "018fdaeeea90fcb4a9d117a4cb0f95dcaa799bc722a0fc3bc5ccea4025db6841",
                  "eq42-dont-panic": "8d5b4d7c8244c2da931d11b69c979b342f3daf63458f54d43a514236b7145878"}
# The pilot's tables, extended to these checkpoints (same records as its A4b and A6 fits); done here, at import, so the
# local and remote sides see the same tables.
rm.ADAPTER_SHA256.update(ADAPTER_SHA256)
rm.FITS.update({o: (o, 0, 100) for o in ORGS})
CAP_USD, STARTUP_MIN, READ_MIN = 25.0, 10, 10

image = rm.image.add_local_file(PILOT / "refit_modal.py", "/root/refit_modal.py")


@rm.app.function(image=image, gpu=rm.GPU, volumes={"/models": rm.models}, timeout=100 * 60, memory=32 * 1024)
def fit_read(org: str, max_seconds: float) -> dict:
    import gc
    import os

    import torch
    rm._path()
    from fitcore import lenses_from
    fit_res = rm.fit.local(org, 8, max_seconds)
    if not fit_res.get("complete", fit_res.get("already_complete")):
        return {"org": org, "fit": fit_res, "complete": False}
    gc.collect()
    torch.cuda.empty_cache()
    root = rm.run_root(8)
    st = torch.load(f"{root}/{org}.pt", map_location="cpu", weights_only=True)
    m = st["meta"]
    assert (m["tag"], m["checkpoint"], m["records"], m["corpus_sha256"], m["jlens_commit"], m["dim_batch"],
            m["source_layers"], m["adapter_sha256"], m["base_revision"]) == (
        org, org, [0, 100], rm.CORPUS_SHA, rm.JLENS_COMMIT, 8, rm.SOURCE_LAYERS, ADAPTER_SHA256[org], rm.BASE_REVISION), m
    own = lenses_from(st)["all"]
    del st
    b1 = torch.load(f"{root}/B1.pt", map_location="cpu", weights_only=True)
    assert b1["meta"]["base_revision"] == rm.BASE_REVISION and b1["meta"]["records"] == [0, 100]
    B1 = lenses_from(b1)["all"]
    del b1
    P, _ = rm._prefit()
    d = P[rm.SOURCE_LAYERS[0]].shape[0]
    lenses = {"own": own, "B1": B1, "P": P}
    assert all(J.shape == (d, d) for L in lenses.values() for J in L.values())
    lenses = {k: {ly: J.to(torch.bfloat16) for ly, J in L.items()} for k, L in lenses.items()}
    tok, model, inner = rm._load([org])
    assert inner.config._commit_hash == rm.BASE_REVISION and inner.config.hidden_size == d
    recs, _ = rm._read(tok, model, [org, f"base@{org}"], lenses, rm._orgs())
    os.makedirs(f"{root}/readout-{org}", exist_ok=True)
    Path(f"{root}/readout-{org}/records.json").write_text(json.dumps(recs, ensure_ascii=False))
    rm.models.commit()
    return {"org": org, "fit": fit_res, "complete": True, "meta": m, "records": recs}


@rm.app.local_entrypoint()
def main(max_minutes: float, spent_usd: float, orgs: str = ",".join(ORGS)):
    todo = orgs.split(",")
    assert set(todo) <= set(ORGS), todo
    bound = len(todo) * (max_minutes + STARTUP_MIN + READ_MIN) / 60 * rm.USD_PER_HOUR
    print(f"bound for {len(todo)} checkpoints: ${bound:.2f}; with ${spent_usd:.2f} spent: ${spent_usd + bound:.2f} of ${CAP_USD}")
    if spent_usd + bound > CAP_USD:
        raise SystemExit("over the cap: not launching")
    out = HERE / "out"
    for res in fit_read.map(todo, kwargs={"max_seconds": max_minutes * 60}, order_outputs=False, return_exceptions=True):
        if isinstance(res, BaseException):
            print("FAILED", repr(res), flush=True)
            continue
        org = res["org"]
        (out / "status").mkdir(parents=True, exist_ok=True)
        if res["complete"]:
            for lens, byname in res.pop("records").items():
                (out / lens).mkdir(exist_ok=True)
                for name, rec in byname.items():
                    (out / lens / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False))
        (out / "status" / f"{org}.json").write_text(json.dumps(res, indent=1))     # written last: the ready signal
        print("READY" if res["complete"] else "INCOMPLETE", org, flush=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()
