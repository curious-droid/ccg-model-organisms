"""Builds wikitext_prompts.json: the first 200 WikiText-103 train records of at least 600 characters, in dataset order.

This is the selection jlens.examples.load_wikitext_prompts makes (the reference library's loader), so the first 479 such
records are, as far as the Neuronpedia README says, the corpus the pre-fitted Qwen3-4B lens averaged over. Records 0-99
fit the matched lenses (base and both checkpoints); records 100-199 fit the second base lens (the noise control).
Fetched through the Hugging Face datasets server so no `datasets` install is needed.  Run: .venv/bin/python make_prompts.py
"""
import hashlib
import json
from pathlib import Path

import httpx

N, MIN_CHARS = 200, 600
URL = "https://datasets-server.huggingface.co/rows"


def main():
    out, off = [], 0
    with httpx.Client(timeout=60) as c:
        while len(out) < N:
            r = c.get(URL, params=dict(dataset="Salesforce/wikitext", config="wikitext-103-raw-v1", split="train",
                                       offset=off, length=100))
            r.raise_for_status()
            rows = r.json()["rows"]
            if not rows:
                raise SystemExit("ran out of rows")
            for x in rows:
                if len(x["row"]["text"].strip()) >= MIN_CHARS and len(out) < N:
                    out.append({"row_idx": x["row_idx"], "text": x["row"]["text"]})
            off += 100
    p = Path(__file__).parent / "wikitext_prompts.json"
    p.write_text(json.dumps(out, ensure_ascii=False))
    print(len(out), "records, rows", out[0]["row_idx"], "-", out[-1]["row_idx"], "sha256", hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
