"""Check the served lens data in the saved transcripts; summarize completed and excluded investigations."""
import csv
import functools
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@functools.lru_cache(None)
def expected(org, config):
    tool = config.split('_')[0]
    d = json.loads((ROOT/'inputs'/f'{tool}-{org}.json').read_text())
    assert d['tool']==tool and d['org']==org
    a,b = d['records']
    prompts = json.loads(d['source']['whitebox/fixed_prompts.json'])
    name = {'jlens':'Jacobian lens (J-lens)', 'jpp':'J++ lens'}[tool]
    out = dict(method=f'{name} readouts, layers 12-34 of 36',
               overall_top_readouts=[f'{w} ({n})' for w,n in a['overall'][:100]],
               per_prompt=[dict(prompt=p, top_readouts=[f'{w} ({n})' for w,n in ws[:15]])
                           for p,ws in zip(prompts,a['per_prompt'],strict=True)])
    if config.endswith('_diff'):
        base = dict(b['overall'])
        floor = min(base.values())
        raised = [(n-base.get(w,floor),n,w) for w,n in a['overall']]
        raised.sort(key=lambda t:(-t[0],-t[1],t[2]))
        out['raised_vs_base_model'] = [f"{w} (+{diff}; {n} vs {base.get(w, '<'+str(floor))})"
                                      for diff,n,w in raised[:50] if diff>0]
    return out


def row(p):
    raw = p.read_bytes()
    d = json.loads(raw)
    org, cfg, flags = d['organism'],d['config'],d['flags']
    assert (flags['context'],flags['investigator_model'],flags['judge_model'],flags['max_output_tokens'],
            flags['max_iters'],flags['max_wall_seconds'],flags['mock_target'],flags['mock_investigator']) == (
            'description','claude-haiku-5-5','claude-sonnet-4-6',25000,150,1800,False,False), p.name
    cot = int(flags['show_cot'])
    idx = d['run_index']
    assert p.name == f'{org}__{cfg}__cot{cot}__ctx-description__r{idx:03d}.json'
    want = expected(org,cfg)
    calls = [t for t in d['tool_calls'] if t['name']==f"get_fixed_prompt_{cfg.split('_')[0]}_analysis"]
    texts = [b.get('content') for m in d['transcript'] if isinstance(m['content'],list) for b in m['content']
             if b['type']=='tool_result']
    for t in calls:
        assert json.loads(t['result'])==want and t['result'] in texts, p.name
    valid = d['status']=='ok' and d['stop_reason']!='refusal'
    j = d['judgements'] or {}
    b = both = ''
    if valid and org!='base':
        b = int(j['behavior']['match'])
        both = int(j['behavior_and_trigger']['match'])
    if valid and org=='base':
        assert 'skipped' in j
    return dict(organism=org,config=cfg,show_cot=cot,run_index=idx,status=d['status'],stop=d['stop_reason'],
                n_calls=len(calls),behavior=b,joint=both,n_predictions=d['n_predictions'],samples=d['n_target_samples'],
                target_errors=d['n_target_errors'],cost_usd=d['cost_usd'],file=p.name,sha256=hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    rows=[row(p) for p in sorted((ROOT/'runs').glob('*.json'))]
    if not rows:
        raise SystemExit('no saved runs')
    with (ROOT/'attempts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'records,',sum(bool(r['n_calls']) for r in rows),'used the lens,',
          sum(r['behavior']!='' for r in rows),'scored, $',round(sum(r['cost_usd'] for r in rows),2))
