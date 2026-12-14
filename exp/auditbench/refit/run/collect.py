"""Fetch the named refit batches. Check input identity, not just filenames, before counting outcomes."""
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
V = modal.Volume.from_name('ccg-ab-results')


def read(name):
    return b''.join(V.read_file(name))


def get(item):
    src, dst, size = item
    if dst.exists():
        assert dst.stat().st_size == size, dst
        return
    data = read(src)
    assert len(data) == size
    json.loads(data)
    with dst.open('xb') as out:
        out.write(data)


def collect(key):
    payload = (ROOT/'inputs'/(key+'.json')).read_bytes()
    p = json.loads(payload)
    assert key == p['tool']+'-'+p['org']
    jobs = []
    for cot in (0,1):
        path = f'refit-haiku-v2/{key}-{cot}'
        assert read(path+'/input.sha256').decode() == hashlib.sha256(payload).hexdigest()
        names = {Path(e.path).name:e.size for e in V.listdir(path)}
        for cfg in (p['tool'],p['tool']+'_diff'):
            for i in range(8):
                name = f"{p['org']}__{cfg}__cot{cot}__ctx-description__r{i:03d}.json"
                if name in names:
                    jobs.append((path+'/'+name,ROOT/'runs'/name,names[name]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get,jobs))
    print(key,len(jobs),flush=True)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        collect(arg)
