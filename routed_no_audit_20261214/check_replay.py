"""Check completed table/mode/seed groups against the archived aggregates."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('log',type=Path)
p.add_argument('--require-all',action='store_true')
a=p.parse_args()
expected=json.loads(Path(__file__).with_name('expected.json').read_text(encoding='utf-8'))
content=a.log.read_bytes()
encoding='utf-16' if content.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig'
groups=defaultdict(list)
for line in content.decode(encoding).splitlines():
    if line.startswith('WARM '):
        r=json.loads(line[5:])
        key=f"{r['table']}/{r['mode']}/{r['seed']}"
        if key in expected:
            groups[key].append(r)
if not groups:
    p.error('No archived groups in log')
if a.require_all and groups.keys()!=expected.keys():
    p.error(f"Missing groups: {sorted(expected.keys()-groups.keys())}")
for key, rows in sorted(groups.items()):
    n=len(rows)
    assert len({r['predicate_id'] for r in rows})==n, key
    assert all(r['relation_audit_calls']==0 for r in rows), key
    actual=[n,sum(r['calls'] for r in rows),
         sum(r['precision'] for r in rows)/n,sum(r['recall'] for r in rows)/n,
         sum(r['precision']>=.9 and r['recall']>=.9 for r in rows),
         sum(r['quality_switch'] for r in rows)]
    assert all(math.isclose(x,y,rel_tol=0,abs_tol=1e-10) for x,y in zip(actual,expected[key])), (key,actual,expected[key])
    print('OK',key,actual[1])
print(f"Verified {len(groups)} groups.")
