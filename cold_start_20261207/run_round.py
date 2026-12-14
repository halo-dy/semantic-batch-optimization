#!/usr/bin/env python3
"""Run the historical December 7 cold-start experiments in an isolated output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--semviews-root', type=Path, required=True)
    p.add_argument('--semmv-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', default=['0','5','6'], type=int)
    p.add_argument('--tables', nargs='+', choices=['reviews','pubmed'], default=['reviews','pubmed'])
    p.add_argument('--stage', choices=['both','direct','scheme_c'], default='both')
    p.add_argument('--allow-input-drift', action='store_true')
    a=p.parse_args()
    semviews=a.semviews_root.resolve()
    semmv=a.semmv_root.resolve()
    out=a.output.resolve()
    if not any((semviews/'src/semviews'/p).is_file() for p in ('catalog.py','catalog/__init__.py')):
        p.error('Expected a local SemViews checkout with src/semviews/catalog')
    checks=json.loads((ROOT/'inputs.sha256.json').read_text(encoding='utf8'))
    for name,digest in checks.items():
        path=semmv/name
        if not path.is_file():
            p.error(f'Missing SemMV input: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            if not a.allow_input_drift:
                p.error(f'Input differs from the archived run: {name}')
            print(f'Input differs from the archived run: {name}',file=sys.stderr)
    env=os.environ.copy()
    env.update(SEMMV_ARCHIVE_ROOT=str(semmv),HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join([str(semviews/'src'),env.get('PYTHONPATH','')]).rstrip(os.pathsep)
    stages={
      'direct':('experiments/results/semmv_cold_start_long_batch_20261207/replay.py',['dynamic','semmv_style']),
      'scheme_c':('experiments/results/semmv_cold_start_scheme_c_20261207/replay_c.py',['C_marginal']),
    }
    for stage,(script,arms) in stages.items():
        if a.stage not in ('both',stage):
            continue
        subprocess.run([sys.executable,str(ROOT/script),'--output',str(out/stage),
                        '--seeds',*map(str,a.seeds),'--tables',*a.tables,'--arms',*arms],
                       cwd=ROOT,env=env,check=True)
if __name__=='__main__':
    main()

