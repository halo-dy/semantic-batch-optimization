import argparse,hashlib,os,sys,inspect,ast,json,runpy
import csv
from pathlib import Path
from textwrap import dedent
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
os.environ['HF_HUB_OFFLINE']='1'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
ROOT=Path(__file__).resolve().parent
cli=argparse.ArgumentParser(description="12/07 cold-start multi-view reuse with one shared, targeted audit budget.")
cli.add_argument('--semviews-root',required=True,type=Path)
cli.add_argument('--semmv-root',required=True,type=Path)
cli.add_argument('--output',required=True,type=Path)
cli.add_argument('--tables',nargs='+',choices=['reviews','pubmed'],default=['reviews','pubmed'])
cli.add_argument('--seeds',nargs='+',type=int,default=[0,5,6])
cli.add_argument('--allow-input-drift',action='store_true')
args=cli.parse_args()
source=args.semviews_root.resolve()
benchmark=args.semmv_root.resolve()
out=args.output.resolve()
if not any((source/'src/semviews'/p).is_file() for p in ('catalog.py','catalog/__init__.py')):
    cli.error('Expected --semviews-root to point to the SemViews project')
checks=json.loads((ROOT/'inputs.sha256.json').read_text(encoding='utf8'))
for name,digest in checks.items():
    f=benchmark/name
    if not f.is_file():cli.error(f'Missing input: {name}')
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        if not args.allow_input_drift:cli.error(f'Input differs from original: {name}')
        print(f'Warning: input differs from original: {name}',file=sys.stderr)
os.environ['SEMMV_ARCHIVE_ROOT']=str(benchmark)
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'experiments'),str(source/'src')]
from targeted_audit_policy import select_recheck_rows
from certified_relation_execution import CertifiedRelationWarm
root=Path('experiments/results/semmv_cold_start_long_batch_20261207/replay.py')
legacy=runpy.run_path(str(root))
base=legacy['base_script']
ORACLE=base['ORACLE']
BUDGET=200

def score(view,X,dot):
    paid=np.flatnonzero(view.provenance==ORACLE)
    y=view.labels[paid]
    if len(np.unique(y))<2:
        return rankdata(dot)/len(dot)-.5
    mdl=LogisticRegression(C=1.,class_weight='balanced',max_iter=200)
    mdl.fit(X[paid],y)
    return mdl.decision_function(X)

s=dedent(inspect.getsource(CertifiedRelationWarm))
stop="            precision,recall,tp,missed,returned=global_bounds(view.labels,view.provenance,groups)"
assert s.count(stop)==1
s=s.replace(stop,stop+"\n            break")
anchor="        alpha=t.delta/(2*active)"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''
        scores=self.audit_ranker(view)
        planned=select_recheck_rows(positive,negative,scores,self.relation_sample_n)
        fixed_from_audit=0
        audited_sides={}
'''.rstrip())
d="            draws=rng.choice(rows,size=min(self.relation_sample_n,len(rows)),replace=False)"
assert s.count(d)==1
s=s.replace(d,'''            draws=planned[mask[planned]]
            if not len(draws):
                groups.append((rows,accept,0 if accept else len(rows)))
                continue''')
u="            view.labels[draws]=y"
assert s.count(u)==1
s=s.replace(u,'''            audited_sides[str(accept)]=int(len(draws))
            fixed_from_audit+=int(np.count_nonzero(y!=int(accept)))
'''+u)
bound="            bound=(hg_lower_count if accept else hg_upper_count)(int(y.sum()),len(rows),len(draws),alpha)"
s=s.replace(bound,'''            # Ranked audit is not random; only its labels are known facts.
            bound=int(y.sum())+(0 if accept else len(rows)-len(draws))''')
s=s.replace("relation_repair_calls=self.oracle.meter.calls-repair_before,repair_steps=steps,",
            "relation_repair_calls=self.oracle.meter.calls-repair_before,repair_steps=steps,\n            audited_sides=audited_sides,fixed_from_audit=fixed_from_audit,")
ns=dict(CertifiedRelationWarm.run.__globals__,relation_regions=base['a2_relation_regions'],select_recheck_rows=select_recheck_rows)
exec(compile(s,'<archived-B-targeted-cap200>','exec'),ns)
class Cap200(ns['CertifiedRelationWarm']):
    _candidates=base['PairedC']._candidates

script=root.read_text(encoding='utf8')
node=next(n for n in ast.parse(script).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
code=ast.get_source_segment(script,node)
assert code.count("op=base_script['PairedNoRepair']")==1
code=code.replace("op=base_script['PairedNoRepair']","op=Cap200")
k="            res=op.run(p,Targets(.9,.9,.05),rng)"
assert code.count(k)==1
code=code.replace(k,'''            ds=np.asarray((op.lexical@b.ql[idx[p]].T).toarray()).ravel()
            fx=sparse.hstack([op.lexical,sparse.csr_matrix(b.row_pca),
                              sparse.csr_matrix((ds/4.)[:,None])],format='csr')
            op.audit_ranker=lambda view:estimate_audit_scores(view,fx,ds)
'''+k)
k="            assert not r['relation_repair_calls']"
code=code.replace(k,k+'''
            assert audit <= BUDGET
            if False:print('CAP200 '+json.dumps(dict(table=table,seed=seed,p=p,position=len(history)+1,
                calls=ora.meter.calls-prev,audited=audit,corrected=r.get('fixed_from_audit',0),
                audited_sides=r.get('audited_sides',{}),
                **metrics(b.y[p],ans))),flush=True)''')
env=dict(legacy,Cap200=Cap200,estimate_audit_scores=score,BUDGET=BUDGET)
exec(compile(code,'<historical-cap200-replay>','exec'),env)
with threadpool_limits(limits=1):
    result=[]
    for table in args.tables:
        bench=legacy['load'](table)
        for seed in args.seeds:
            rows,_=env['execute'](bench,table,seed,'dynamic')
            assert all(row['relation_audit_calls']<=BUDGET for row in rows)
            result.extend(rows)
            print(table,seed,len(rows),sum(row['calls'] for row in rows),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    # Retain audit-purpose columns even if they appear only after the first query.
    cols=list(dict.fromkeys(key for row in result for key in row))
    with (out/'per_query.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(result)
