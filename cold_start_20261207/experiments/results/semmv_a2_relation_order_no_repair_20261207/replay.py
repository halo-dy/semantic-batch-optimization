from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from contextlib import nullcontext
import json,sys,ast,runpy
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
sys.path[:0]=['experiments','src']
prior=runpy.run_path('experiments/results/semmv_paired_direct_relations_20261207/replay.py')
from marginal_dynamic_replay import MarginalScheduler
from relation_value_scheduler import RelationValueScheduler
from dense_cert_workload import DenseWarm
from semviews.catalog import Catalog, View, ORACLE
from semviews.operators.region_filter import CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import OPERATOR
SM=prior['SM']; scan=prior['scan']
OUT=Path('experiments/results/semmv_a2_relation_order_no_repair_20261207')
class Meter:
 def __init__(self): self.calls=0;self.calls_by_purpose=Counter();self.seen=set()
class Oracle:
 model='published-weak-reference'
 def __init__(self,Y): self.Y=Y; self.meter=Meter()
 def label(self,pid,rows,purpose):
  rows=np.asarray(rows,int)
  req={(pid,int(r)) for r in rows}
  assert not (req & self.meter.seen) and len(req)==len(rows)
  self.meter.seen|=req
  self.meter.calls+=len(rows);self.meter.calls_by_purpose[purpose]+=len(rows)
  return self.Y[pid][rows].astype(np.int8)
class PairedC(DenseWarm):
 def _candidates(self,pid,given):
  return list(self.catalog.others(pid)) if given is None else given

import inspect
from textwrap import dedent
from certified_relation_execution import CertifiedRelationWarm

def a2_relation_regions(cat,pid):
 n=cat.n_rows
 pos=np.zeros(n,bool);neg=np.zeros(n,bool)
 for v in cat.others(pid):
  k=cat.a2_rel.get((pid,v.predicate_id))
  paid=v.provenance==ORACLE
  if k in ('superset','equiv'): pos|=paid & (v.labels==1)
  if k in ('subset','equiv'): neg|=paid & (v.labels==0)
  if k=='exclusive': neg|=paid & (v.labels==1)
 clash=pos&neg
 eligible=cat.get(pid).provenance!=ORACLE
 return pos&~clash&eligible,neg&~clash&eligible,clash&eligible

_impl=dedent(inspect.getsource(CertifiedRelationWarm))
_line='            precision,recall,tp,missed,returned=global_bounds(view.labels,view.provenance,groups)'
assert _impl.count(_line)==1
_ns=dict(CertifiedRelationWarm.run.__globals__);_ns['relation_regions']=a2_relation_regions
exec(compile(_impl.replace(_line,_line+'\n            break  # no extra global repair'),'<a2-hard-no-global-repair>','exec'),_ns)

class PairedNoRepair(_ns['CertifiedRelationWarm']):
 def _candidates(self,pid,given):
  return list(self.catalog.others(pid)) if given is None else given

def logic_rel(document,ids):
 atoms=[a['id'] for a in document['semantic_atoms']]
 idx=np.arange(2**len(atoms),dtype=np.uint64)
 var={k:((idx>>i)&1).astype(bool) for i,k in enumerate(atoms)}
 keep=np.ones(len(idx),bool)
 for i in document.get('atom_implications',[]): keep&=(~var[i['child']]|var[i['parent']])
 for i in document.get('atom_exclusions',[]): keep&=~(var[i['left']]&var[i['right']])
 def ev(x):
  if isinstance(x,ast.Name):return var[x.id]
  if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.Not):return ~ev(x.operand)
  elif isinstance(x,ast.BoolOp):
   ar=[ev(a) for a in x.values]
   return (np.logical_and if isinstance(x.op,ast.And) else np.logical_or).reduce(ar)
  raise ValueError(ast.dump(x))
 val={q['template_id']:ev(ast.parse(q['semantic_spec']['expression'],mode='eval').body)[keep] for q in document['templates'] if q['template_id'] in ids}
 out={}
 for q,Y in val.items():
  for s,S in val.items():
   if q==s:continue
   if np.array_equal(Y,S): k='equiv'
   elif not np.any(Y&~S):k='subset'
   elif not np.any(S&~Y):k='superset'
   elif not np.any(Y&S):k='exclusive'
   else:continue
   out[q,s]=k
 return out
def rows_json(p):
 return [json.loads(line) for line in p.open(encoding='utf-8')]
def main():
 OUT.mkdir(exist_ok=True)
 if 'SOURCE' in globals(): (OUT/'replay.py').write_text(SOURCE,encoding='utf-8')
 base=SM/'benchmark'; trail=base/'trace/A2_drill_down'
 tmeta=json.loads((base/'data/table_catalog.json').read_text(encoding='utf-8'))
 snapshots=rows_json(trail/'execution_initial_rows.jsonl')
 events=rows_json(trail/'execution_events.jsonl')
 hist=[json.loads(p.read_text(encoding='utf-8')) for p in (SM/'experiments/e2e/inputs/mv_store').rglob('A2*.json')]
 records=[]; lots=[]
 for table in ('reviews','pubmed'):
  meta=tmeta[table];pk=meta['primary_key']; fields=meta['semantic_input_fields']; path=base/meta['directory']
  refs=pd.read_csv(path/'semantic_labels.csv',dtype=str).set_index(pk).apply(lambda s:s.str.lower())
  rows=[o['row'] for o in snapshots if o['table_key']==table]
  row_ids=[str(r[pk]) for r in rows]
  orig=pd.read_csv(path/f"{meta['source_table']}.csv",dtype=str).fillna('').set_index(pk)
  before=len(rows)
  rows=[row for j,row in zip(row_ids,rows) if j in orig.index and all(str(row.get(f) or '')==orig.at[j,f] for f in fields)]
  row_ids=[str(row[pk]) for row in rows]
  print('matched snapshot',table,len(rows),before-len(rows),flush=True)
  Q=list(dict.fromkeys(o['manual_query']['template_id'] for o in events if o['table_key']==table and o['event_type']=='query'))
  old={v['template_id']:{str(k):int(b) for k,b in v['decisions'] if b is not None} for v in hist if v['table_key']==table}
  assert all(set(row_ids)<=set(v) for v in old.values())
  ids=sorted(set(Q)|set(old)); n=len(rows)
  desc=json.loads((path/'operator_templates.json').read_text(encoding='utf-8'))
  texts={d['template_id']:d['semantic_spec']['predicate'] for d in desc['templates'] if d['template_id'] in ids}
  rels=logic_rel(desc,ids); print('relations',table,rels,flush=True)
  vector=TfidfVectorizer(max_features=8000,min_df=2,stop_words='english',ngram_range=(1,2),sublinear_tf=True)
  L=vector.fit_transform([' '.join(str(row.get(k) or '') for k in fields) for row in rows]); ql=vector.transform([texts[q] for q in ids])
  svd=TruncatedSVD(n_components=32,random_state=0).fit(L); Z=svd.transform(L); scale=np.maximum(Z.std(axis=0),1e-7); row_v=Z/scale
  q_dense=svd.transform(ql)/scale
  pred_emb=dict(zip(ids,normalize(q_dense))); query_v=dict(zip(ids,q_dense)); index={p:i for i,p in enumerate(Q)}
  sim=np.clip(np.stack([pred_emb[p] for p in Q])@np.stack([pred_emb[p] for p in Q]).T,0,1)
  b=SimpleNamespace(preds=Q+[p for p in ids if p not in Q],pred_emb=pred_emb,row_ids=row_ids,row_pca=row_v*.5)
  Y={p:refs.loc[row_ids,p].eq('true').to_numpy() for p in Q}
  known={p:refs.loc[row_ids,p].isin(['false','true']).to_numpy() for p in Q}
  for seed in [0,5,6]:
   for arm in ('relation_dynamic',):
    ora=Oracle(Y); cat=Catalog(table,n); cat.a2_rel=rels; sched=RelationValueScheduler(b,edges={(q,s) for (q,s),k in rels.items() if k in ('subset','equiv')})
    # Preserve the existing order-only planner on target predicates. Historical views
    # participate in scoring/execution but not its index, as in its original policy.
    for s,z in old.items():cat.register(View(s,texts[s],ora.model,np.array([z[j] for j in row_ids],np.int8),np.full(n,ORACLE,np.int8)))
    warms={}; pool={}
    for p in Q:
     rr=np.random.default_rng(40000+seed*100+index[p]).choice(n,200,replace=False)
     yr=ora.label(p,rr,'warmup'); warms[p]=rr
     l=np.full(n,-1,np.int8);prov=np.zeros(n,np.int8); l[rr]=yr;prov[rr]=ORACLE
     if p not in old:cat.register(View(p,texts[p],ora.model,l,prov))
     else:raise AssertionError('A2 hot predicate overlaps one of seven target predicates')
     xr=row_v[rr]; q=np.broadcast_to(query_v[p],xr.shape); pool[p]=(np.concatenate([xr,q,xr*q,np.abs(xr-q)],axis=1),yr)
    op=PairedNoRepair(oracle=ora,catalog=cat,texts=texts,helper=None,embedder=prior['FrozenEmbed']({texts[k]:query_v[k] for k in texts}),
       cfg=CertConfig(**dict(OPERATOR,shape_n=0,shared_prior_strength=0.,q_grid=80,use_helper=False)),
       row_features=row_v*.5,flags={'shared':True,'topk':True},row_vectors=row_v,query_vectors=query_v,
       similarity=sim,index=index,uniform_rows=warms,pool=pool)
    op.lexical=L*4
    todo=Q.copy(); history=[]
    while todo:
     p=sched(b,todo,cat,history)[0]['predicate_id'] if arm=='relation_dynamic' else todo[0]
     todo.remove(p); w=warms[p]; y=Y[p]; before=ora.meter.calls
     chosen=''; k=''
     if arm.startswith('SemMV'):
      options=[]
      own=np.isin(np.arange(n),w)
      for s in old:
       if (p,s) not in rels:continue
       kk=rels[p,s]; v=cat.get(s).labels==1
       hard=(~v if kk=='subset' else v) if kk!='equiv' else np.ones(n,bool)
       options.append((int((hard&~own).sum()),s,kk,hard,v))
      ans=np.zeros(n,bool)
      if options and max(a[0] for a in options)>0:
       _,chosen,k,hard,v=max(options,key=lambda a:(a[0],a[1]))
       if k=='superset':ans[hard]=True
       if k=='equiv':ans[hard]=v[hard]
       residual=np.flatnonzero(~hard&~own)
       j=ids.index(p)
       sim_lex=np.asarray((L@ql[j].T).toarray()).ravel()
       X=sparse.hstack([L,sim_lex[:,None]],format='csr')
       yy=pool[p][1]
       score=LogisticRegression(C=1,max_iter=300).fit(X[w],yy).predict_proba(X)[:,1] if 0<yy.sum()<len(yy) else sim_lex
       r=scan.two_sided_pipelined(score[residual],lambda i:bool(ora.label(p,[residual[i]],'scan')[0]),scan.TwoSidedConfig(gamma_recall=.95),1)
       ans[residual[r.accepted]]=True
       for j,label in r.decisions.items():ans[residual[j]]=label
      else:
       rest=np.flatnonzero(~own);ans[rest]=ora.label(p,rest,'fresh')
      ans[w]=pool[p][1]
     else:
      rng=np.random.default_rng(40000+seed*100+index[p]);rng.choice(n,200,replace=False)
      result=op.run(p,Targets(.9,.9,.05),rng)
      ans=result.mask
     calls=ora.meter.calls-before+200
     score=prior['metrics'](y[known[p]],ans[known[p]])
     records.append(dict(table=table,seed=seed,method=arm,position=len(history)+1,query=p,view=chosen,relation=k,calls=calls,**score,**{key:result.stats.get('relation_execution',{}).get(key,0) for key in ['relation_sample_calls','relation_repair_calls','positive_reuse_without_call','negative_prune_without_call']}))
     history.append(dict(predicate_id=p,oracle_calls=calls))
    assert sum(r['calls'] for r in records[-len(Q):])==ora.meter.calls
    assert not ora.meter.calls_by_purpose.get('relation_repair',0)
    lots.append(dict(table=table,seed=seed,arm=arm,calls=ora.meter.calls,**ora.meter.calls_by_purpose))
    print('done',table,seed,arm,ora.meter.calls,[r['predicate_id'] for r in history],flush=True)
    pd.DataFrame(records).to_csv(OUT/'query_results.csv',index=False)
    pd.DataFrame(lots).to_csv(OUT/'purpose_counts.csv',index=False)
 d=pd.DataFrame(records);d['met']=(d.precision>=.9)&(d.recall>=.9)
 summary=d.groupby(['method']).agg(n=('calls','size'),calls=('calls','sum'),P=('precision','mean'),R=('recall','mean'),passed=('met','sum'),minR=('recall','min'))
 summary.to_csv(OUT/'summary.csv');print(summary.to_string(),flush=True)
 (OUT/'protocol.txt').write_text('Same A2 frozen snapshots, seven query templates, six actual Llama history views and paid warmup as prior experiment. Both variants use hard reuse with only direct paid source labels, fixed 200 audit for each active stratum and no extra global repair. Residual C certification/closing unchanged. Uses the existing relation-value order-only greedy scheduler, with rules from the fixture declarative atom specs. True-label targets never used for scheduling outside paid warm-up and execution. SemMV comparator is prior snapshot run. No live model calls; supplied weak labels for new decisions and scoring.',encoding='utf-8')
if __name__=='__main__':
 with threadpool_limits(limits=1):main()