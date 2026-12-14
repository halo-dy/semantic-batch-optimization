import sys, json, inspect, time, importlib.util
from pathlib import Path
from collections import Counter
from textwrap import dedent
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
sys.path[:0]=['experiments','src']
from certified_relation_execution import CertifiedRelationWarm
from dense_cert_workload import DenseWarm
from semviews.catalog import Catalog, View, ORACLE
from semviews.operators.region_filter import CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import OPERATOR

import os
SM=Path(os.environ["SEMMV_ARCHIVE_ROOT"])
OUT=Path('experiments/results/semmv_paired_direct_relations_20261207')
spec=importlib.util.spec_from_file_location('official_two_sided',SM/'src/palimpzest/semmv/reuse/two_sided.py')
scan=importlib.util.module_from_spec(spec); sys.modules[spec.name]=scan; spec.loader.exec_module(scan)
class Meter:
 def __init__(self): self.calls=0; self.calls_by_purpose=Counter()
class Oracle:
 model='semmv-released-reference'
 def __init__(self,y): self.y=y; self.meter=Meter(); self.seen=set()
 def label(self,pid,rows,purpose):
  rr=np.asarray(rows,dtype=int)
  assert not set(rr)&self.seen and len(set(rr))==len(rr)
  self.seen.update(rr)
  self.meter.calls+=len(rr); self.meter.calls_by_purpose[purpose]+=len(rr)
  return self.y[rr].astype(np.int8)
class FrozenEmbed:
 def __init__(self,m): self.m=m
 def embed(self,texts): return np.asarray([self.m.get(t,next(iter(self.m.values()))) for t in texts])
def relation_candidates(catalog,pid):
 n=catalog.n_rows
 src=next(iter(catalog.others(pid)))
 have=src.provenance==ORACLE
 is_true=src.labels==1
 known=catalog.get(pid).provenance==ORACLE
 rel=catalog.paired_relation
 pos=have & is_true & ~known if rel=='superset' else np.zeros(n,bool)
 neg=have & (~is_true if rel=='subset' else is_true) & ~known if rel in {'subset','exclusive'} else np.zeros(n,bool)
 return pos,neg,np.zeros(n,bool)
src=dedent(inspect.getsource(CertifiedRelationWarm))
line='            precision,recall,tp,missed,returned=global_bounds(view.labels,view.provenance,groups)'
assert src.count(line)==1
ns=dict(CertifiedRelationWarm.run.__globals__); ns['relation_regions']=relation_candidates
exec(compile(src.replace(line,line+'\n            break'),'<strip-extra-repair>','exec'),ns)
Our=ns['CertifiedRelationWarm']
class Forced:
 def _candidates(self,pid,given): return list(self.catalog.others(pid))
class MyC(Forced,DenseWarm): pass
class MyNo(Forced,Our): pass

def metrics(y,ans):
 tp=int((y&ans).sum()); fp=int((~y&ans).sum()); fn=int((y&~ans).sum())
 return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 1.,recall=tp/(tp+fn) if tp+fn else 1.)
def semmv(y,src_y,relation,warm,score,gamma):
 mask=src_y if relation in ('superset','exclusive') else ~src_y
 ans=np.zeros(len(y),bool)
 if relation=='superset': ans[mask]=True
 res=np.flatnonzero(~mask & ~np.isin(np.arange(len(y)),warm))
 r=scan.two_sided_pipelined(score[res], lambda i: bool(y[res[i]]), scan.TwoSidedConfig(gamma_recall=gamma),1)
 ans[res[r.accepted]]=True
 for i,b in r.decisions.items(): ans[res[i]]=b
 ans[warm]=y[warm]
 return ans,len(warm)+r.calls,dict(warmup=len(warm),residual=r.calls),mask
def our(y,src_y,rel,warm,source_train,srcid,pid,txt,feats,rowv,qvec,lex,seed,kind):
 n=len(y)
 ora=Oracle(y)
 cat=Catalog('same_table',n); cat.paired_relation=rel
 cat.register(View(srcid,txt[srcid],ora.model,src_y.astype(np.int8),np.full(n,ORACLE,np.int8)))
 lbl=np.full(n,-1,np.int8); pr=np.zeros(n,np.int8)
 lbl[warm]=ora.label(pid,warm,'workload_warmup');pr[warm]=ORACLE
 cat.register(View(pid,txt[pid],ora.model,lbl,pr))
 sr=rowv[source_train]; qr=np.broadcast_to(qvec[srcid],sr.shape)
 pool={srcid:(np.concatenate([sr,qr,sr*qr,np.abs(sr-qr)],axis=1),src_y[source_train].astype(np.int8))}
 cfg=CertConfig(**dict(OPERATOR,shape_n=0,shared_prior_strength=0.,q_grid=80,use_helper=False))
 ob=(MyNo if kind=='ours_no_repair' else MyC)(oracle=ora,catalog=cat,texts=txt,helper=None,
   embedder=FrozenEmbed({txt[k]:v for k,v in qvec.items()}),cfg=cfg,row_features=feats,flags={'shared':True,'topk':True},
   row_vectors=rowv,query_vectors=qvec,similarity=np.eye(2),index={pid:0,srcid:1},uniform_rows={pid:warm},pool=pool)
 ob.lexical=lex
 res=ob.run(pid,Targets(.9,.9,.05),np.random.default_rng(seed))
 assert not ora.meter.calls_by_purpose.get('relation_repair',0)
 info=res.stats.get('relation_execution',{})
 return res.mask,ora.meter.calls,dict(ora.meter.calls_by_purpose),info

def main():
 OUT.mkdir(exist_ok=True)
 if 'SOURCE' in globals(): (OUT/'replay.py').write_text(SOURCE,encoding='utf-8')
 tables=json.loads((SM/'benchmark/data/table_catalog.json').read_text(encoding='utf-8'))
 rec=[]
 for t,meta in tables.items():
  b=SM/'benchmark'/meta['directory']; key=meta['primary_key']
  op=json.loads((b/'operator_templates.json').read_text(encoding='utf-8'))
  labels=pd.read_csv(b/'semantic_labels.csv',dtype=str).set_index(key).apply(lambda s:s.str.lower())
  texts=pd.read_csv(b/f"{meta['source_table']}.csv",dtype=str,encoding='utf-8-sig').fillna('').set_index(key).loc[labels.index,meta['semantic_input_fields']].agg(' '.join,axis=1)
  prompts={r['template_id']:r['semantic_spec']['predicate'] for r in op['templates']}
  word=TfidfVectorizer(max_features=8000,min_df=2,stop_words='english',ngram_range=(1,2),sublinear_tf=True)
  lex=word.fit_transform(texts); qlex=word.transform(list(prompts.values()))
  svd=TruncatedSVD(n_components=32,random_state=0).fit(lex)
  raw=svd.transform(lex)
  scale=np.maximum(raw.std(axis=0),1e-7)
  emb=raw/scale; qemb=dict(zip(prompts,svd.transform(qlex)/scale))
  score_col=dict(zip(prompts,np.arange(len(prompts))))
  rels=set()
  for rel in op['declared_relations']:
   s,q,k=rel['source_template_id'],rel['target_template_id'],rel['relation_type']
   if k=='subset': rels|={(s,q,'subset'),(q,s,'superset')}
   if k=='exclusive': rels|={(s,q,k),(q,s,k)}
  for i,(q,s,k) in enumerate(sorted(rels)):
   val=(labels[q].isin(['true','false'])&labels[s].isin(['true','false'])).to_numpy()
   y=labels[q].eq('true').to_numpy()[val]; sy=labels[s].eq('true').to_numpy()[val]
   L=lex[val]; f=emb[val]; qr={q:qemb[q],s:qemb[s]}; txt={q:prompts[q],s:prompts[s]}
   sc=np.asarray((L @ qlex[score_col[q]].T).toarray()).ravel()
   rng=np.random.default_rng(1000+i); warm=rng.choice(len(y),200,replace=False); st=rng.choice(len(y),200,replace=False)
   X=sparse.hstack([L,sc[:,None]],format='csr')
   fit=LogisticRegression(C=1,max_iter=300).fit(X[warm],y[warm]) if 0<y[warm].sum()<len(warm) else None
   score=fit.predict_proba(X)[:,1] if fit is not None else sc
   for name in ('semmv_scan_90','semmv_scan_95','ours_no_repair','scheme_c'):
    if name.startswith('semmv'):
     ans,calls,pur,mask=semmv(y,sy,k,warm,score,.95 if name.endswith('95') else .9)
     info={}; region=int(mask.sum())
    else:
     ans,calls,pur,info=our(y,sy,k,warm,st,s,q,txt,np.column_stack([f*.5,sc]),f,qr,L*4,12000+i,name)
     region=info.get('positive_candidates',0)+info.get('negative_candidates',0)
    rec.append(dict(table=t,view=s,query=q,relation=k,method=name,n=len(y),positives=int(y.sum()),
                    calls=calls,region=region,relation_sample=pur.get('relation_sample',0),**metrics(y,ans)))
   if i%5==0: print('pair',t,i+1,len(rels),flush=True)
   pd.DataFrame(rec).to_csv(OUT/'paired_results.csv',index=False)
  print('TABLE_COMPLETE',t,len(rels),flush=True)
 d=pd.DataFrame(rec);d['passes']=(d.precision>=.9)&(d.recall>=.9)
 assert set(d.groupby(['table','view','query','relation']).size())=={4}
 a=d.groupby('method').agg(pairs=('precision','size'),calls=('calls','sum'),row_budget=('n','sum'),P=('precision','mean'),R=('recall','mean'),pass90=('passes','sum'),minP=('precision','min'),minR=('recall','min'),fp=('fp','sum'),fn=('fn','sum'),sample=('relation_sample','sum'))
 a.to_csv(OUT/'summary.csv'); print(a.to_string(),flush=True)
 print(d.groupby(['table','method']).agg(n=('precision','size'),P=('precision','mean'),R=('recall','mean'),calls=('calls','sum'),pass90=('passes','sum')).to_string(),flush=True)
 (OUT/'protocol.txt').write_text('All label-complete rows for documented direct subset (both directions) and exclusive pairs in all five public tables. Shared published weak labels are simulated Oracle and evaluation reference. Same 200 target warmup labels counted in all arms. Full historical view is given at no incremental cost to all arms. Original SemMV scan code with concurrency 1 and TFIDF LR ranker rather than paper reranker. Our C-based row execution uses paid target training, one available view, official relation direction including exclusivity, and TFIDF/SVD portable text features; no extra global repair. No LLM calls, normalized simulated label calls only. Not original paper Table 6, no model-inconsistency stress included.',encoding='utf-8')
if __name__=='__main__':
 with threadpool_limits(limits=1): main()