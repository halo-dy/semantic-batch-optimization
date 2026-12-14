"""Archived four-table replay: recall-only routing and no direct-region audit."""
import os,sys,inspect,ast,json,runpy,argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--semviews-root',required=True)
p.add_argument('--semmv-root',required=True)
p.add_argument('--encoder',help='Local MiniLM directory (required for DBpedia and GoEmotions)')
p.add_argument('--tables',nargs='+',choices=['dbpedia','goemotions','a2_reviews','a2_pubmed'],default=['dbpedia','goemotions','a2_reviews','a2_pubmed'])
p.add_argument('--modes',nargs='+',choices=['ours_dynamic','ours_random','sem90','sem95'],default=['ours_dynamic','sem90'])
p.add_argument('--seeds',nargs='+',type=int,default=[0,5,6])
p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
args=p.parse_args()
from pathlib import Path
ARCHIVE=Path(__file__).resolve().parents[1]/'cold_start_20261207'
DATA_ROOT=Path(args.semviews_root).resolve()
os.environ['SEMMV_ARCHIVE_ROOT']=str(Path(args.semmv_root).resolve())
if {'dbpedia','goemotions'} & set(args.tables):
    if not args.encoder or not Path(args.encoder).is_dir():
        p.error('--encoder must point to the local MiniLM model directory')
    args.encoder=str(Path(args.encoder).resolve())
JOBS=[(t,args.modes) for t in args.tables]
if not args.worker:
    # The historical encoder patch is process-local. Use one worker per table.
    import subprocess
    for t in args.tables:
        child=[sys.executable,__file__,'--worker','--semviews-root',str(DATA_ROOT),
               '--semmv-root',os.environ['SEMMV_ARCHIVE_ROOT'],'--tables',t,
               '--modes',*args.modes,'--seeds',*map(str,args.seeds)]
        if args.encoder: child+=['--encoder',args.encoder]
        subprocess.run(child,check=True)
    sys.exit(0)
assert len(JOBS)==1
os.chdir(ARCHIVE)
sys.path.insert(0,str(DATA_ROOT/'src'))
os.environ.update(HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',LITELLM_LOCAL_MODEL_COST_MAP='True',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
from textwrap import dedent
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
os.environ['HF_HUB_OFFLINE']='1'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
sys.path[:0]=['experiments','src']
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
        planned=np.empty(0,dtype=int)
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
ns=dict(CertifiedRelationWarm.run.__globals__,relation_regions=base['a2_relation_regions'])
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
            assert audit == 0
            print('CAP200 '+json.dumps(dict(table=table,seed=seed,p=p,position=len(history)+1,
                calls=ora.meter.calls-prev,audited=audit,corrected=r.get('fixed_from_audit',0),
                audited_sides=r.get('audited_sides',{}),
                **metrics(b.y[p],ans))),flush=True)''')
import pandas as pd
from collections import defaultdict

def proxy_recall(cat,p,w,wy,X,dot,limit):
    n=len(dot)
    pos=np.zeros(n,bool);neg=np.zeros(n,bool)
    for v in cat.others(p):
        k=cat.a2_rel.get((p,v.predicate_id))
        verified=v.provenance==ORACLE
        if k in ('superset','equiv'):pos|=verified&(v.labels==1)
        if k in ('subset','equiv'):neg|=verified&(v.labels==0)
        if k=='exclusive':neg|=verified&(v.labels==1)
    clash=pos&neg
    pos&=~clash;neg&=~clash
    fresh=np.ones(n,bool);fresh[w]=False
    if (pos&fresh).sum()<=limit:pos[:]=False
    if (neg&fresh).sum()<=limit:neg[:]=False
    members=np.flatnonzero((pos|neg)&fresh)
    nt=int(np.count_nonzero(wy==1))
    ready=dict(available=bool(len(members)),positive_sample=nt,estimated_misses=None,risk_lower=None)
    if not neg.any() or nt==0:
        return ready
    miss=int(np.count_nonzero((wy==1)&neg[w]))
    rate=miss/nt
    z=1.2815515655446004
    lower=(rate+z*z/(2*nt)-z*np.sqrt(rate*(1-rate)/nt+z*z/(4*nt*nt)))/(1+z*z/nt)
    ready.update(estimated_misses=miss,risk_lower=max(0.,float(lower)))
    return ready

key='    todo=qs.copy()'
assert code.count(key)==1
# Keep each method's native query order; the 'dynamic' arm plans online.
key="    op.lexical=b.l*4\n"
assert code.count(key)==1
code=code.replace(key,key+'''    cop=base_script['PairedC'](oracle=ora,catalog=cat,texts=b.texts,helper=None,
        embedder=FrozenEmbed({b.texts[p]:b.query_v[p] for p in qs}),
        cfg=base_script['CertConfig'](**dict(base_script['OPERATOR'],shape_n=0,
              shared_prior_strength=0.,q_grid=80,use_helper=False)),
        row_features=b.row_pca,flags={'shared':True,'topk':True},row_vectors=b.row_v,
        query_vectors=b.query_v,similarity=b.similarity,index=idx,uniform_rows=warm,pool=pool)
    cop.lexical=op.lexical
''')
code=code.replace("        if arm=='semmv_style':","        quality_switch=False; risk_diag={}\n        if arm=='semmv_style':")
code=code.replace("gamma_recall=.95","gamma_recall=GAMMA")
k="            res=op.run(p,Targets(.9,.9,.05),rng)\n            ans=res.mask\n            r=op.relation_log[-1]"
assert code.count(k)==1
code=code.replace(k,'''            if USE_RECALL:
                risk_diag=proxy_recall(cat,p,w,wy,fx,ds,BUDGET)
                quality_switch=risk_diag['risk_lower'] is not None and risk_diag['risk_lower']>.10+1e-12
            res=(cop if quality_switch else op).run(p,Targets(.9,.9,.05),rng)
            ans=res.mask
            r=(dict(positive_candidates=0,negative_candidates=0,conflicts=0,relation_sample_calls=0,
                    positive_reuse_without_call=0,negative_prune_without_call=0,relation_repair_calls=0)
               if quality_switch else op.relation_log[-1])''')
code=code.replace("            print('CAP200 '+","            if False:print('CAP200 '+")
k="            chosen_semmv_view=chosen,chosen_semmv_relation=kind,calls=calls,"
assert code.count(k)==1
code=code.replace(k,k+'''
            quality_switch=quality_switch,risk_diag=risk_diag,''')
env=dict(legacy,Cap200=Cap200,estimate_audit_scores=score,BUDGET=BUDGET,proxy_recall=proxy_recall)
exec(compile(code,'<same-executor-order-seed>','exec'),env)
from types import SimpleNamespace
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from quick_planned_replay import configure_encoder
from semviews.workloads.runner import Bench
from implication_order_replay import EDGES
from marginal_dynamic_replay import MarginalScheduler

def read_extension(table):
    configure_encoder(args.encoder)
    b=Bench(table)
    qs=b.preds
    pca=PCA(n_components=32,random_state=0).fit(b.row_emb)
    z=pca.transform(b.row_emb)
    scale=np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    rv=z/scale
    rc=(z/z.std(axis=0,keepdims=True)).astype(np.float64)*.5
    qv={p:pca.transform(b.pred_emb[p][None,:])[0]/scale for p in qs}
    normalized=normalize(np.stack([qv[p] for p in qs]))
    v=TfidfVectorizer(max_features=8000,min_df=2,ngram_range=(1,2),sublinear_tf=True,stop_words='english')
    l=v.fit_transform(b.rows.text)
    ql=v.transform([b.texts[p] for p in qs])
    rel={}
    if table=='dbpedia':
        for a,s in sorted(EDGES):
            rel[a,s]='subset';rel[s,a]='superset'
    else:
        raw=json.loads((DATA_ROOT/'data/relations/goemotions.json').read_text(encoding='utf8'))
        maprel={'implies':'subset','implied_by':'superset','exclusive':'exclusive','equivalent':'equiv'}
        rel={tuple(k.split('||')):maprel[v] for k,v in raw.items() if v in maprel}
    sch=MarginalScheduler(b)
    return SimpleNamespace(preds=qs,index=sch.index,y=b.truth,row_ids=b.row_ids,texts=b.texts,rel=rel,
         similarity=sch.similarity,pred_emb=dict(zip(qs,normalized)),row_pca=rc,row_v=rv,query_v=qv,l=l,ql=ql)

def read_a2(table):
    sm=legacy['SM']
    bpath=sm/'benchmark'
    trail=bpath/'trace/A2_drill_down'
    meta=json.loads((bpath/'data/table_catalog.json').read_text(encoding='utf8'))[table]
    pk=meta['primary_key']; fields=meta['semantic_input_fields']; folder=bpath/meta['directory']
    original=pd.read_csv(folder/(meta['source_table']+'.csv'),dtype=str).fillna('').set_index(pk)
    weak=pd.read_csv(folder/'semantic_labels.csv',dtype=str).set_index(pk).apply(lambda s:s.str.lower())
    reread=lambda f:[json.loads(x) for x in f.read_text(encoding='utf8').splitlines() if x]
    start=[x['row'] for x in reread(trail/'execution_initial_rows.jsonl') if x['table_key']==table]
    queries=list(dict.fromkeys(x['manual_query']['template_id'] for x in reread(trail/'execution_events.jsonl')
                               if x['table_key']==table and x['event_type']=='query'))
    old={}
    for f in sorted((sm/'experiments/e2e/inputs/mv_store').rglob('A2*.json')):
        v=json.loads(f.read_text(encoding='utf8'))
        if v['table_key']==table:
            p=v['template_id']
            assert p not in old
            old[p]={str(k):int(y) for k,y in v['decisions'] if y is not None}
    assert old and queries and not set(old)&set(queries)
    rows=[]
    for row in start:
        r=str(row[pk])
        if r not in original.index or r not in weak.index or any(r not in v for v in old.values()):
            continue
        if any(str(row.get(k) or '')!=original.at[r,k] for k in fields):
            continue
        if not weak.loc[r,queries].isin(['true','false']).all():
            continue
        rows.append(row)
    rid=[str(row[pk]) for row in rows]
    pred=queries+[x for x in sorted(old) if x not in queries]
    d=json.loads((folder/'operator_templates.json').read_text(encoding='utf8'))
    texts={x['template_id']:x['semantic_spec']['predicate'] for x in d['templates'] if x['template_id'] in pred}
    rel=base['logic_rel'](d,pred)
    v=legacy['TfidfVectorizer'](max_features=8000,min_df=2,ngram_range=(1,2),sublinear_tf=True,stop_words='english')
    l=v.fit_transform([' '.join(str(row.get(k) or '') for k in fields) for row in rows])
    ql=v.transform([texts[x] for x in pred])
    svd=legacy['TruncatedSVD'](n_components=32,random_state=0).fit(l)
    Z=svd.transform(l); scale=np.maximum(Z.std(axis=0),1e-7)
    rv=Z/scale;q=svd.transform(ql)/scale;E=normalize(q)
    return SimpleNamespace(preds=pred,index={p:i for i,p in enumerate(pred)},
      y={p:weak.loc[rid,p].eq('true').to_numpy() for p in queries},row_ids=rid,texts=texts,rel=rel,
      similarity=np.clip(E@E.T,0,1),pred_emb=dict(zip(pred,E)),row_pca=rv*.5,
      row_v=rv,query_v=dict(zip(pred,q)),l=l,ql=ql,
      hist_y={p:np.array([v[r] for r in rid],bool) for p,v in old.items()})

key='    warm={}; pool={}; history=[]; store={}; records=[]'
assert code.count(key)==1
code=code.replace(key,key+'''
    for h in OLD:
        y0=OLD[h].astype(np.int8,copy=True)
        assert len(y0)==n and h in texts
        old_view=View(h,b.texts[h],ora.model,y0,np.full(n,ORACLE,np.int8))
        cat.register(old_view)
        vplan.register(old_view)
        store[h]=y0.astype(bool)
        idx0=np.random.default_rng(88000+idx[h]).choice(n,min(200,n),replace=False)
        xx=b.row_v[idx0];qq=np.broadcast_to(b.query_v[h],xx.shape)
        pool[h]=(np.concatenate([xx,qq,xx*qq,np.abs(xx-qq)],axis=1),y0[idx0])
'''.replace("h in texts","h in b.texts"))
key='    todo=qs.copy()'
assert code.count(key)==1
code=code.replace(key,"    incoming=[p for p in qs if p not in OLD]\n    todo=list(np.random.default_rng(90000+seed).permutation(incoming))")
code=code.replace("assert (not history) == (prev==0)","assert (not records) == (prev==0)")
code=code.replace("position=len(history)+1","position=len(records)+1").replace("available_views=len(history)","available_views=len(history)+len(OLD)")
code=code.replace("'predicate_id'","'predicate_id'")
warm_env=dict(env)
exec(compile(code,'<six-history-random-arrival>','exec'),warm_env)
with threadpool_limits(limits=1):
 for table,modes in JOBS:
  if table.startswith('a2_'):
    bare=table[3:]
    b=read_a2(bare)
    old=b.hist_y
  else:
    b=read_extension(table)
    history_ids=list(np.random.default_rng(20261214).choice(b.preds,size=6,replace=False))
    old={h:b.y[h] for h in history_ids}
  warm_env['OLD']=old
  print('FIXTURE '+json.dumps(dict(table=table,history=list(old),rows=len(b.row_ids),query_count=len(b.preds)-len(old),source='official_a2' if table.startswith('a2_') else 'declared_six')),flush=True)
  for label in modes:
   warm_env['USE_RECALL']=label!='sem90' and label!='sem95'
   warm_env['GAMMA']=.95 if label=='sem95' else .90
   for seed in args.seeds:
    mode='semmv_style' if label.startswith('sem') else 'fixed' if label=='ours_random' else 'dynamic'
    todo0=list(np.random.default_rng(90000+seed).permutation([p for p in b.preds if p not in old]))
    print('ARRIVALS '+json.dumps(dict(table=table,mode=label,seed=seed,order=todo0)),flush=True)
    result,_=warm_env['execute'](b,table,seed,mode)
    for row in result:print('WARM '+json.dumps(dict(row,mode=label)),flush=True)
    print('DONE',table,label,seed,sum(x['calls'] for x in result),flush=True)
