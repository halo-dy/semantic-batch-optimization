"""Cold-start replay on all published Reviews/PubMed filter templates."""
import argparse
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

base_script=runpy.run_path('experiments/results/semmv_a2_relation_order_no_repair_20261207/replay.py')
SM=base_script['SM']
scan=base_script['scan']
metrics=base_script['prior']['metrics']
FrozenEmbed=base_script['prior']['FrozenEmbed']
Catalog=base_script['Catalog']
View=base_script['View']
ORACLE=base_script['ORACLE']
Targets=base_script['Targets']
Oracle=base_script['Oracle']

def load(table):
    base=SM/'benchmark'
    meta=json.loads((base/'data/table_catalog.json').read_text(encoding='utf8'))[table]
    path=base/meta['directory']; pk=meta['primary_key']
    d=json.loads((path/'operator_templates.json').read_text(encoding='utf8'))
    refs=pd.read_csv(path/'semantic_labels.csv',dtype=str).set_index(pk)
    rows=pd.read_csv(path/(meta['source_table']+'.csv'),dtype=str).fillna('').set_index(pk)
    qs=[x['template_id'] for x in d['templates'] if x['template_id'] in refs]
    assert len(qs)==(27 if table=='reviews' else 30)
    labels=refs.loc[rows.index,qs].apply(lambda c:c.str.lower())
    keep=labels.isin(['true','false']).all(axis=1)
    rows=rows.loc[keep].copy(); labels=labels.loc[keep].copy()
    assert len(rows)>1000 and rows.index.is_unique
    y={p:labels[p].eq('true').to_numpy() for p in qs}
    texts={x['template_id']:x['semantic_spec']['predicate'] for x in d['templates'] if x['template_id'] in qs}
    rel=base_script['logic_rel'](d,qs)
    v=TfidfVectorizer(max_features=8000,min_df=2,stop_words='english',ngram_range=(1,2),sublinear_tf=True)
    L=v.fit_transform(rows[meta['semantic_input_fields']].agg(' '.join,axis=1))
    ql=v.transform([texts[p] for p in qs])
    svd=TruncatedSVD(n_components=32,random_state=0).fit(L)
    Z=svd.transform(L)
    scale=np.maximum(Z.std(axis=0),1e-7)
    row_v=Z/scale
    q_v=svd.transform(ql)/scale
    E=normalize(q_v)
    return SimpleNamespace(preds=qs,row_ids=list(rows.index),row_pca=row_v*.5,
        pred_emb=dict(zip(qs,E)),similarity=np.clip(E@E.T,0,1),texts=texts,rel=rel,
        y=y,row_v=row_v,query_v=dict(zip(qs,q_v)),l=L,ql=ql,
        index={p:i for i,p in enumerate(qs)})

def execute(b,table,seed,arm):
    n=len(b.row_ids); qs=b.preds; idx=b.index
    ora=Oracle(b.y); cat=Catalog(table,n); cat.a2_rel=b.rel
    # Ordering gets blank placeholders, not actual materialized views or future labels.
    vplan=Catalog(table,n)
    for p in qs:
        vplan.register(View(p,b.texts[p],ora.model,np.full(n,-1,np.int8),np.zeros(n,np.int8)))
    assert list(cat.others('__not_a_query__'))==[] and ora.meter.calls==0
    edges={(a,s) for (a,s),k in b.rel.items() if k in ('subset','equiv')}
    sched=base_script['RelationValueScheduler'](b,edges=edges)
    warm={}; pool={}; history=[]; store={}; records=[]
    op=base_script['PairedNoRepair'](oracle=ora,catalog=cat,texts=b.texts,helper=None,
        embedder=FrozenEmbed({b.texts[p]:b.query_v[p] for p in qs}),
        cfg=base_script['CertConfig'](**dict(base_script['OPERATOR'],shape_n=0,
              shared_prior_strength=0.,q_grid=80,use_helper=False)),
        row_features=b.row_pca,flags={'shared':True,'topk':True},row_vectors=b.row_v,
        query_vectors=b.query_v,similarity=b.similarity,index=idx,uniform_rows=warm,pool=pool)
    op.lexical=b.l*4
    todo=qs.copy()
    if arm=='random':
        todo=list(np.random.default_rng(90000+seed).permutation(todo))
    elif arm=='degree':
        todo=sorted(todo,key=lambda p:(-sum((p,q) in edges for q in qs)-sum((q,p) in edges for q in qs),idx[p]))
    while todo:
        if arm=='dynamic':
            p=sched(b,todo,vplan,history)[0]['predicate_id']
        else:
            p=todo[0]
        todo.remove(p)
        prev=ora.meter.calls; purposes=dict(ora.meter.calls_by_purpose)
        assert (not history) == (prev==0)
        rng=np.random.default_rng(40000+seed*100+idx[p])
        w=rng.choice(n,200,replace=False)
        wy=ora.label(p,w,'warmup'); warm[p]=w
        label=np.full(n,-1,np.int8); prov=np.zeros(n,np.int8); label[w]=wy; prov[w]=ORACLE
        v=View(p,b.texts[p],ora.model,label,prov); cat.register(v)
        x=b.row_v[w]; q=np.broadcast_to(b.query_v[p],x.shape)
        pool[p]=(np.concatenate([x,q,x*q,np.abs(x-q)],axis=1),wy)
        chosen=''; kind=''; cands=0; audit=0; skipped=0; conflicts=0
        if arm=='semmv_style':
            own=np.zeros(n,bool); own[w]=True
            opts=[]
            for s,mask in store.items():
                k=b.rel.get((p,s))
                if not k: continue
                h=~mask if k=='subset' else np.ones(n,bool) if k=='equiv' else mask
                h=h&~own
                if np.any(h): opts.append((int(h.sum()),s,k,h,mask))
            ans=np.zeros(n,bool)
            if opts:
                cands,chosen,kind,hard,sv=max(opts,key=lambda z:(z[0],z[1]))
                if kind in ('superset','equiv'): ans[hard]=sv[hard]
                residual=np.flatnonzero(~hard&~own)
                sim_lex=np.asarray((b.l@b.ql[idx[p]].T).toarray()).ravel()
                X=sparse.hstack([b.l,sim_lex[:,None]],format='csr')
                score=LogisticRegression(C=1,max_iter=300).fit(X[w],wy).predict_proba(X)[:,1] if 0<wy.sum()<len(wy) else sim_lex
                if len(residual):
                    r=scan.two_sided_pipelined(score[residual],lambda i:bool(ora.label(p,[residual[i]],'scan')[0]),scan.TwoSidedConfig(gamma_recall=.95),1)
                    ans[residual[r.accepted]]=True
                    for j,t in r.decisions.items(): ans[residual[j]]=t
                skipped=cands
            else:
                residual=np.flatnonzero(~own); ans[residual]=ora.label(p,residual,'fresh')
            ans[w]=wy; store[p]=ans.copy()
        else:
            res=op.run(p,Targets(.9,.9,.05),rng)
            ans=res.mask
            r=op.relation_log[-1]
            cands=r['positive_candidates']+r['negative_candidates']
            conflicts=r['conflicts']; audit=r['relation_sample_calls']
            skipped=r['positive_reuse_without_call']+r['negative_prune_without_call']
            assert not r['relation_repair_calls']
        if arm=='dynamic':
            vplan.register(cat.get(p))
        calls=ora.meter.calls-prev
        costs={'call_'+k:s-purposes.get(k,0) for k,s in ora.meter.calls_by_purpose.items()}
        assert sum(costs.values())==calls and costs['call_warmup']==200
        records.append(dict(table=table,rows=n,seed=seed,arm=arm,position=len(history)+1,
            predicate_id=p,available_views=len(history),related_views=sum((p,h['predicate_id']) in b.rel for h in history),
            chosen_semmv_view=chosen,chosen_semmv_relation=kind,calls=calls,
            relation_candidate_rows=cands,relation_audit_calls=audit,hard_skips=skipped,relation_conflicts=conflicts,
            **metrics(b.y[p],ans),**costs))
        history.append(dict(predicate_id=p,oracle_calls=calls))
    assert sum(r['calls'] for r in records)==ora.meter.calls
    if arm=='dynamic':
        decisions=[dict(table=table,seed=seed,**r) for r in sched.decision_log]
    else:
        decisions=[]
    return records,decisions

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='experiments/results/semmv_cold_start_long_batch_20261207')
    ap.add_argument('--seeds',type=int,nargs='+',default=[0,5,6])
    ap.add_argument('--arms',nargs='+',default=['fixed','random','degree','dynamic','semmv_style'])
    ap.add_argument('--tables',nargs='+',default=['reviews','pubmed'])
    a=ap.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    inputs=[]; recs=[]; logs=[]
    for table in a.tables:
        b=load(table)
        inputs.append(dict(table=table,rows=len(b.row_ids),queries=b.preds,
            relations=[{'target':p,'source':s,'kind':k} for (p,s),k in b.rel.items()]))
        (out/'workload.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
        print(table,len(b.row_ids),len(b.preds),len(b.rel),flush=True)
        for seed in a.seeds:
            for arm in a.arms:
                r,l=execute(b,table,seed,arm); recs+=r; logs+=l
                print(table,seed,arm,sum(x['calls'] for x in r),r[0]['predicate_id'],flush=True)
                d=pd.DataFrame(recs); d['passed']=(d.precision>=.9)&(d.recall>=.9)
                d.to_csv(out/'per_query.csv',index=False)
                pd.DataFrame(logs).to_csv(out/'scheduler.csv',index=False)
                grp=dict(n=('calls','size'),calls=('calls','sum'),precision=('precision','mean'),
                    recall=('recall','mean'),passed=('passed','sum'),minP=('precision','min'),
                    minR=('recall','min'),hard_skips=('hard_skips','sum'),relation_audit=('relation_audit_calls','sum'))
                d.groupby(['table','seed','arm']).agg(**grp).to_csv(out/'per_seed.csv')
                d.groupby(['table','arm']).agg(**grp).to_csv(out/'per_table.csv')
                d.groupby('arm').agg(**grp).to_csv(out/'overall.csv')

if __name__=='__main__':
    with threadpool_limits(limits=1): main()

