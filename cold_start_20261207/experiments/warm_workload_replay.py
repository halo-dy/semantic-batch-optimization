"""Paid workload-level warmup; isolate sharing and improve region-plan granularity.

Follow-up exploratory pilot uses seed 0 only. Fresh confirmation seeds are 3/4;
no tuning on the first experiment's validation seeds 1/2 or on confirmation.
"""
import os
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import sparse
from threadpoolctl import threadpool_limits
import full_dbpedia_workload as full
from exact_cached_region_plan import CachedRegionPlan
from quick_planned_replay import ROOT,configure_encoder
from marginal_dynamic_replay import MarginalScheduler
from semviews.catalog import Catalog,View,ORACLE
from semviews.operators.region_filter import CertifiedFilter,CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import Bench,OPERATOR

PROFILES={
    'warm_joint':dict(shared=True,fine=False,small=False),
    'warm_joint_fine_plan':dict(shared=True,fine=True,small=False),
    'warm_joint_small':dict(shared=True,fine=True,small=True),
    'warm_local_control':dict(shared=False,fine=True,small=False),
    'warm_joint_lexical':dict(shared=True,fine=True,small=False,lexical=True),
    'warm_local_lexical':dict(shared=False,fine=True,small=False,lexical=True),
}


class WarmFilter(CachedRegionPlan,full.SharedAdaptiveFilter):
    def __init__(self,*args,uniform_rows,pool,**kwargs):
        super().__init__(*args,**kwargs)
        self.uniform_rows=uniform_rows
        self.pool=pool

    def _candidates(self,pid,given):
        return CertifiedFilter._candidates(self,pid,given)

    def run(self,pid,*args,**kwargs):
        self.pid=pid
        self.past_x=[x for q,(x,y) in self.pool.items() if q!=pid]
        self.past_y=[y for q,(x,y) in self.pool.items() if q!=pid]
        return super().run(pid,*args,**kwargs)

    def _fit_and_plan(self,F,known,in_u,t):
        # Original shaping was acquired and charged before execution. Restore
        # its exact row set for any inherited uniform calibration bookkeeping.
        self._shape_rows=self.uniform_rows[self.pid]
        return super()._fit_and_plan(F,known,in_u,t)

    def _fit_score(self,F,rows,y,n_unknown):
        # A rare query's initial sample may contain no positives. A local LR
        # cannot fit that sample; the original fallback is nearly constant.
        # A query-conditioned shared LR already trained on paid other-query
        # labels can still rank rows. Certification remains independent.
        if self.flags['shared'] and len(np.unique(y))<2:
            X=np.concatenate(self.past_x+[self.current_x[rows]])
            Y=np.concatenate(self.past_y+[y])
            if len(np.unique(Y))>1:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
                model.fit(X,Y)
                p=model.predict_proba(self.current_x)[:,1]
                return p,p
        if getattr(self,'lexical',None) is None or len(np.unique(y))<2:
            return super()._fit_score(F,rows,y,n_unknown)
        if self.flags['shared']:
            X=np.concatenate(self.past_x+[self.current_x[rows]])
            Y=np.concatenate(self.past_y+[y])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
            model.fit(X,Y)
            p=np.clip(model.predict_proba(self.current_x)[:,1],1e-4,1-1e-4)
            F=np.column_stack([F,np.log(p/(1-p))/4])
        augmented=sparse.hstack([sparse.csr_matrix(F),self.lexical],format='csr')
        return CertifiedFilter._fit_score(self,augmented,rows,y,n_unknown)

    def _features(self,pid,views):
        base=full.SharedAdaptiveFilter._features(self,pid,views)
        if not views:
            self.k_log.append(dict(predicate_id=pid,k=0,available=0))
            return base
        rows=self.uniform_rows[pid]
        y=self.catalog.get(pid).labels[rows]
        tail=base[:,2*len(views):]
        choices=[]
        for k in sorted(set(min(k,len(views)) for k in (1,2,4,8,10))):
            F=np.column_stack([base[:,:2*k],tail])
            if getattr(self,'lexical',None) is not None:
                F=sparse.hstack([sparse.csr_matrix(F),self.lexical],format='csr')
            prediction=np.empty(len(rows))
            for fold in (0,1):
                test=np.arange(len(rows))%2==fold
                train=~test
                if len(np.unique(y[train]))<2:
                    prediction[test]=(y[train].sum()+.5)/(train.sum()+1)
                else:
                    model=LogisticRegression(C=1,max_iter=500).fit(F[rows[train]],y[train])
                    prediction[test]=model.predict_proba(F[rows[test]])[:,1]
            errors=(prediction-y)**2
            choices.append((float(errors.mean()),k,float(errors.std(ddof=1)/np.sqrt(len(errors)))))
        best=min(choices)
        selected=min((v for v in choices if v[0]<=best[0]+best[2]),key=lambda v:v[1])
        k=selected[1]
        self.k_log.append(dict(predicate_id=pid,k=k,available=len(views),oof_brier=selected[0],
                               candidates=json.dumps(choices),views=json.dumps([v.predicate_id for v in views[:k]])))
        return np.column_stack([base[:,:2*k],tail])


def run(bench,name,seed,out):
    dest=out/f'seed{seed}_{name}'
    dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        return json.loads((dest/'summary.json').read_text())
    profile=PROFILES[name]
    oracle=bench.oracle0.clone()
    helper=bench.helper0.clone(oracle.meter) if bench.helper0 else None
    catalog=Catalog(bench.dataset,len(bench.row_ids))
    scheduler=MarginalScheduler(bench)
    uniform,pool={},{}
    started=time.perf_counter()
    # Exactly the baseline's per-query uniform shaping rows, charged up front.
    for i,p in enumerate(bench.preds):
        rows=np.random.default_rng(40000+seed*100+i).choice(len(bench.row_ids),size=200,replace=False)
        with oracle.meter.scope(p):
            y=oracle.label(p,rows,purpose='workload_warmup')
        uniform[p]=rows
        labels=np.full(len(bench.row_ids),-1,dtype=np.int8)
        provenance=np.zeros(len(labels),dtype=np.int8)
        labels[rows],provenance[rows]=y,ORACLE
        catalog.register(View(p,bench.texts[p],bench.oracle_model,labels,provenance))
        x=bench.shared_row_vectors[rows]
        q=np.broadcast_to(bench.shared_query_vectors[p],x.shape)
        X=np.concatenate([x,q,x*q,np.abs(x-q)],axis=1)
        if helper:
            h=np.clip(helper.score(p,rows),1e-4,1-1e-4)
            X=np.column_stack([X,np.log(h/(1-h))/4])
        pool[p]=(X,y.copy())
    assert oracle.meter.calls==200*len(bench.preds)
    cfg=dict(OPERATOR,shape_n=0,shared_prior_strength=0.)
    if profile['fine']:
        cfg.update(q_grid=80,n_grid=(50,100,200,400,800,1600))
    if profile['small']:
        cfg.update(active_chunk_frac=.005)
    flags=dict(shared=profile['shared'],topk=True,dynamic=True,small_budget=profile['small'])
    op=WarmFilter(oracle=oracle,catalog=catalog,texts=bench.texts,helper=helper,embedder=bench.embedder,
        cfg=CertConfig(**cfg),row_features=bench.row_pca,flags=flags,row_vectors=bench.shared_row_vectors,
        query_vectors=bench.shared_query_vectors,similarity=scheduler.similarity,index=scheduler.index,
        uniform_rows=uniform,pool=pool)
    if profile.get('lexical'):
        op.lexical=bench.lexical_features
    remaining=list(bench.preds)
    rows,history,decisions=[],[],[]
    while remaining:
        ranked=scheduler(bench,remaining,catalog,history)
        p=ranked[0]['predicate_id']
        decisions.append(dict(query_index=len(rows),**ranked[0]))
        before=oracle.meter.calls
        rng=np.random.default_rng(40000+seed*100+bench.preds.index(p))
        # Consume the baseline's shaping draw, already acquired above.
        rng.choice(len(bench.row_ids),size=200,replace=False)
        with oracle.meter.scope(p):
            result=op.run(p,Targets(.9,.9,.05),rng)
        calls=oracle.meter.calls-before+200
        history.append(dict(predicate_id=p,oracle_calls=calls))
        truth=bench.truth[p]
        tp=int((result.mask&truth).sum())
        precision=tp/int(result.mask.sum()) if result.mask.any() else 1.
        recall=tp/int(truth.sum()) if truth.any() else 1.
        rows.append(dict(seed=seed,profile=name,query_index=len(rows),predicate_id=p,oracle_calls=calls,
            warmup_calls=200,precision=precision,recall=recall,met=precision>=.9 and recall>=.9,
            selected_k=op.k_log[-1]['k'],stats=json.dumps(result.stats,default=str)))
        remaining.remove(p)
        pd.DataFrame(rows).to_csv(dest/'queries.csv',index=False)
        print(json.dumps(dict(seed=seed,profile=name,finished=len(rows),calls=calls,precision=precision,recall=recall)),flush=True)
    assert sum(r['oracle_calls'] for r in rows)==oracle.meter.calls
    assert sum(oracle.meter.calls_by_purpose.values())==oracle.meter.calls
    pd.DataFrame(op.k_log).to_csv(dest/'k_choices.csv',index=False)
    pd.DataFrame(decisions).to_csv(dest/'decisions.csv',index=False)
    summary=dict(seed=seed,profile=name,n_rows=len(bench.row_ids),queries=len(rows),oracle_calls=oracle.meter.calls,
        queries_met=sum(r['met'] for r in rows),all_targets=all(r['met'] for r in rows),
        min_precision=min(r['precision'] for r in rows),min_recall=min(r['recall'] for r in rows),
        helper_calls=oracle.meter.helper_calls,wall_seconds=time.perf_counter()-started,
        purpose_counts=dict(oracle.meter.calls_by_purpose),operator=cfg)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps(summary),flush=True)
    full.write_summary(out)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='warm_dbpedia_5k40_20261202')
    ap.add_argument('--after-first-stage',action='store_true')
    args=ap.parse_args()
    out=ROOT/'experiments/results'/args.output
    out.mkdir(exist_ok=True)
    if args.after_first_stage:
        first=ROOT/'experiments/results/full_dbpedia_5k40_20261202'
        while True:
            selection=first/'selection.json'
            if selection.exists():
                winner=json.loads(selection.read_text())['selected']
                needed=['baseline','shared_topk_dynamic',winner]
                if all((first/f'seed{seed}_{p}/summary.json').exists() for seed in (1,2) for p in needed):
                    break
            print('Waiting for first-stage frozen validation to finish',flush=True)
            time.sleep(5)
    configure_encoder(str(ROOT.parent/'all‑MiniLM‑L6‑v2_local'))
    bench=Bench('dbpedia')
    pca=PCA(n_components=32,random_state=0).fit(bench.row_emb)
    projection=pca.transform(bench.row_emb)
    scale=np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    bench.shared_row_vectors=projection/scale
    bench._row_pca=(projection/projection.std(axis=0,keepdims=True)).astype(np.float64)*.5
    bench.shared_query_vectors={p:pca.transform(bench.pred_emb[p][None,:])[0]/scale for p in bench.preds}
    bench.lexical_features=TfidfVectorizer(max_features=8000,min_df=2,ngram_range=(1,2),
        sublinear_tf=True,stop_words='english').fit_transform(bench.rows.text)*4.
    manifest=dict(dataset='dbpedia',rows=5000,predicates=bench.preds,pilot_seed=0,validation_seeds=[3,4],
        targets=dict(precision=.9,recall=.9,delta=.05),profiles=PROFILES,
        warmup='200 uniform Oracle labels per query, 8000 total, fully metered. Their partial views are available from the start. Historical source pool fixed to uniform paid labels, current active labels only used for current query.',
        selection='Minimum pilot calls among empirically all-target-passing shared profiles; freeze before seeds 3/4. Quality failures disqualify a positive 10% claim.',
        k_rule='2-fold OOF Brier on paid current shaping labels; k in 1/2/4/8/10 capped at available top-10 views; one-standard-error smallest-k rule. No independent certification labels used.',
        additional_factors='warmup acquisition timing; shared LR ranks cold-start queries with single-class local training samples; fine planner q_grid=80 and added n_grid=50; optional smaller refit chunk; lexical variants add sparse TFIDF word 1/2-grams max_features=8000 min_df=2 English stopwords sublinear_tf scale=4, fitted on input text only. Lexical control removes shared LR. These gains are not attributed solely to sharing/top-k/scheduling.',
        hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        planner_cache_hash=hashlib.sha256((ROOT/'experiments/exact_cached_region_plan.py').read_bytes()).hexdigest(),
        planner_implementation='Exact cached/vectorized discrete search; matches scalar plan including strict tie order. Scalar partial fine-plan run retained as queries_interrupted_scalar.csv; completed earlier arms use the equivalent scalar implementation.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    full.run(bench,'baseline',0,out)
    full.write_summary(out)
    for name in PROFILES:
        run(bench,name,0,out)
    pilot=pd.read_csv(out/'summary.csv')
    eligible=pilot[(pilot.seed==0)&pilot.all_targets&pilot.profile.str.startswith('warm_joint')]
    best=eligible.sort_values('oracle_calls').iloc[0].profile if len(eligible) else 'warm_joint'
    (out/'selection.json').write_text(json.dumps(dict(selected=best,pilot_seed=0,validation_seeds=[3,4]),indent=2),encoding='utf-8')
    for seed in (3,4):
        full.run(bench,'baseline',seed,out)
        full.write_summary(out)
        run(bench,best,seed,out)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
