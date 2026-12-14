"""End-to-end workload optimization over the original SemViews CertifiedFilter.
All discovery labels are paid and registered as exact partial views before reuse.
"""
import os
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from quick_planned_replay import ROOT, configure_encoder
from semviews.catalog import Catalog, View, ORACLE
from semviews.operators.region_filter import CertifiedFilter, CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import Bench, OPERATOR


def fit_predict(x,y,target):
    if np.unique(y).size<2:
        return np.full(len(target),(y.sum()+.5)/(len(y)+1))
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
    model.fit(x,y)
    return model.predict_proba(target)[:,1]


class IntegratedFilter(CertifiedFilter):
    def _features(self,pid,views):
        base=super()._features(pid,views)
        p=np.clip(self.shared_scores,1e-4,1-1e-4)
        return np.column_stack([base,np.log(p/(1-p))/4])


class WorkloadOptimizer:
    def __init__(self,bench,seed,oracle,catalog,helper,row_vectors,query_vectors):
        self.bench,self.seed,self.oracle,self.catalog=bench,seed,oracle,catalog
        self.index={p:i for i,p in enumerate(bench.preds)}
        embeddings=np.asarray([bench.pred_emb[p] for p in bench.preds])
        self.similarity=np.clip(embeddings@embeddings.T,0,1)
        self.operator=IntegratedFilter(oracle,catalog,bench.texts,helper,bench.embedder,
                                     CertConfig(**{**OPERATOR,'shape_n':0}),bench.row_pca)
        self.samples={p:np.zeros(0,dtype=int) for p in bench.preds}
        self.permutations={p:np.random.default_rng(seed*1000+30000+i).permutation(len(bench.row_ids))
                           for i,p in enumerate(bench.preds)}
        self.features={}
        for p in bench.preds:
            x=row_vectors
            q=np.broadcast_to(query_vectors[p],x.shape)
            self.features[p]=np.concatenate([x,q,x*q,np.abs(x-q)],axis=1)
        self.history=[]
        self.decisions=[]
        self.sample_calls={p:0 for p in bench.preds}
        self.last_error={}

    def acquire(self,p,count):
        old=len(self.samples[p])
        rows=self.permutations[p][old:old+count]
        with self.oracle.meter.scope(p):
            y=self.oracle.label(p,rows,purpose='workload_training')
        n=len(self.bench.row_ids)
        labels=np.full(n,-1,dtype=np.int8)
        provenance=np.zeros(n,dtype=np.int8)
        labels[rows],provenance[rows]=y,ORACLE
        self.catalog.register(View(p,self.bench.texts[p],self.bench.oracle_model,labels,provenance))
        self.samples[p]=np.r_[self.samples[p],rows]
        self.sample_calls[p]+=len(rows)

    def rank(self,remaining):
        support=np.zeros(len(self.index))
        for p in self.history:
            support=np.maximum(support,self.similarity[:,self.index[p]])
        choices=[]
        for p in remaining:
            i=self.index[p]
            other=[self.index[q] for q in remaining if q!=p]
            marginal=float(np.maximum(self.similarity[other,i]-support[other],0).sum())
            fraction=len(self.samples[p])/len(self.bench.row_ids)
            cost=max(.1,1-support[i]-fraction)
            uncertainty=self.last_error.get(p,.15)
            score=(1+marginal)/(cost+uncertainty)
            choices.append((score,p,marginal,cost))
        return sorted(choices,key=lambda r:(-r[0],self.index[r[1]]))

    def prepare(self,p):
        # Exclude current query labels from shared predictions so validation of
        # current-query adaptation cannot see its held-out target labels indirectly.
        others=[q for q in self.bench.preds if q!=p and len(self.samples[q])]
        x=np.concatenate([self.features[q][self.samples[q]] for q in others])
        y=np.concatenate([self.catalog.get(q).labels[self.samples[q]] for q in others])
        self.operator.shared_scores=fit_predict(x,y,self.features[p])
        views=self.operator._candidates(p,None)
        views=sorted(views,key=lambda v:-self.similarity[self.index[p],self.index[v.predicate_id]])[:10]
        rows=self.samples[p]
        labels=self.catalog.get(p).labels[rows]
        # Fixed two-fold OOF assessment, entirely within paid training observations.
        choices=[]
        for k in sorted(set(min(v,len(views)) for v in [0,1,2,4,8,10])):
            f=self.operator._features(p,views[:k])
            prediction=np.empty(len(rows))
            for fold in (0,1):
                test=np.arange(len(rows))%2==fold
                prediction[test]=fit_predict(f[rows[~test]],labels[~test],f[rows[test]])
            errors=(prediction-labels)**2
            loss=float(errors.mean())
            se=float(errors.std(ddof=1)/np.sqrt(len(errors)))
            choices.append((loss,k,se))
        best=min(choices)
        # One-standard-error rule prefers smaller k when evidence is weak.
        selected=min((c for c in choices if c[0]<=best[0]+best[2]),key=lambda c:c[1])
        self.last_error[p]=selected[0]
        return [v.predicate_id for v in views[:selected[1]]],selected

    def run(self,order):
        for p in order:
            self.acquire(p,50)
        remaining=list(order)
        query_rows=[]
        targets=Targets(.9,.9,.05)
        while remaining:
            ranking=self.rank(remaining)
            p=ranking[0][1]
            selected,assessment=self.prepare(p)
            # A paid exploratory batch can improve the selected query and all
            # pending queries through its partial view/shared-model observations.
            # Use uncertainty and observed learning gain, not query index decay.
            while len(self.samples[p])<200 and assessment[0]>.03:
                previous=assessment[0]
                batch=50
                self.acquire(p,batch)
                selected,assessment=self.prepare(p)
                expected_saved=len(self.bench.row_ids)*max(previous-assessment[0],0)
                future=ranking[0][2]/max(len(remaining)-1,1)
                self.decisions.append(dict(seed=self.seed,predicate_id=p,samples=len(self.samples[p]),
                    k=len(selected),validation_brier=assessment[0],estimated_gain=expected_saved*(1+future),
                    training_cost=batch))
                if expected_saved*(1+future)<=batch:
                    break
            # Reconsider priority after learning. If priority changes, the paid
            # partial view remains available while another query is completed.
            next_p=self.rank(remaining)[0][1]
            if next_p!=p:
                p=next_p
                selected,assessment=self.prepare(p)
            i=self.index[p]
            before=self.oracle.meter.calls
            with self.oracle.meter.scope(p):
                result=self.operator.run(p,targets,np.random.default_rng(40000+self.seed*100+i),given_views=selected)
            calls=self.oracle.meter.calls-before
            query_rows.append(evaluate(self.bench,p,result,self.seed,'integrated',calls+self.sample_calls[p],
                                       training_calls=self.sample_calls[p],selected_k=len(selected),
                                       query_index=len(self.history)))
            self.history.append(p)
            remaining.remove(p)
            print(f'{self.bench.dataset} {self.seed} integrated {len(self.history)}/{len(order)}',flush=True)
        assert sum(r['oracle_calls'] for r in query_rows)==self.oracle.meter.calls
        return query_rows


def evaluate(bench,p,result,seed,method,calls,**extra):
    truth=bench.truth[p]  # evaluation-only, never used by optimizer
    tp=int((truth&result.mask).sum())
    precision=tp/int(result.mask.sum()) if result.mask.any() else 1.
    recall=tp/int(truth.sum()) if truth.any() else 1.
    return dict(dataset=bench.dataset,seed=seed,method=method,predicate_id=p,oracle_calls=calls,
                precision=precision,recall=recall,met=precision>=.9 and recall>=.9,
                stats=json.dumps(result.stats,default=str),**extra)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=['dbpedia','goemotions'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--output',default='integrated_workload_v1')
    args=parser.parse_args()
    configure_encoder(str(ROOT.parent/'all‑MiniLM‑L6‑v2_local'))
    out=ROOT/'experiments/results'/args.output
    out.mkdir(parents=True,exist_ok=True)
    summary,queries,decisions,orders=[],[],[],{}
    for dataset in args.datasets:
        bench=Bench(dataset)
        start=time.perf_counter()
        pca=PCA(n_components=32,svd_solver='full').fit(bench.row_emb)
        scale=np.maximum(np.sqrt(pca.explained_variance_),1e-8)
        x=pca.transform(bench.row_emb)/scale
        qs={p:pca.transform(bench.pred_emb[p][None,:])[0]/scale for p in bench.preds}
        preparation=time.perf_counter()-start
        # Common baseline PCA costs are warmed for both methods.
        _=bench.row_pca
        for seed in args.seeds:
            order=np.random.default_rng(10000+seed).permutation(bench.preds).tolist()
            orders[f'{dataset}/{seed}']=order
            for method in ['semviews','integrated']:
                oracle=bench.oracle0.clone()
                catalog=Catalog(dataset,len(bench.row_ids))
                helper=bench.helper0.clone(oracle.meter) if bench.helper0 is not None else None
                start=time.perf_counter()
                if method=='integrated':
                    optimizer=WorkloadOptimizer(bench,seed,oracle,catalog,helper,x,qs)
                    rows=optimizer.run(order)
                    decisions.extend(dict(dataset=dataset,**d) for d in optimizer.decisions)
                else:
                    operator=CertifiedFilter(oracle,catalog,bench.texts,helper,bench.embedder,
                                             CertConfig(**OPERATOR),bench.row_pca)
                    rows=[]
                    for qi,p in enumerate(order):
                        before=oracle.meter.calls
                        with oracle.meter.scope(p):
                            result=operator.run(p,Targets(.9,.9,.05),np.random.default_rng(40000+seed*100+bench.preds.index(p)))
                        rows.append(evaluate(bench,p,result,seed,method,oracle.meter.calls-before,query_index=qi))
                        print(f'{dataset} {seed} semviews {qi+1}/{len(order)}',flush=True)
                elapsed=time.perf_counter()-start
                record=dict(dataset=dataset,seed=seed,method=method,oracle_calls=oracle.meter.calls,
                            baseline_calls=len(bench.preds)*len(bench.row_ids),queries=len(rows),
                            saved_fraction=1-oracle.meter.calls/(len(bench.preds)*len(bench.row_ids)),
                            training_calls=int(oracle.meter.calls_by_purpose.get('workload_training',0)),
                            helper_calls=oracle.meter.helper_calls,tokens_in=oracle.meter.tokens_in,tokens_out=oracle.meter.tokens_out,
                            min_precision=min(r['precision'] for r in rows),min_recall=min(r['recall'] for r in rows),
                            queries_met=sum(r['met'] for r in rows),all_targets=all(r['met'] for r in rows),
                            wall_seconds=elapsed,extra_preparation_seconds=preparation if method=='integrated' else 0,
                            purpose_counts=json.dumps(dict(oracle.meter.calls_by_purpose)))
                summary.append(record); queries.extend(rows)
                for name,values in [('summary',summary),('queries',queries),('decisions',decisions)]:
                    pd.DataFrame(values).to_csv(out/f'{name}.csv',index=False)
                print(json.dumps(record),flush=True)
    paths=[Path(__file__),ROOT/'src/semviews/operators/region_filter.py',ROOT/'src/semviews/catalog/__init__.py',ROOT/'configs/experiments/sprint.yaml']
    for dataset in args.datasets:
        paths.extend([ROOT/f'data/datasets/{dataset}.parquet',ROOT/f'data/tapes/{dataset}__oracle-llama.parquet',ROOT/f'data/tapes/{dataset}__helper.parquet'])
    manifest=dict(arguments=vars(args),orders=orders,operator=OPERATOR,targets=dict(precision=.9,recall=.9,delta=.05),
                  versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','sentence-transformers']},
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()},
                  parameters=dict(initial_samples=50,increment=50,max_samples=200,k_candidates=[0,1,2,4,8,10],brier_stop=.03),
                  limitations='Exploratory heuristic, not an unbiased estimator of marginal certified cost. All budget/selection decisions use paid labels only. Original certification retained. Per-query RNG streams differ from prior experiments. No implication propagation.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
