"""Original SemViews plus dynamic workload ordering and nonzero adaptive k."""
import os
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quick_planned_replay import ROOT,configure_encoder
from marginal_dynamic_replay import MarginalScheduler
from integrated_workload_replay import evaluate
from semviews.catalog import Catalog
from semviews.operators.region_filter import CertifiedFilter,CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import Bench,OPERATOR


class AdaptiveKFilter(CertifiedFilter):
    def __init__(self,*args,similarity,index,**kwargs):
        super().__init__(*args,**kwargs)
        self.similarity,self.index=similarity,index
        self.k_log=[]

    def _candidates(self,pid,given):
        if given is not None:
            return super()._candidates(pid,given)
        views=self.catalog.others(pid)
        views=sorted(views,key=lambda v:(-self.similarity[self.index[pid],self.index[v.predicate_id]],self.index[v.predicate_id]))[:self.cfg.n_candidates]
        if not views:
            self.k_log.append(dict(predicate_id=pid,k=0,available=0))
            return []
        # Similarity-relative cutoff plus redundancy penalty. k >= 1 whenever
        # a view exists; no additional labels, proxy fitting or helper calls.
        chosen=[views[0]]
        best=float(self.similarity[self.index[pid],self.index[views[0].predicate_id]])
        for view in views[1:]:
            relevance=float(self.similarity[self.index[pid],self.index[view.predicate_id]])
            redundancy=max(float(self.similarity[self.index[view.predicate_id],self.index[v.predicate_id]]) for v in chosen)
            if relevance>=.7*best and relevance*(1-.5*redundancy)>=.35*best:
                chosen.append(view)
        self.k_log.append(dict(predicate_id=pid,k=len(chosen),available=len(views)))
        return chosen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=['dbpedia','goemotions'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--output',default='dynamic_adaptive_k_v1')
    args=parser.parse_args()
    configure_encoder(str(ROOT.parent/'all‑MiniLM‑L6‑v2_local'))
    out=ROOT/'experiments/results'/args.output
    out.mkdir(parents=True,exist_ok=True)
    summaries,queries,k_logs,decisions=[],[],[],[]
    for dataset in args.datasets:
        bench=Bench(dataset)
        _=bench.row_pca
        for seed in args.seeds:
            order=np.random.default_rng(10000+seed).permutation(bench.preds).tolist()
            for method in ['semviews','dynamic_adaptive_k']:
                oracle=bench.oracle0.clone()
                catalog=Catalog(dataset,len(bench.row_ids))
                helper=bench.helper0.clone(oracle.meter) if bench.helper0 else None
                scheduler=MarginalScheduler(bench)
                common=dict(oracle=oracle,catalog=catalog,texts=bench.texts,helper=helper,embedder=bench.embedder,
                            cfg=CertConfig(**OPERATOR),row_features=bench.row_pca)
                op=CertifiedFilter(**common) if method=='semviews' else AdaptiveKFilter(**common,similarity=scheduler.similarity,index=scheduler.index)
                remaining=list(order)
                rows=[]
                start=time.perf_counter()
                while remaining:
                    if method=='semviews':
                        pid=remaining[0]
                    else:
                        candidates=scheduler(bench,remaining,catalog,rows)
                        pid=candidates[0]['predicate_id']
                        decisions.append(dict(dataset=dataset,seed=seed,query_index=len(rows),**candidates[0]))
                    before=oracle.meter.calls
                    with oracle.meter.scope(pid):
                        result=op.run(pid,Targets(.9,.9,.05),np.random.default_rng(40000+seed*100+bench.preds.index(pid)))
                    rows.append(evaluate(bench,pid,result,seed,method,oracle.meter.calls-before,query_index=len(rows)))
                    remaining.remove(pid)
                    print(dataset,seed,method,len(rows),flush=True)
                elapsed=time.perf_counter()-start
                if method!='semviews':
                    assert all(r['k']>=1 for r in op.k_log if r['available']>0)
                    assert sum(r['k']==0 for r in op.k_log)==1
                    k_logs.extend(dict(dataset=dataset,seed=seed,**r) for r in op.k_log)
                record=dict(dataset=dataset,seed=seed,method=method,oracle_calls=oracle.meter.calls,
                    saved_fraction=1-oracle.meter.calls/(len(bench.preds)*len(bench.row_ids)),
                    min_precision=min(r['precision'] for r in rows),min_recall=min(r['recall'] for r in rows),
                    queries_met=sum(r['met'] for r in rows),all_targets=all(r['met'] for r in rows),
                    wall_seconds=elapsed,helper_calls=oracle.meter.helper_calls,
                    purpose_counts=json.dumps(dict(oracle.meter.calls_by_purpose)))
                summaries.append(record);queries.extend(rows)
                for name,records in [('summary',summaries),('queries',queries),('k_choices',k_logs),('decisions',decisions)]:
                    pd.DataFrame(records).to_csv(out/f'{name}.csv',index=False)
                print(json.dumps(record),flush=True)
    manifest=dict(arguments=vars(args),operator=OPERATOR,targets=dict(precision=.9,recall=.9,delta=.05),
                  k_rule=dict(max_candidates=10,relative_relevance=.7,redundancy_weight=.5,relative_gain=.35,min_nonempty_k=1),
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'src/semviews/operators/region_filter.py',ROOT/'experiments/marginal_dynamic_replay.py']},
                  notes='Only query order and candidate view selection differ. Original fit/features/shape/refit/certification/closing. Parameters predeclared; no test-label tuning.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
