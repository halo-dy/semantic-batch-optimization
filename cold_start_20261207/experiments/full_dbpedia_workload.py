"""Complete recorded DBpedia workload: factorial, frozen selection and held-out replay.

Never promises a gain: all arms, failures, and training costs are retained.
Independent per-predicate RNG; fresh catalogs; unchanged certification/targets.
"""
import os
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from quick_planned_replay import ROOT, configure_encoder
from dynamic_adaptive_k_replay import AdaptiveKFilter
from marginal_dynamic_replay import MarginalScheduler
from semviews.catalog import Catalog
from semviews.operators.region_filter import CertifiedFilter, CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import Bench, OPERATOR

PROFILES = {}
for shared, topk, dynamic in itertools.product((False, True), repeat=3):
    name = '_'.join(k for k, flag in [('shared',shared),('topk',topk),('dynamic',dynamic)] if flag) or 'baseline'
    PROFILES[name] = dict(shared=shared, topk=topk, dynamic=dynamic, small_budget=False)
PROFILES['budget_only'] = dict(shared=False, topk=False, dynamic=False, small_budget=True)
PROFILES['shared_budget'] = dict(shared=True, topk=False, dynamic=False, small_budget=True)
PROFILES['combined_budget'] = dict(shared=True, topk=True, dynamic=True, small_budget=True)
PROFILES['hint_local_control'] = dict(shared=True, topk=False, dynamic=False, small_budget=False, local_only=True)
PROFILES['combined_calibrated'] = dict(shared=True, topk=True, dynamic=True, small_budget=True, calibrate=True)
PROFILES['calibration_only'] = dict(shared=False, topk=False, dynamic=False, small_budget=False, calibrate=True)
PROFILES['budget_calibrated'] = dict(shared=False, topk=False, dynamic=False, small_budget=True, calibrate=True)


class SharedAdaptiveFilter(AdaptiveKFilter):
    """A shared query-conditioned LR supplies a feature to the original local LR.

    Only uniform shaping labels persist across queries. Active labels influence
    the current fit only. Fresh certification/closing are inherited verbatim.
    """
    def __init__(self,*args,flags,row_vectors,query_vectors,**kwargs):
        super().__init__(*args,**kwargs)
        self.flags=flags
        self.x=row_vectors
        self.q=query_vectors
        self.past_x=[]
        self.past_y=[]

    def _candidates(self,pid,given):
        if self.flags['topk']:
            return super()._candidates(pid,given)
        return CertifiedFilter._candidates(self,pid,given)

    def _features(self,pid,views):
        base=CertifiedFilter._features(self,pid,views)
        if self.flags['shared']:
            q=np.broadcast_to(self.q[pid],self.x.shape)
            self.current_x=np.concatenate([self.x,q,self.x*q,np.abs(self.x-q)],axis=1)
            if self.cfg.use_helper and self.helper is not None and self.helper.has(pid):
                # Reuse the already acquired helper feature; no extra helper access.
                self.current_x=np.column_stack([self.current_x,base[:,2*len(views)]])
        return base

    def _fit_score(self,F,rows,y,n_unknown):
        if not self.flags['shared']:
            return CertifiedFilter._fit_score(self,F,rows,y,n_unknown)
        old_x=[] if self.flags.get('local_only') else self.past_x
        old_y=[] if self.flags.get('local_only') else self.past_y
        X=np.concatenate(old_x+[self.current_x[rows]])
        Y=np.concatenate(old_y+[y])
        if len(np.unique(Y))<2:
            prediction=np.full(len(F),(Y.sum()+.5)/(len(Y)+1))
        else:
            self.shared_model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
            self.shared_model.fit(X,Y)
            prediction=self.shared_model.predict_proba(self.current_x)[:,1]
        p=np.clip(prediction,1e-4,1-1e-4)
        augmented=np.column_stack([F,np.log(p/(1-p))/4])
        return CertifiedFilter._fit_score(self,augmented,rows,y,n_unknown)

    def retain(self,pid):
        if self.flags['shared']:
            rows=self._shape_rows
            view=self.catalog.get(pid)
            assert (view.provenance[rows]==1).all()
            self.past_x.append(self.current_x[rows].copy())
            self.past_y.append(view.labels[rows].copy())


def run(bench, profile, seed, output):
    flags = PROFILES[profile]
    dest = output / f'seed{seed}_{profile}'
    dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        return json.loads((dest/'summary.json').read_text())
    oracle = bench.oracle0.clone()
    catalog = Catalog(bench.dataset, len(bench.row_ids))
    scheduler = MarginalScheduler(bench)
    cfg = dict(OPERATOR, shared_prior_strength=0.)
    if flags.get('calibrate'):
        cfg['calibrate_uniform']=True
    if flags['small_budget']:
        # Separate factor, not attributed to weight sharing or top-k.
        cfg.update(active_chunk_frac=.005, active_chunk=50)
    helper=bench.helper0.clone(oracle.meter) if bench.helper0 is not None else None
    common = dict(oracle=oracle, catalog=catalog, texts=bench.texts, helper=helper,
                  embedder=bench.embedder, cfg=CertConfig(**cfg), row_features=bench.row_pca)
    operator = SharedAdaptiveFilter(**common, flags=flags, row_vectors=bench.shared_row_vectors,
        query_vectors=bench.shared_query_vectors, similarity=scheduler.similarity, index=scheduler.index)
    remaining = np.random.default_rng(10000+seed).permutation(bench.preds).tolist()
    rows, history, decisions = [], [], []
    began = time.perf_counter()
    while remaining:
        if flags['dynamic']:
            candidates = scheduler(bench, remaining, catalog, history)
            pid = candidates[0]['predicate_id']
            decisions.append(dict(query_index=len(rows), **candidates[0]))
        else:
            pid = remaining[0]
        before, hbefore = oracle.meter.calls, oracle.meter.helper_calls
        qstart = time.perf_counter()
        with oracle.meter.scope(pid):
            result = operator.run(pid, Targets(.9,.9,.05),
                np.random.default_rng(40000+seed*100+bench.preds.index(pid)))
        operator.retain(pid)
        calls = oracle.meter.calls-before
        # Nothing from the evaluation fields is passed to fitting or scheduling.
        history.append(dict(predicate_id=pid, oracle_calls=calls))
        truth = bench.truth[pid]
        tp = int((result.mask & truth).sum())
        precision = tp/int(result.mask.sum()) if result.mask.any() else 1.
        recall = tp/int(truth.sum()) if truth.any() else 1.
        rows.append(dict(seed=seed, profile=profile, query_index=len(rows), predicate_id=pid,
            oracle_calls=calls, helper_calls=oracle.meter.helper_calls-hbefore,
            precision=precision, recall=recall, met=precision>=.9 and recall>=.9,
            n_returned=int(result.mask.sum()), true_positives=tp,
            n_truth=int(truth.sum()), wall_seconds=time.perf_counter()-qstart,
            stats=json.dumps(result.stats, default=str)))
        remaining.remove(pid)
        pd.DataFrame(rows).to_csv(dest/'queries.csv', index=False)
        print(json.dumps({'seed':seed,'profile':profile,'finished':len(rows),'queries':len(bench.preds),
                          'calls':calls,'precision':precision,'recall':recall}), flush=True)
    assert sum(r['oracle_calls'] for r in rows) == oracle.meter.calls
    purposes = dict(oracle.meter.calls_by_purpose)
    assert sum(purposes.values()) == oracle.meter.calls
    if flags['topk']:
        assert all(r['k']>=1 for r in operator.k_log if r['available']>0)
        pd.DataFrame(operator.k_log).to_csv(dest/'k_choices.csv',index=False)
    pd.DataFrame(decisions).to_csv(dest/'decisions.csv', index=False)
    summary = dict(seed=seed, profile=profile, **flags, n_rows=len(bench.row_ids), queries=len(rows),
        oracle_calls=oracle.meter.calls, full_scan_calls=len(bench.row_ids)*len(rows),
        min_precision=min(r['precision'] for r in rows), min_recall=min(r['recall'] for r in rows),
        queries_met=sum(r['met'] for r in rows), all_targets=all(r['met'] for r in rows),
        helper_calls=oracle.meter.helper_calls, wall_seconds=time.perf_counter()-began,
        purpose_counts=purposes, operator=cfg)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps(summary),flush=True)
    return summary


def write_summary(output):
    records=[json.loads(p.read_text()) for p in output.glob('seed*/summary.json')]
    if not records:
        return
    data=pd.DataFrame(records)
    baselines=data[data.profile=='baseline'].set_index('seed').oracle_calls
    data['relative_reduction']=data.apply(lambda r: 1-r.oracle_calls/baselines.get(r.seed,float('nan')),axis=1)
    data['meets_10pct_and_quality']=(data.relative_reduction>=.1)&data.all_targets
    data.to_csv(output/'summary.csv',index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['pilot','validation','all'],default='all')
    ap.add_argument('--profiles',nargs='+',choices=list(PROFILES))
    ap.add_argument('--output',default='full_dbpedia_5k40_20261202')
    ap.add_argument('--dataset',choices=['dbpedia','dbpedia_100k'],default='dbpedia')
    ap.add_argument('--wait-for-embeddings',action='store_true')
    args=ap.parse_args()
    output=ROOT/'experiments/results'/args.output
    output.mkdir(exist_ok=True)
    configure_encoder(str(ROOT.parent/'all‑MiniLM‑L6‑v2_local'))
    embedding_path=ROOT/f'data/cache/rowemb_{args.dataset}.npy'
    while args.wait_for_embeddings and not embedding_path.exists():
        print('Waiting for complete embedding cache',flush=True)
        time.sleep(5)
    if not embedding_path.exists():
        raise RuntimeError('Run prepare_dbpedia_100k_embeddings.py first; no prefix fallback allowed')
    bench=Bench(args.dataset,use_helper_tape=args.dataset=='dbpedia')
    pca=PCA(n_components=32,random_state=0).fit(bench.row_emb)
    sd=np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    projection=pca.transform(bench.row_emb)
    bench.shared_row_vectors=projection/sd
    bench._row_pca=(projection/projection.std(axis=0,keepdims=True)).astype(np.float64)*.5
    bench.shared_query_vectors={p:pca.transform(bench.pred_emb[p][None,:])[0]/sd for p in bench.preds}
    paths=[Path(__file__),ROOT/'experiments/dynamic_adaptive_k_replay.py',
           ROOT/'experiments/marginal_dynamic_replay.py',ROOT/'src/semviews/operators/region_filter.py',
           ROOT/f'data/datasets/{args.dataset}.parquet',ROOT/f'data/tapes/{args.dataset}__oracle-llama.parquet']
    if bench.helper0 is not None:
        paths.append(ROOT/f'data/tapes/{args.dataset}__helper.parquet')
    manifest=dict(dataset=args.dataset,rows=len(bench.row_ids),predicates=bench.preds,
        scope='All rows and queries in the selected recorded relation; dbpedia=5000 rows/40 predicates (paper main workload), dbpedia_100k=100000 rows/8 predicates (scale extension). Neither is the entire public dataset.',
        targets=dict(precision=.9,recall=.9,delta=.05),goal='>=10% aggregate Oracle-call reduction vs original SemViews with all realized queries meeting P/R targets',
        pilot_seed=0,validation_seeds=[1,2],profiles=PROFILES,operator=OPERATOR,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        shared_design='Online query-conditioned LR on row/query/product/absolute-difference and existing helper features; its logit augments original local LR with view features. Uniform historical shaping labels only; current active labels allowed in current fit. hint_local_control removes historical pool to isolate feature/architecture effects.',
        notes='Helper available identically for every arm when its tape exists. Original certificates and closing. Calibration is a separate disclosed extra factor. Paid labels only; no implication propagation. Every completed and failed arm retained. CPU timing is tape replay, not API latency.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if args.stage in ('pilot','all'):
        for name in args.profiles or PROFILES:
            run(bench,name,0,output)
            write_summary(output)
    if args.stage in ('validation','all'):
        pilot=pd.read_csv(output/'summary.csv')
        pilot=pilot[(pilot.seed==0)&pilot.all_targets]
        best=pilot.sort_values('oracle_calls').iloc[0].profile if len(pilot) else 'baseline'
        frozen=dict(selected=best,selection_seed=0,validation_seeds=[1,2],criterion='minimum total calls among all-quality-passing pilot arms')
        (output/'selection.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
        # Always validate the actual three-component design too, even when the
        # exploratory budget factor is what wins the pilot.
        for seed in (1,2):
            for name in dict.fromkeys(['baseline','shared_topk_dynamic',best]):
                run(bench,name,seed,output)
                write_summary(output)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
