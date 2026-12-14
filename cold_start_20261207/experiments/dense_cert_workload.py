"""Third exploratory pilot: eliminate a restrictive certification search cutoff.

Current workload labels remain fully paid. No new data, reduced targets or
unpaid evaluation labels. Freeze seed-0 winner before fresh seeds 5/6.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
import full_dbpedia_workload as full
import warm_workload_replay as warm
from dense_certificate_plan import DenseCertificatePlan
from quick_planned_replay import ROOT,configure_encoder
from semviews.workloads.runner import Bench

GRID=(50,100,200,400,800,1600,2400,3200,4000,4500,4800)
PROFILES={
    'dense_joint':dict(shared=True,fine=False,small=False),
    'dense_joint_lexical':dict(shared=True,fine=False,small=False,lexical=True),
    'dense_local_control':dict(shared=False,fine=False,small=False),
    'dense_local_lexical':dict(shared=False,fine=False,small=False,lexical=True),
    'dense_joint_lexical_fine':dict(shared=True,fine=True,small=False,lexical=True),
}


class DenseWarm(DenseCertificatePlan,warm.WarmFilter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cfg.n_grid=GRID


def execute(bench,profile,seed,out):
    result=warm.run(bench,profile,seed,out)
    result['operator'].update(n_grid=GRID,q_grid=80 if PROFILES[profile]['fine'] else 40)
    result['certification_fraction_limit']=1.0
    (out/f'seed{seed}_{profile}/summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    full.write_summary(out)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--after-warm-stage',action='store_true')
    ap.add_argument('--output',default='dense_cert_dbpedia_5k40_20261202')
    args=ap.parse_args()
    if args.after_warm_stage:
        previous=ROOT/'experiments/results/warm_dbpedia_5k40_20261202'
        while True:
            selection=previous/'selection.json'
            if selection.exists():
                selected=json.loads(selection.read_text())['selected']
                if all((previous/f'seed{s}_{p}/summary.json').exists() for s in (3,4) for p in ('baseline',selected)):
                    d=pd.read_csv(previous/'summary.csv')
                    a=d[(d.seed.isin([3,4]))&(d.profile==selected)]
                    b=d[(d.seed.isin([3,4]))&(d.profile=='baseline')]
                    if 1-a.oracle_calls.sum()/b.oracle_calls.sum()>=.1 and a.all_targets.all():
                        print('Previous frozen configuration reached the goal; skipping optional third stage.',flush=True)
                        return
                    break
            print('Waiting for the warm-stage frozen confirmation',flush=True)
            time.sleep(5)
    out=ROOT/'experiments/results'/args.output
    out.mkdir(exist_ok=True)
    configure_encoder(str(ROOT.parent/'all‑MiniLM‑L6‑v2_local'))
    bench=Bench('dbpedia')
    pca=PCA(n_components=32,random_state=0).fit(bench.row_emb)
    z=pca.transform(bench.row_emb)
    scale=np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    bench.shared_row_vectors=z/scale
    bench._row_pca=(z/z.std(axis=0,keepdims=True)).astype(np.float64)*.5
    bench.shared_query_vectors={p:pca.transform(bench.pred_emb[p][None,:])[0]/scale for p in bench.preds}
    bench.lexical_features=TfidfVectorizer(max_features=8000,min_df=2,ngram_range=(1,2),
        sublinear_tf=True,stop_words='english').fit_transform(bench.rows.text)*4.
    # Patch only this process's experiment factory; original source files and
    # the other stages' running interpreters are untouched.
    warm.WarmFilter=DenseWarm
    warm.PROFILES=PROFILES
    manifest=dict(dataset='dbpedia',rows=5000,predicates=bench.preds,pilot_seed=0,validation_seeds=[5,6],
        targets=dict(precision=.9,recall=.9,delta=.05),profiles=PROFILES,
        certification_grid=GRID,fraction_limit=1.0,region_grids=[40,80],
        reason='Original search caps certification draws below .7 of each region and max 1600. Rare predicates may require a higher fraction to certify recall. Search larger sample sizes; keep fresh exact hypergeometric bounds, split delta, training and quality requirements unchanged.',
        baseline='Original unmodified SemViews, matched table/helper/seed-specific query RNG; all warmup/active/certification/closing calls counted.',
        selection='Minimum calls among all-passing shared pilot arms only; freeze before seeds 5/6. Goal needs >=10% aggregate reduction and 80/80 confirmation queries passing.',
        additional_factors='Same paid warmup, shared conditional LR, OOF view k and marginal scheduler as warm stage. Lexical variants explicit and paired with no-shared controls. Only extra primary factor here is expanded certification planning search.',
        pilot_update='Added dense+lexical+q_grid80 on seed 0 before any proposed confirmation method was executed. Interrupted seed5 baseline prefix and initial manifest/selection retained. No seed5/6 proposed costs or quality used for selection.',
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'experiments/dense_certificate_plan.py',ROOT/'experiments/warm_workload_replay.py']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    full.run(bench,'baseline',0,out)
    full.write_summary(out)
    for p in PROFILES:
        execute(bench,p,0,out)
    d=pd.read_csv(out/'summary.csv')
    eligible=d[(d.seed==0)&d.all_targets&d.profile.isin(['dense_joint','dense_joint_lexical','dense_joint_lexical_fine'])]
    best=eligible.sort_values('oracle_calls').iloc[0].profile if len(eligible) else 'dense_joint'
    (out/'selection.json').write_text(json.dumps(dict(selected=best,pilot_seed=0,validation_seeds=[5,6]),indent=2),encoding='utf-8')
    for seed in (5,6):
        full.run(bench,'baseline',seed,out)
        full.write_summary(out)
        execute(bench,best,seed,out)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
