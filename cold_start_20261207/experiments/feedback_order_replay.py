"""Compare query orders with shared catalogs and continuous sampling streams.

Offline tape replay: the scheduler sees only view coverage and paid call counts,
never held-out truth or precision/recall. Scores are heuristic, not certified savings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quick_planned_replay import ROOT, configure_encoder, planned_order
from semviews.catalog import Catalog
from semviews.operators.reuse_filter import Targets
from semviews.workloads.runner import Bench


def score_candidates(bench, remaining, catalog, history, weights=None, marginal=False):
    """Rank by coverage-weighted similarity, estimated cost, and future reach.

    Estimate cost using a similarity-weighted mean of the actual calls observed
    on completed predicates. Coverage is the fraction of rows known in each view.
    No labels of remaining predicates or quality outcomes are used by the planner.
    """
    index = {p: i for i, p in enumerate(bench.preds)}
    emb = np.asarray([bench.pred_emb[p] for p in bench.preds])
    similarity = np.maximum(emb @ emb.T, 0)
    scores = []
    for p in remaining:
        i = index[p]
        view_support = max((float(similarity[i, index[v.predicate_id]]) * v.coverage
                            for v in catalog.others(p) if v.predicate_id in index), default=0.0)
        if history:
            history_weights = np.array([similarity[i, index[r['predicate_id']]] for r in history]) ** 4
            calls = np.array([r['oracle_calls'] for r in history], dtype=float)
            estimate = float(np.average(calls, weights=history_weights)) if history_weights.sum() else float(calls.mean())
        else:
            estimate = float(len(bench.row_ids))
        future = [similarity[i, index[q]] for q in remaining if q != p]
        if marginal:
            future = [max(0.0, float(similarity[index[q], i]) - max(
                (float(similarity[index[q], index[v.predicate_id]]) * v.coverage
                 for v in catalog.others(q) if v.predicate_id in index), default=0.0))
                for q in remaining if q != p]
        reach = float(np.mean(future)) if future else 0.0
        support_w, reach_w, cost_w = weights or (1.0, 0.25, 0.5)
        score = support_w * view_support + reach_w * reach - cost_w * estimate / len(bench.row_ids)
        scores.append(dict(predicate_id=p, score=score, view_support=view_support,
                           estimated_calls=estimate, future_reach=reach))
    return sorted(scores, key=lambda x: (-x['score'], index[x['predicate_id']]))


def run_method(bench, method, seed, batch_size, cfg_overrides=None, weights=None, marginal=False, cost_model=None):
    targets = Targets(.9, .9, .05)
    catalog = Catalog(bench.dataset, len(bench.row_ids))
    rng = np.random.default_rng(seed)
    random_order = list(bench.preds)
    np.random.default_rng(10000 + seed).shuffle(random_order)
    static_order = planned_order(bench)
    remaining = list(bench.preds)
    history, decisions = [], []
    while remaining:
        batch = len(history) // batch_size
        candidates = score_candidates(bench, remaining, catalog, history, weights, marginal)
        if cost_model is not None:
            for item in candidates:
                features = [item['view_support'], item['future_reach'],
                            item['estimated_calls'] / len(bench.row_ids), len(history) / len(bench.preds)]
                if hasattr(cost_model, 'query_prior_'):
                    features.append(cost_model.query_prior_.get(item['predicate_id'], cost_model.default_prior_))
                item['score'] = -float(cost_model.predict(np.asarray([features]))[0])
            candidates.sort(key=lambda item: -item['score'])
        if method == 'random':
            order = [p for p in random_order if p in remaining][:batch_size]
        elif method == 'static':
            order = [p for p in static_order if p in remaining][:batch_size]
        else:
            order = [r['predicate_id'] for r in candidates[:batch_size]]
        for rank, item in enumerate(candidates, 1):
            decisions.append(dict(dataset=bench.dataset, seed=seed, method=method, batch=batch,
                                  catalog_views=len(catalog.views), rank=rank,
                                  selected=item['predicate_id'] in order, **item))
        rows = bench.run('semviews', order, seed, targets, 'feedback', method,
                         catalog=catalog, rng=rng, cfg_overrides=cfg_overrides)
        for row in rows:
            row['batch'] = batch
            row['method_order'] = method
            row['query_idx'] = len(history)
            history.append(row)
        remaining = [p for p in remaining if p not in order]
    f = pd.DataFrame(history)
    baseline = len(bench.row_ids) * len(f)
    summary = dict(dataset=bench.dataset, seed=seed, method=method, queries=len(f),
                   oracle_calls=int(f.oracle_calls.sum()), baseline_calls=baseline,
                   saved_fraction=1-f.oracle_calls.sum()/baseline,
                   min_precision=float(f.precision.min()), min_recall=float(f.recall.min()),
                   all_targets=bool(f.met.all()))
    return summary, history, decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dbpedia')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--model-path', default=str(ROOT.parent / 'all‑MiniLM‑L6‑v2_local'))
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error('--batch-size must be positive')
    configure_encoder(args.model_path)
    bench = Bench(args.dataset)
    summary, rows, decisions = [], [], []
    for seed in args.seeds:
        for method in ('random', 'static', 'feedback'):
            s, r, d = run_method(bench, method, seed, args.batch_size)
            summary.append(s); rows.extend(r); decisions.extend(d)
            print(json.dumps(s, ensure_ascii=False), flush=True)
    output = ROOT / 'experiments' / 'results'
    tag = f'feedback_{args.dataset}_b{args.batch_size}_seeds_' + '-'.join(map(str, args.seeds))
    for name, data in [('summary', summary), ('queries', rows), ('decisions', decisions)]:
        pd.DataFrame(data).to_csv(output / f'{tag}_{name}.csv', index=False)
    print('Saved', output / tag, flush=True)


if __name__ == '__main__':
    main()
