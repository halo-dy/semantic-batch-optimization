"""Adaptive order-only scheduling with marginal coverage and online cost learning.

Only embeddings, catalog contents and completed-query call counts enter scoring.
No implication edges, held-out labels or quality measurements are used.
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
import feedback_order_replay as feedback
from quick_planned_replay import ROOT, configure_encoder
from semviews.workloads.runner import Bench


class MarginalScheduler:
    def __init__(self, bench):
        self.index = {p: i for i, p in enumerate(bench.preds)}
        embeddings = np.asarray([bench.pred_emb[p] for p in bench.preds])
        self.similarity = np.clip(embeddings @ embeddings.T, 0, 1)
        self.observations = []
        self.pending = {}
        self.seen = 0

    def __call__(self, bench, remaining, catalog, history):
        # Train only on features recorded before the completed query executed.
        for row in history[self.seen:]:
            p = row['predicate_id']
            self.observations.append((self.pending[p], row['oracle_calls']/len(bench.row_ids)))
        self.seen = len(history)
        ids = [self.index[p] for p in remaining]
        views = [v for v in catalog.views.values() if v.predicate_id in self.index]
        support = np.zeros(len(bench.preds))
        for view in views:
            support = np.maximum(support, self.similarity[:, self.index[view.predicate_id]] * view.coverage)
        # Shrunk linear model learns actual cost from pre-execution support.
        # Prior cost is 1 - support. Ridge strength is fixed before experiments.
        prior = np.array([1., -1.])
        coefficients = prior
        if self.observations:
            x = np.asarray([r[0] for r in self.observations])
            y = np.asarray([r[1] for r in self.observations])
            coefficients = np.linalg.solve(x.T @ x + 2*np.eye(2), x.T @ y + 2*prior)
        scores = []
        for p, i in zip(remaining, ids):
            features = np.array([1., support[i]])
            self.pending[p] = features.copy()
            cost = float(np.clip(features @ coefficients, .05, 1.))
            others = [j for j in ids if j != i]
            # Count only improvement over existing support, avoiding rewarding
            # queries that merely duplicate the catalog's current coverage.
            gains = np.maximum(self.similarity[others, i] - support[others], 0)
            future_gain = float(gains.sum())
            score = future_gain / max(cost, .05)
            scores.append(dict(predicate_id=p, score=score, view_support=float(support[i]),
                               estimated_calls=cost*len(bench.row_ids),
                               future_reach=future_gain))
        return sorted(scores, key=lambda r: (-r['score'], self.index[r['predicate_id']]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dbpedia')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    args = parser.parse_args()
    configure_encoder(str(ROOT.parent / 'all‑MiniLM‑L6‑v2_local'))
    bench = Bench(args.dataset)
    original = feedback.score_candidates
    summaries, queries, decisions = [], [], []
    output = ROOT / f'experiments/results/marginal_dynamic_{args.dataset}'
    for seed in args.seeds:
        for method in ('feedback', 'marginal'):
            feedback.score_candidates = original if method == 'feedback' else MarginalScheduler(bench)
            start = time.perf_counter()
            summary, rows, ds = feedback.run_method(bench, method, seed, 1)
            summary['elapsed_seconds'] = time.perf_counter()-start
            summaries.append(summary)
            queries.extend(rows)
            decisions.extend(ds)
            for suffix, values in [('summary',summaries), ('queries',queries), ('decisions',decisions)]:
                pd.DataFrame(values).to_csv(str(output)+'_'+suffix+'.csv', index=False)
            print(json.dumps(summary), flush=True)
    feedback.score_candidates = original


if __name__ == '__main__':
    main()
