"""Order-only implication ablation. No held-out labels enter scheduling."""
import json
import time
import numpy as np
import pandas as pd
import feedback_order_replay as feedback
from quick_planned_replay import ROOT, configure_encoder
from semviews.workloads.runner import Bench

# Manually supplied semantic assumptions, independent of tape outcomes.
PARENTS = {
 'person':'agent', 'organization':'agent', 'athlete':'person',
 'politician':'person', 'cleric':'person', 'artist':'person',
 'company':'organization', 'sports_team':'organization',
 'educational_institution':'organization', 'broadcaster':'organization',
 'winter_sport_player':'athlete', 'soccer_player':'athlete', 'gymnast':'athlete',
 'building':'place', 'natural_place':'place', 'settlement':'place',
 'mountain':'natural_place', 'lake':'natural_place', 'town':'settlement',
 'animal':'species', 'plant':'species', 'fish':'animal', 'amphibian':'animal',
 'musical_work':'work', 'periodical':'work', 'sports_event':'event',
 'election':'event', 'tournament':'sports_event', 'team_season':'sports_season',
}
EDGES = set()
for child in PARENTS:
    parent = PARENTS[child]
    while parent:
        EDGES.add(('dbpedia/'+child, 'dbpedia/'+parent))
        parent = PARENTS.get(parent)
original_score = feedback.score_candidates

def implication_score(bench, remaining, catalog, history):
    candidates = original_score(bench, remaining, catalog, history)
    n = len(bench.row_ids)
    # Estimate selectivity from completed views only. Unobserved predicates use 0.5.
    rates = {}
    for p, v in catalog.views.items():
        known = v.labels >= 0
        rates[p] = float(v.labels[known].mean()) if known.any() else .5
    for item in candidates:
        p = item['predicate_id']
        inferred = np.zeros(n, dtype=bool)
        for v in catalog.others(p):
            if (v.predicate_id, p) in EDGES:
                inferred |= v.labels == 1
            if (p, v.predicate_id) in EDGES:
                inferred |= v.labels == 0
        future = sum(rates.get(p, .5) if (p,q) in EDGES else
                     1-rates.get(p,.5) if (q,p) in EDGES else 0
                     for q in remaining if q != p)
        item['implication_support'] = float(inferred.mean())
        item['implication_future'] = future / max(len(remaining)-1, 1)
        item['score'] += item['implication_support'] + .25 * item['implication_future']
    return sorted(candidates, key=lambda r: (-r['score'], bench.preds.index(r['predicate_id'])))

if __name__ == '__main__':
    configure_encoder(str(ROOT.parent / 'all‑MiniLM‑L6‑v2_local'))
    bench = Bench('dbpedia')
    output = ROOT / 'experiments/results/implication_order_dbpedia'
    summaries, queries, decisions = [], [], []
    for seed in (0, 1, 2):
        for method in ('feedback', 'implication'):
            feedback.score_candidates = original_score if method == 'feedback' else implication_score
            start = time.perf_counter()
            s, rows, ds = feedback.run_method(bench, method, seed, 1)
            s['elapsed_seconds'] = time.perf_counter()-start
            summaries.append(s)
            queries.extend(rows)
            decisions.extend(ds)
            for suffix, records in [('summary',summaries), ('queries',queries), ('decisions',decisions)]:
                pd.DataFrame(records).to_csv(str(output)+'_'+suffix+'.csv', index=False)
            print(json.dumps(s), flush=True)
    with open(str(output)+'_edges.json', 'w') as f:
        json.dump(sorted(EDGES), f, indent=2)
