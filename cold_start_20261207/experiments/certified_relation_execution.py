"""Certified positive reuse and negative pruning from historical Oracle labels.

Implication is a proposal, never an exact target observation. Relation regions
are fixed before fresh uniform draws. Residual C and relation-region bounds
share delta; a global precision/recall check repairs mistakes with paid labels.
No DERIVED source label is propagated, avoiding inference chains.
"""
import numpy as np
from dense_cert_workload import DenseWarm
from implication_order_replay import EDGES
from semviews.catalog import ORACLE, DERIVED, UNKNOWN
from semviews.certify import hg_lower_count, hg_upper_count
from semviews.operators.reuse_filter import Targets


def relation_regions(catalog, pid, edges=EDGES):
    n=catalog.n_rows
    positive=np.zeros(n,bool)
    negative=np.zeros(n,bool)
    for source in catalog.others(pid):
        paid=source.provenance==ORACLE
        if (source.predicate_id,pid) in edges:
            positive |= paid & (source.labels==1)
        if (pid,source.predicate_id) in edges:
            negative |= paid & (source.labels==0)
    conflicts=positive & negative
    own=catalog.get(pid)
    eligible=np.ones(n,bool) if own is None else own.provenance!=ORACLE
    positive &= eligible & ~conflicts
    negative &= eligible & ~conflicts
    return positive,negative,conflicts & eligible


def global_bounds(labels, provenance, groups):
    """Bounds on returned TP and missed positives for four fixed strata.

Each entry is (rows, accept, initial total-positive lower/upper bound).
All later paid observations tighten those original simultaneous bounds.
"""
    paid=provenance==ORACLE
    known_positive=int((paid & (labels==1)).sum())
    tp_lower=float(known_positive)
    returned=known_positive
    missed=0.
    for rows,accept,bound in groups:
        k=int((paid[rows] & (labels[rows]==1)).sum())
        unknown=int((~paid[rows]).sum())
        if accept:
            tp_lower+=min(unknown,max(float(bound)-k,0.))
            returned+=unknown
        else:
            missed+=min(unknown,max(float(bound)-k,0.))
    precision=1. if returned==0 else tp_lower/returned
    recall=1. if tp_lower+missed==0 else tp_lower/(tp_lower+missed)
    return precision,recall,tp_lower,missed,returned


class CertifiedRelationWarm(DenseWarm):
    relation_sample_n=200

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.relation_log=[]

    def _finish(self,pid,t,known,outside,saved,X,A,stats,ux=0.,la=0.):
        self._residual_certificate=(X.copy(),A.copy(),float(ux),float(la))
        return super()._finish(pid,t,known,outside,saved,X,A,stats,ux=ux,la=la)

    def run(self,pid,t,rng,given_views=None,universe=None):
        n=self.catalog.n_rows
        allowed=np.ones(n,bool) if universe is None else np.isin(np.arange(n),universe)
        positive,negative,conflicts=relation_regions(self.catalog,pid)
        positive &= allowed
        negative &= allowed
        # Exact certification of a <=200-row region cannot save calls; keep
        # those rows in C's ordinary model-driven residual instead.
        if positive.sum()<=self.relation_sample_n:
            positive[:]=False
        if negative.sum()<=self.relation_sample_n:
            negative[:]=False
        active=int(positive.any())+int(negative.any())
        if not active:
            result=super().run(pid,t,rng,given_views=given_views,universe=universe)
            self.relation_log.append(dict(predicate_id=pid,positive_candidates=0,negative_candidates=0,
                conflicts=int(conflicts.sum()),relation_sample_calls=0,relation_repair_calls=0,
                positive_reuse_without_call=0,negative_prune_without_call=0,relation_active=False))
            return result
        residual=allowed & ~positive & ~negative
        k_before=len(self.k_log)
        result=super().run(pid,Targets(t.precision,t.recall,t.delta/2),rng,
                           given_views=given_views,universe=np.flatnonzero(residual))
        if len(self.k_log)==k_before:
            # Preserve feature/helper accounting even when relation candidates
            # cover every as-yet-unpaid target row.
            self._features(pid,self._candidates(pid,given_views))
        X,A,ux,la=self._residual_certificate
        groups=[(X,False,ux),(A,True,la)]
        view=self.catalog.get(pid)
        before=self.oracle.meter.calls
        alpha=t.delta/(2*active)
        for mask,accept in ((positive,True),(negative,False)):
            rows=np.flatnonzero(mask)
            if not len(rows):
                continue
            draws=rng.choice(rows,size=min(self.relation_sample_n,len(rows)),replace=False)
            y=self.oracle.label(pid,draws,purpose='relation_sample')
            view.labels[draws]=y
            view.provenance[draws]=ORACLE
            bound=(hg_lower_count if accept else hg_upper_count)(int(y.sum()),len(rows),len(draws),alpha)
            groups.append((rows,accept,bound))
        sample_calls=self.oracle.meter.calls-before
        repair_before=self.oracle.meter.calls
        steps=0
        while True:
            precision,recall,tp,missed,returned=global_bounds(view.labels,view.provenance,groups)
            if precision>=t.precision-1e-12 and recall>=t.recall-1e-12:
                break
            # Fix the largest remaining per-row risk first. Bounds are NEVER
            # refitted on adaptive repair labels or reused for a new partition.
            choices=[]
            for i,(rows,accept,bound) in enumerate(groups):
                need=rows[view.provenance[rows]!=ORACLE]
                if not len(need):
                    continue
                paid_positive=int(((view.provenance[rows]==ORACLE)&(view.labels[rows]==1)).sum())
                mass=min(len(need),max(bound-paid_positive,0.))
                if accept and precision<t.precision:
                    choices.append(((len(need)-mass)/len(need),-i,need))
                if not accept and recall<t.recall:
                    choices.append((mass/len(need),-i,need))
            if not choices:
                raise AssertionError('Global certificate failed with no repairable rows')
            need=max(choices,key=lambda v:(v[0],v[1]))[2][:self.cfg.close_chunk]
            y=self.oracle.label(pid,need,purpose='relation_repair')
            view.labels[need]=y
            view.provenance[need]=ORACLE
            steps+=1
        out=np.zeros(n,bool)
        for rows,accept,bound in groups:
            unknown=rows[view.provenance[rows]!=ORACLE]
            view.labels[unknown]=int(accept)
            view.provenance[unknown]=DERIVED
            if accept:
                out[unknown]=True
        out[(view.provenance==ORACLE)&(view.labels==1)]=True
        out &= allowed
        result.mask=out
        stats=dict(predicate_id=pid,positive_candidates=int(positive.sum()),negative_candidates=int(negative.sum()),
            conflicts=int(conflicts.sum()),relation_active=True,relation_sample_calls=sample_calls,
            relation_repair_calls=self.oracle.meter.calls-repair_before,repair_steps=steps,
            positive_reuse_without_call=int((positive & (view.provenance!=ORACLE)).sum()),
            negative_prune_without_call=int((negative & (view.provenance!=ORACLE)).sum()),
            precision_lower=precision,recall_lower=recall,returned_tp_lower=tp,missed_positive_upper=missed,
            residual_delta=t.delta/2,relation_delta=t.delta/2)
        self.relation_log.append(stats)
        result.stats['relation_execution']=stats
        view.meta['targets']=[t.precision,t.recall,t.delta]
        return result
