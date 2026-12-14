"""Order-only relation value scheduler. No inferred label enters execution.

Relations are manually supplied semantic hypotheses. Their paid-label agreement
weights are ranking estimates, never certificates. Coverage is a counterfactual
proxy: it does not mean those rows can actually bypass the original filter.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from implication_order_replay import EDGES
from semviews.catalog import ORACLE


def marginal_mass(current,own_known,source_known,probability,reliability,positive):
    """Expected additional strongest-evidence coverage; never double count."""
    event=probability if positive else 1-probability
    eligible=~own_known & ~source_known
    return float((np.maximum(reliability-current[eligible],0)*event[eligible]).sum())


class RelationValueScheduler:
    def __init__(self,bench,edges=None):
        self.index={p:i for i,p in enumerate(bench.preds)}
        embeddings=np.asarray([bench.pred_emb[p] for p in bench.preds])
        self.similarity=np.clip(embeddings@embeddings.T,0,1)
        self.edges={(a,b) for a,b in (EDGES if edges is None else edges) if a in self.index and b in self.index}
        self.observations=[]
        self.pending={}
        self.seen=0
        self.probabilities={}
        self.decision_log=[]
        self.proxy_log=[]

    def probability(self,bench,pid,catalog):
        if pid in self.probabilities:
            return self.probabilities[pid]
        view=catalog.get(pid)
        rows=np.flatnonzero(view.provenance==ORACLE)
        y=view.labels[rows]
        n=len(bench.row_ids)
        if len(rows)<10 or len(np.unique(y))<2:
            p=np.full(n,(y.sum()+.5)/(len(y)+1))
            method='paid-uniform Jeffreys mean'
        else:
            X=bench.row_pca
            oof=np.empty(len(rows))
            for fold in (0,1):
                test=np.arange(len(rows))%2==fold
                train=~test
                if len(np.unique(y[train]))<2:
                    oof[test]=(y[train].sum()+.5)/(train.sum()+1)
                else:
                    fit=LogisticRegression(C=1,max_iter=500,random_state=0).fit(X[rows[train]],y[train])
                    oof[test]=fit.predict_proba(X[rows[test]])[:,1]
            model=LogisticRegression(C=1,max_iter=500,random_state=0).fit(X[rows],y)
            raw=model.predict_proba(X)[:,1]
            calibration=LogisticRegression(C=1,max_iter=500,random_state=0).fit(logit(np.clip(oof,1e-4,1-1e-4))[:,None],y)
            p=calibration.predict_proba(logit(np.clip(raw,1e-4,1-1e-4))[:,None])[:,1]
            method='row-PCA LR with 2-fold out-of-fold Platt map'
        self.probabilities[pid]=p
        self.proxy_log.append(dict(predicate_id=pid,training_rows=len(rows),positive_labels=int(y.sum()),
                                  method=method,estimated_rate=float(p.mean())))
        return p

    @staticmethod
    def agreement(source,target,positive):
        """Direction-specific agreement from jointly PAID observations only."""
        known=(source.provenance==ORACLE)&(target.provenance==ORACLE)
        event=source.labels==(1 if positive else 0)
        selected=known&event
        total=int(selected.sum())
        successes=int((selected&(target.labels==(1 if positive else 0))).sum())
        return (successes+.5)/(total+1),total,total-successes

    def __call__(self,bench,remaining,catalog,history):
        n=len(bench.row_ids)
        for row in history[self.seen:]:
            self.observations.append((self.pending[row['predicate_id']],row['oracle_calls']/n))
        self.seen=len(history)
        known={p:catalog.get(p).provenance==ORACLE for p in bench.preds}
        cover={}
        confidence={}
        for target in remaining:
            view=catalog.get(target)
            positives=np.zeros(n)
            negatives=np.zeros(n)
            for source in catalog.others(target):
                s=source.predicate_id
                if (s,target) in self.edges:
                    weight,count,violations=self.agreement(source,view,True)
                    confidence[s,target,True]=(weight,count,violations)
                    positives=np.maximum(positives,weight*(known[s]&(source.labels==1)))
                if (target,s) in self.edges:
                    weight,count,violations=self.agreement(source,view,False)
                    confidence[s,target,False]=(weight,count,violations)
                    negatives=np.maximum(negatives,weight*(known[s]&(source.labels==0)))
            conflict=(positives>0)&(negatives>0)
            state=np.maximum(positives,negatives)
            state[conflict]=0
            state[known[target]]=1
            cover[target]=state
        support={p:float(cover[p].mean()) for p in remaining}
        prior=np.array([1.,-1.])
        coefficients=prior.copy()
        if self.observations:
            X=np.asarray([a for a,b in self.observations])
            y=np.asarray([b for a,b in self.observations])
            coefficients=np.linalg.solve(X.T@X+2*np.eye(2),X.T@y+2*prior)
        def predict(p,s):
            return float(np.clip(np.array([1.,s])@coefficients,known[p].sum()/n,1.))*n
        costs={p:predict(p,support[p]) for p in remaining}
        scores=[]
        for p in remaining:
            self.pending[p]=np.array([1.,support[p]])
            probability=self.probability(bench,p,catalog)
            # Existing source labels already contribute to coverage. Estimate
            # only the additional paid source labels after completing p.
            source_new_fraction=float(np.clip((costs[p]-known[p].sum())/max(n-known[p].sum(),1),0,1))
            reuse=prune=gain=0.
            edges=0
            for target in remaining:
                if target==p:
                    continue
                delta=0.
                for positive,exists in [(True,(p,target) in self.edges),(False,(target,p) in self.edges)]:
                    if not exists:
                        continue
                    weight,count,violations=confidence[p,target,positive]
                    mass=marginal_mass(cover[target],known[target],known[p],probability,weight,positive)*source_new_fraction
                    delta+=mass
                    if positive:
                        reuse+=mass
                    else:
                        prune+=mass
                    edges+=1
                if delta:
                    after=min(1.,support[target]+delta/n)
                    gain+=costs[target]-predict(target,after)
            score=gain/max(costs[p],1.)
            scores.append(dict(predicate_id=p,score=score,estimated_calls=costs[p],
                relation_support=support[p],expected_positive_reuse_rows=reuse,expected_negative_prune_rows=prune,
                expected_future_call_reduction=gain,relation_edges_to_remaining=edges,
                source_new_paid_fraction=source_new_fraction,cost_intercept=float(coefficients[0]),
                cost_support_coefficient=float(coefficients[1])))
        ordered=sorted(scores,key=lambda x:(-x['score'],x['estimated_calls'],self.index[x['predicate_id']]))
        self.decision_log.extend(dict(step=len(history),selected=x['predicate_id']==ordered[0]['predicate_id'],**x) for x in ordered)
        return ordered
