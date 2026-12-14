"""Oracle-free ranking of disagreements for the shared direct-reuse audit."""
import numpy as np

def select_recheck_rows(accept, reject, positive_score, budget=200):
    """Return at most budget distinct rows across both direct-reuse regions.

    Scores are monotone in the likelihood of a positive result. Low-scoring
    accepts and high-scoring rejects are placed first. Row ID breaks ties.
    """
    accept=np.asarray(accept,dtype=bool)
    reject=np.asarray(reject,dtype=bool)
    positive_score=np.asarray(positive_score,dtype=float)
    if accept.ndim!=1 or accept.shape!=reject.shape or accept.shape!=positive_score.shape:
        raise ValueError("Expected equally shaped one-dimensional masks and scores")
    if budget<0 or np.any(accept & reject):
        raise ValueError("Expected a nonnegative budget and disjoint reuse regions")
    eligible=np.flatnonzero(accept|reject)
    risk=np.where(accept[eligible],-positive_score[eligible],positive_score[eligible])
    return eligible[np.lexsort((eligible,-risk))[:budget]]
