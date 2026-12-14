"""Small SemViews-vs-planned-order replay.

Uses the original Bench/CertifiedFilter implementation. The planner only changes
the workload order: it chooses a central predicate first, then greedily chooses
the remaining predicate with the largest text-similarity support from already
scheduled predicates. This is a quick order-only smoke test, not the final planner.
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semviews.operators.reuse_filter import Targets  # noqa: E402
from semviews.relate import predicate_text  # noqa: E402
from semviews.workloads import runner  # noqa: E402


def install_unused_lotus_import_stubs():
    """Allow CertifiedFilter-only replay without LOTUS's unrelated cascade baseline."""
    try:
        import lotus  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    lotus = types.ModuleType("lotus")
    sem_ops = types.ModuleType("lotus.sem_ops")
    cascade = types.ModuleType("lotus.sem_ops.cascade_utils")
    cascade.calibrate_llm_logprobs = lambda *a, **k: None
    cascade.importance_sampling = lambda *a, **k: None
    cascade.learn_cascade_thresholds = lambda *a, **k: None
    types_mod = types.ModuleType("lotus.types")
    class CascadeArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    types_mod.CascadeArgs = CascadeArgs
    lotus.sem_ops = sem_ops
    sys.modules.update({"lotus": lotus, "lotus.sem_ops": sem_ops,
                        "lotus.sem_ops.cascade_utils": cascade, "lotus.types": types_mod})


def patch_lotus_version_metadata():
    from importlib import metadata
    original_version = metadata.version
    def version(name):
        if name == "lotus-ai":
            return "unavailable-unused-cascade-only"
        return original_version(name)
    metadata.version = version


def planned_order(bench):
    preds = list(bench.preds)
    emb = np.asarray([bench.pred_emb[p] for p in preds], dtype=float)
    sim = emb @ emb.T
    np.fill_diagonal(sim, 0.0)
    remaining = set(range(len(preds)))
    # Start with the predicate that can support the largest number of others.
    first = int(np.argmax(sim.sum(axis=1)))
    order = [first]
    remaining.remove(first)
    while remaining:
        # Existing views are valuable when they are similar to many remaining queries.
        scores = {j: float(sim[j, order].sum()) for j in remaining}
        nxt = max(remaining, key=lambda j: (scores[j], -j))
        order.append(nxt)
        remaining.remove(nxt)
    return [preds[i] for i in order]


def run_one(bench, order, seed, label):
    targets = Targets(0.9, 0.9, 0.05)
    rows = bench.run(
        "semviews", order, seed, targets, "quick", label,
        relations={}, cfg_overrides=None,
    )
    frame = pd.DataFrame(rows)
    return dict(
        method=label,
        dataset=bench.dataset,
        seed=seed,
        queries=len(frame),
        oracle_calls=int(frame.oracle_calls.sum()),
        baseline_calls=int(frame.n_rows.iloc[0] * len(frame)),
        saved_fraction=1 - frame.oracle_calls.sum() / (frame.n_rows.iloc[0] * len(frame)),
        min_precision=float(frame.precision.min()),
        min_recall=float(frame.recall.min()),
        all_targets=bool(frame.met.all()),
    )


def run_dynamic(bench, seed, batch_size=4):
    """Run four-query batches against one shared Catalog, replanning each batch."""
    from semviews.catalog import Catalog

    targets = Targets(0.9, 0.9, 0.05)
    remaining = list(bench.preds)
    rows = []
    catalog = Catalog(bench.dataset, len(bench.row_ids))
    while remaining:
        order = planned_order(bench)
        order = [p for p in order if p in remaining][:batch_size]
        if not order:
            break
        rows.extend(bench.run("semviews", order, seed, targets, "quick", "semviews_dynamic",
                              relations={}, cfg_overrides=None, catalog=catalog))
        remaining = [p for p in remaining if p not in order]
    frame = pd.DataFrame(rows)
    return dict(method="semviews_dynamic", dataset=bench.dataset, seed=seed,
                queries=len(frame), oracle_calls=int(frame.oracle_calls.sum()),
                baseline_calls=int(frame.n_rows.iloc[0] * len(frame)),
                saved_fraction=1 - frame.oracle_calls.sum() / (frame.n_rows.iloc[0] * len(frame)),
                min_precision=float(frame.precision.min()), min_recall=float(frame.recall.min()),
                all_targets=bool(frame.met.all()))


def configure_encoder(local_path):
    install_unused_lotus_import_stubs()
    patch_lotus_version_metadata()

    # Use the user's local MiniLM while retaining SemViews' original operator.
    original = runner.Embedder
    try:
        import sentence_transformers  # noqa: F401
        runner.Embedder = lambda cache_dir=None: original(model=local_path, cache_dir=cache_dir)
    except ModuleNotFoundError:
        # Keep the same mean-pooling + L2 normalization semantics without the wrapper package.
        from semviews import relate

        class LocalSentenceEncoder:
            def __init__(self, path):
                import torch
                from transformers import AutoModel, AutoTokenizer
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
                self.model = AutoModel.from_pretrained(path, local_files_only=True)
                self.model.eval()

            def encode(self, texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False):
                chunks = []
                with self.torch.inference_mode():
                    for i in range(0, len(texts), batch_size):
                        batch = self.tok(texts[i:i+batch_size], padding=True, truncation=True,
                                          max_length=256, return_tensors='pt')
                        h = self.model(**batch).last_hidden_state
                        mask = batch['attention_mask'].unsqueeze(-1).to(h.dtype)
                        z = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
                        if normalize_embeddings:
                            z = self.torch.nn.functional.normalize(z, p=2, dim=1)
                        chunks.append(z.cpu().numpy())
                return np.concatenate(chunks, axis=0)

        relate.Embedder._load = lambda self: LocalSentenceEncoder(local_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="goemotions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-path", default=str(ROOT.parent / "all‑MiniLM‑L6‑v2_local"))
    args = ap.parse_args()
    configure_encoder(args.model_path)
    bench = runner.Bench(args.dataset)
    random_order = list(bench.preds)
    np.random.default_rng(10_000 + args.seed).shuffle(random_order)
    planned = planned_order(bench)
    rows = [run_one(bench, random_order, args.seed, "semviews_random"),
            run_one(bench, planned, args.seed, "semviews_planned"),
            run_dynamic(bench, args.seed, batch_size=4)]
    out = ROOT / "experiments" / "results" / f"quick_planned_replay_{args.dataset}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
