import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import polars as pl

from src.config import PathsConfig
from src.data.loader import load_processed_datasets
from src.evaluation.metrics import evaluate_ranking_predictions
from src.inference.predictor import RecommenderPredictor

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def _extract_ground_truth(
    interactions_df: pl.DataFrame,
    positive_events: tuple[str, ...] = (
        "purchase",
        "add_to_cart",
        "wishlist",
        "rating",
    ),
) -> Dict[int, Set[int]]:
    filtered = interactions_df.filter(
        pl.col("event_type").is_in(list(positive_events))
    )
    grouped = filtered.group_by("user_id").agg(pl.col("item_id").alias("items"))
    gt: Dict[int, Set[int]] = {}
    for row in grouped.iter_rows(named=True):
        uid = int(row["user_id"])
        items_set = {int(x) for x in row["items"]}
        if items_set:
            gt[uid] = items_set
    return gt


def run_offline_evaluation(
    paths: PathsConfig | None = None,
    max_eval_users: int = 300,
) -> Dict[str, Any]:
    """Evaluate PopularityBaseline vs Simple Keras Dense NN on test users."""
    paths = paths or PathsConfig()
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed datasets for offline evaluation...")
    bundle = load_processed_datasets(paths.processed_dir)
    test_gt = _extract_ground_truth(bundle.test_interactions)

    item_interaction_counts = {
        int(r["item_id"]): int(r["train_interaction_count"])
        for r in bundle.items_enriched.select(
            ["item_id", "train_interaction_count"]
        ).iter_rows(named=True)
    }
    total_train_interactions = int(bundle.train_interactions.height)
    total_in_stock = int(bundle.items_enriched["in_stock"].sum())

    predictor = RecommenderPredictor(paths=paths).load()
    assert predictor.baseline is not None
    baseline = predictor.baseline

    rng = np.random.default_rng(42)
    all_test_users = sorted(test_gt.keys())
    if len(all_test_users) > max_eval_users:
        eval_user_ids = sorted(
            int(x) for x in rng.choice(all_test_users, size=max_eval_users, replace=False)
        )
    else:
        eval_user_ids = all_test_users

    eval_gt = {uid: test_gt[uid] for uid in eval_user_ids}
    logger.info("Evaluating %d test users...", len(eval_user_ids))

    pop_preds: Dict[int, List[int]] = {}
    keras_preds: Dict[int, List[int]] = {}

    for uid in eval_user_ids:
        pop_preds[uid] = baseline.recommend(user_id=uid, top_k=20, exclude_seen=True)
        recs = predictor.recommend(user_id=uid, top_k=20, exclude_seen=True)
        keras_preds[uid] = [r.item_id for r in recs]

    models_preds = {
        "popularity_baseline": pop_preds,
        "keras_dense_nn": keras_preds,
    }

    results: Dict[str, Any] = {
        "num_evaluated_users": len(eval_user_ids),
        "total_in_stock_items": total_in_stock,
        "models": {},
    }

    for model_name, preds in models_preds.items():
        results["models"][model_name] = evaluate_ranking_predictions(
            recommendations_by_user=preds,
            ground_truth_by_user=eval_gt,
            total_in_stock_items=total_in_stock,
            item_interaction_counts=item_interaction_counts,
            total_interactions=total_train_interactions,
            k_values=(5, 10, 20),
        )

    json_path = paths.reports_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    md_path = paths.reports_dir / "metrics_report.md"
    _write_markdown_report(results, md_path)
    logger.info("Saved offline evaluation reports to %s and %s", json_path, md_path)
    return results


def _write_markdown_report(results: Dict[str, Any], output_path: Path) -> None:
    models = results["models"]
    lines = [
        "# Offline Evaluation Report",
        "",
        f"- **Evaluated Test Users**: `{results['num_evaluated_users']}`",
        f"- **Active In-Stock Catalog Size**: `{results['total_in_stock_items']}` items",
        "",
        "| Model | Recall@10 | NDCG@10 | MAP@10 | HitRate@10 | MRR@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "popularity_baseline": "Popularity Baseline",
        "keras_dense_nn": "Simple Keras Dense NN",
    }
    for key, label in labels.items():
        if key not in models:
            continue
        m = models[key]
        lines.append(
            f"| **{label}** | {m.get('recall@10', 0.0):.4f} |"
            f" {m.get('ndcg@10', 0.0):.4f} | {m.get('map@10', 0.0):.4f} |"
            f" {m.get('hit_rate@10', 0.0):.4f} | {m.get('mrr@10', 0.0):.4f} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simple offline ranking evaluation.")
    parser.add_argument("--max-eval-users", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_offline_evaluation(max_eval_users=args.max_eval_users)


if __name__ == "__main__":
    main()
