"""Train, compare and package the fraud model.

    python -m fraud.train                # full run on the real dataset
    python -m fraud.train --fast         # fewer trees, for a quick check

Steps: chronological 60/20/20 split -> train logistic regression, random
forest and XGBoost with class-imbalance handling -> compare on validation
PR-AUC (accuracy is reported only to show why it is useless here) -> choose
the decision threshold that minimises business cost on validation -> report
untouched test-set metrics -> save the bundle, metadata and a markdown report.
"""
import argparse
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.cost import CostModel, best_threshold, total_cost
from fraud.data import load_dataset, time_split
from fraud.drift import build_reference
from fraud.features import MODEL_FEATURES, TARGET, build_features
from fraud.model import MODELS_DIR, FraudModel

REPORTS_DIR = MODELS_DIR.parent / "reports"
SEED = 42


def make_candidates(pos_weight: float, fast: bool) -> dict:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000, random_state=SEED)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=100 if fast else 400, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200 if fast else 1500, learning_rate=0.03, max_depth=4, min_child_weight=3,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
            scale_pos_weight=pos_weight, eval_metric="aucpr", early_stopping_rounds=100,
            tree_method="hist", n_jobs=-1, random_state=SEED,
        ),
    }


def ranking_metrics(y, p) -> dict:
    return {"pr_auc": round(float(average_precision_score(y, p)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4)}


def threshold_metrics(y, p, amount, t, cm: CostModel) -> dict:
    flagged = p >= t
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 4),
        "precision": round(float(precision_score(y, flagged, zero_division=0)), 4),
        "recall": round(float(recall_score(y, flagged)), 4),
        "f1": round(float(f1_score(y, flagged)), 4),
        "accuracy": round(float(accuracy_score(y, flagged)), 5),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alerts_per_1000": round(1000 * float(flagged.mean()), 2),
        "business_cost": round(total_cost(y, flagged, amount, cm), 2),
    }


def train(df: pd.DataFrame, cm: CostModel, fast: bool = False, save: bool = True) -> tuple[FraudModel, dict]:
    split = time_split(df)
    X_tr, y_tr = build_features(split.train), split.train[TARGET].to_numpy()
    X_va, y_va = build_features(split.val), split.val[TARGET].to_numpy()
    X_te, y_te = build_features(split.test), split.test[TARGET].to_numpy()
    amt_va, amt_te = split.val["Amount"].to_numpy(), split.test["Amount"].to_numpy()

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    comparison: dict[str, dict] = {}
    fitted = {}
    for name, est in make_candidates(pos_weight, fast).items():
        t0 = time.perf_counter()
        if name == "xgboost":
            est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            est.fit(X_tr, y_tr)
        p_va = est.predict_proba(X_va)[:, 1]
        t_best, _ = best_threshold(y_va, p_va, amt_va, cm)
        comparison[name] = {
            "train_seconds": round(time.perf_counter() - t0, 1),
            "validation": {**ranking_metrics(y_va, p_va),
                           "at_cost_optimal_threshold": threshold_metrics(y_va, p_va, amt_va, t_best, cm)},
        }
        fitted[name] = est
        print(f"{name:20s} val PR-AUC={comparison[name]['validation']['pr_auc']:.4f} "
              f"ROC-AUC={comparison[name]['validation']['roc_auc']:.4f} ({comparison[name]['train_seconds']}s)")

    chosen = max(comparison, key=lambda n: comparison[n]["validation"]["pr_auc"])
    model = fitted[chosen]
    p_va = model.predict_proba(X_va)[:, 1]
    threshold, _ = best_threshold(y_va, p_va, amt_va, cm)
    p_te = model.predict_proba(X_te)[:, 1]

    for name, est in fitted.items():
        comparison[name]["test"] = ranking_metrics(y_te, est.predict_proba(X_te)[:, 1])

    test = {
        **ranking_metrics(y_te, p_te),
        "cost_optimal": threshold_metrics(y_te, p_te, amt_te, threshold, cm),
        "default_0_5": threshold_metrics(y_te, p_te, amt_te, 0.5, cm),
        "baseline_flag_nothing": threshold_metrics(y_te, np.zeros_like(p_te), amt_te, 0.5, cm),
    }
    p_tr = model.predict_proba(X_tr)[:, 1]
    metadata = {
        "model_name": chosen,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": MODEL_FEATURES,
        "threshold": threshold,
        "cost_model": cm.to_dict(),
        "data": {
            "source": "ULB credit card fraud dataset (OpenML 1597)",
            "split": "chronological 60/20/20",
            "rows": {"train": len(X_tr), "validation": len(X_va), "test": len(X_te)},
            "fraud_rate": {"train": round(float(y_tr.mean()), 5), "validation": round(float(y_va.mean()), 5),
                           "test": round(float(y_te.mean()), 5)},
        },
        "comparison": comparison,
        "test": test,
        "drift_reference": build_reference(X_tr, p_tr),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }
    background = X_tr.sample(n=min(200, len(X_tr)), random_state=SEED)
    bundle = FraudModel(model, threshold, metadata, background)
    if save:
        bundle.save()
        write_report(metadata, y_te, {n: e.predict_proba(X_te)[:, 1] for n, e in fitted.items()})
    return bundle, metadata


def write_report(meta: dict, y_te, test_scores: dict) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    t = meta["test"]
    rows = "\n".join(
        f"| {n} | {c['validation']['pr_auc']:.4f} | {c['validation']['roc_auc']:.4f} | "
        f"{c['test']['pr_auc']:.4f} | {c['test']['roc_auc']:.4f} | {c['train_seconds']} |"
        for n, c in meta["comparison"].items()
    )

    def line(label, m):
        return (f"| {label} | {m['threshold']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['tp']} | "
                f"{m['fp']} | {m['fn']} | {m['accuracy']:.4%} | ${m['business_cost']:,.0f} |")

    report = f"""# Model report

Generated {meta['trained_at']}. Chosen model: **{meta['model_name']}** (highest validation PR-AUC).

Data: {meta['data']['source']}, {meta['data']['split']} split,
rows {meta['data']['rows']}, fraud rate {meta['data']['fraud_rate']}.

## Model comparison (PR-AUC is the selection metric)

| Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Train s |
|---|---|---|---|---|---|
{rows}

## Test set at different operating points

Cost model: {meta['cost_model']}. The threshold was chosen on the validation set only.

| Operating point | Threshold | Precision | Recall | TP | FP | FN | Accuracy | Business cost |
|---|---|---|---|---|---|---|---|---|
{line('Cost-optimal threshold', t['cost_optimal'])}
{line('Default 0.5', t['default_0_5'])}
{line('No model (approve all)', t['baseline_flag_nothing'])}

Note how "approve everything" already scores {t['baseline_flag_nothing']['accuracy']:.2%} accuracy while catching
zero fraud. That is why accuracy is not used to compare models.
"""
    (REPORTS_DIR / "model_report.md").write_text(report, encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, scores in test_scores.items():
        prec, rec, _ = precision_recall_curve(y_te, scores)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_te, scores):.3f})")
    ax.axhline(float(np.mean(y_te)), color="grey", linestyle="--", linewidth=1, label="random")
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision"), ax.set_title("Precision-recall, test set")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "pr_curves.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--review-cost", type=float, default=CostModel.review_cost)
    ap.add_argument("--false-alarm-cost", type=float, default=CostModel.false_alarm_cost)
    ap.add_argument("--min-fraud-loss", type=float, default=CostModel.min_fraud_loss)
    args = ap.parse_args()
    cm = CostModel(args.review_cost, args.false_alarm_cost, args.min_fraud_loss)
    _, meta = train(load_dataset(), cm, fast=args.fast)
    print(json.dumps({"chosen": meta["model_name"], "threshold": meta["threshold"], "test": meta["test"]}, indent=2))


if __name__ == "__main__":
    main()
