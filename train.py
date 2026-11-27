"""Train the NIDAM Random Forest on AI4I 2020 and save model.joblib.

Usage: python train.py [--data DATA1.csv] [--out model.joblib]
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from core import FEATURES, MODE_COLS, NUMERIC, TARGET, TYPE_ORDER


def build_pipeline() -> Pipeline:
    # Type -> 0/1/2 (L<M<H quality tier). Numeric columns pass through unchanged.
    # Output column order stays identical to FEATURES.
    pre = ColumnTransformer(
        [("type", OrdinalEncoder(categories=[TYPE_ORDER]), ["Type"])],
        remainder="passthrough",
    )
    rf = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=42,
        class_weight="balanced_subsample",  # failures are only ~3.4% of rows
    )
    return Pipeline([("prep", pre), ("rf", rf)])


def scores(y, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(thr), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="DATA1.csv")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in {args.data}: {missing}")
    X, y = df[FEATURES], df[TARGET].astype(int)  # TWF/HDF/PWF/OSF/RNF, UDI, Product ID excluded
    assert not set(MODE_COLS) & set(X.columns)
    print(f"{len(df):,} rows, failure rate {y.mean():.2%}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Pick the alert threshold on out-of-fold predictions of the training split
    # (the test set is never used to tune anything).
    pipe = build_pipeline()
    oof = cross_val_predict(pipe, X_tr, y_tr, method="predict_proba", n_jobs=1,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42))[:, 1]
    p, r, t = precision_recall_curve(y_tr, oof)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    threshold = float(t[int(np.argmax(f1))])

    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    metrics = dict(
        n_train=len(X_tr), n_test=len(X_te),
        roc_auc=roc_auc_score(y_te, proba), pr_auc=average_precision_score(y_te, proba),
        tuned=scores(y_te, proba, threshold), default=scores(y_te, proba, 0.5),
    )

    for name, thr in [("default 0.50", 0.5), (f"tuned {threshold:.2f}", threshold)]:
        print(f"\n--- Test set, threshold {name} ---")
        print(classification_report(y_te, (proba >= thr).astype(int), target_names=["Normal", "Failure"], digits=3))
        print("Confusion matrix [[TN FP] [FN TP]]:", confusion_matrix(y_te, (proba >= thr).astype(int)).tolist())
    print(f"ROC-AUC {metrics['roc_auc']:.3f}   PR-AUC {metrics['pr_auc']:.3f}")

    ranges = {}
    for f in NUMERIC:
        q = df[f].quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        ranges[f] = dict(min=float(df[f].min()), max=float(df[f].max()), p01=float(q[0.01]),
                         p25=float(q[0.25]), p50=float(q[0.5]), p75=float(q[0.75]), p99=float(q[0.99]))
    importances = dict(zip(FEATURES, pipe.named_steps["rf"].feature_importances_.astype(float)))

    joblib.dump(dict(pipeline=pipe, features=FEATURES, threshold=threshold, metrics=metrics,
                     ranges=ranges, importances=importances), args.out)
    with open("metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nSaved {args.out} and metrics.json")


if __name__ == "__main__":
    main()
