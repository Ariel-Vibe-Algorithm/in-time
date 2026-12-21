"""M3: compare three models with the two baselines on the fixed test set.

Reads data/train.csv and data/test.csv (made once by make_split.py) and never makes a new split.

Steps:
1. Keep only submitted TMAs (is_late is not empty). Inputs: the 5 allowed columns.
2. Three models: logistic regression, a shallow decision tree, a random forest.
3. Choose each model's threshold on the TRAIN set only, from out-of-fold
   probabilities (5 folds grouped by student): the threshold with the highest recall whose
   precision is still at least 40%. The test set is not looked at.
4. Choose the final model by the same train-only score, then evaluate everything on test once.
5. Save the chosen model to models/model.joblib and the numbers to docs/results.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
PRECISION_FLOOR = 0.40  # from baselineNoam.md: raise recall, keep precision near 40%
NUMERIC = ["weight", "tma_number", "studied_credits", "prev_late_rate"]
CATEGORICAL = ["prev_status"]
FEATURES = NUMERIC + CATEGORICAL
DATA, DOCS, MODELS = Path("data"), Path("docs"), Path("models")


def load(name):
    df = pd.read_csv(DATA / name, na_values="?")
    return df[df["is_late"].notna()].reset_index(drop=True)


train, test = load("train.csv"), load("test.csv")
X_train, y_train = train[FEATURES], train["is_late"].astype(int)
X_test, y_test = test[FEATURES], test["is_late"].astype(int)

onehot = OneHotEncoder(categories=[["first", "on_time", "late", "not_submitted"]])

# prev_late_rate is empty on purpose (no history). Trees take the empty cell as is.
# Logistic regression cannot, so it gets the median plus an explicit "was empty" column,
# instead of a silent 0.
models = {
    "logistic_regression": Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("cat", onehot, CATEGORICAL),
        ])),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]),
    "decision_tree": Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", onehot, CATEGORICAL)])),
        ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=200,
                                         class_weight="balanced", random_state=SEED)),
    ]),
    "random_forest": Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", onehot, CATEGORICAL)])),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=50,
                                         class_weight="balanced", n_jobs=-1, random_state=SEED)),
    ]),
}


def scores(y, pred, proba=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1,
        "auc": roc_auc_score(y, proba) if proba is not None else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def pick_threshold(y, proba):
    """Highest recall with precision >= PRECISION_FLOOR (on train out-of-fold probabilities)."""
    best = None
    for t in np.round(np.arange(0.05, 0.95, 0.01), 2):
        s = scores(y, (proba >= t).astype(int))
        if s["precision"] is not None and s["precision"] >= PRECISION_FLOOR:
            if best is None or s["recall"] > best[1]["recall"]:
                best = (float(t), s)
    return best


folds = GroupKFold(n_splits=5)
results, chosen_on_train = {}, {}

# The two baselines, on the same test rows.
results["always_on_time"] = scores(y_test, np.zeros(len(y_test), dtype=int))
prev_rule = test["prev_status"].isin(["late", "not_submitted"]).astype(int)
results["previous_assignment_rule"] = scores(y_test, prev_rule)

fitted = {}
for name, pipe in models.items():
    oof = cross_val_predict(pipe, X_train, y_train, cv=folds, groups=train["id_student"],
                            method="predict_proba")[:, 1]
    threshold, train_score = pick_threshold(y_train, oof)
    chosen_on_train[name] = {"threshold": threshold, **train_score, "auc": roc_auc_score(y_train, oof)}

    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    proba = pipe.predict_proba(X_test)[:, 1]
    results[name] = {"threshold": threshold,
                     **scores(y_test, (proba >= threshold).astype(int), proba)}
    test[f"proba_{name}"] = proba

# Model choice uses train out-of-fold recall only (all three already meet the precision floor).
best_name = max(chosen_on_train, key=lambda n: chosen_on_train[n]["recall"])
best, threshold = fitted[best_name], chosen_on_train[best_name]["threshold"]

MODELS.mkdir(exist_ok=True)
joblib.dump({"pipeline": best, "threshold": threshold, "features": FEATURES}, MODELS / "model.joblib")

# 30 random test rows: what happened, and what the chosen model said.
sample = test.sample(30, random_state=SEED).copy()
sample["proba"] = sample[f"proba_{best_name}"]
sample["predicted"] = (sample["proba"] >= threshold).astype(int)
sample_scores = scores(sample["is_late"].astype(int), sample["predicted"])

# What each model learned, for the explanation.
lr = fitted["logistic_regression"]
lr_coefs = dict(zip(lr.named_steps["prep"].get_feature_names_out(),
                    lr.named_steps["model"].coef_[0].round(3).tolist()))
rf = fitted[best_name] if best_name == "random_forest" else fitted["random_forest"]
rf_importance = dict(zip(rf.named_steps["prep"].get_feature_names_out(),
                         rf.named_steps["model"].feature_importances_.round(3).tolist()))

out = {
    "n_train": len(train), "n_test": len(test), "test_late": int(y_test.sum()),
    "precision_floor": PRECISION_FLOOR,
    "chosen_model": best_name, "chosen_threshold": threshold,
    "train_out_of_fold": chosen_on_train,
    "test": results,
    "sample_scores": sample_scores,
    "sample": sample[["code_module", "code_presentation", "tma_number", "weight", "studied_credits",
                      "prev_status", "prev_late_rate", "is_late", "proba", "predicted"]]
              .round({"proba": 3}).astype(object).where(sample.notna(), None).to_dict("records"),
    "logistic_coefficients": lr_coefs,
    "random_forest_importance": rf_importance,
}
DOCS.mkdir(exist_ok=True)
(DOCS / "results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

print(f"train {len(train):,} submissions, test {len(test):,} ({y_test.mean():.1%} late)\n")
print("threshold and score on TRAIN (out-of-fold):")
for n, s in chosen_on_train.items():
    print(f"  {n:22s} t={s['threshold']:.2f} recall={s['recall']:.3f} precision={s['precision']:.3f} auc={s['auc']:.3f}")
print(f"\nchosen: {best_name} (t={threshold:.2f})\n\nTEST:")
for n, s in results.items():
    p = f"{s['precision']:.3f}" if s["precision"] is not None else "  -  "
    a = f"{s['auc']:.3f}" if s["auc"] is not None else "  -  "
    print(f"  {n:26s} acc={s['accuracy']:.3f} prec={p} rec={s['recall']:.3f} f1={s['f1']:.3f} "
          f"auc={a} FN={s['fn']:,} FP={s['fp']:,} TP={s['tp']:,}")
print(f"\n30-row sample: {sample_scores}")
