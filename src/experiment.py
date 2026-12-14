import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

from features import load_dataset, level_challenge, ppd_features

#ADBench provides the detectors
ADB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "ADBench")
sys.path.insert(0, ADB)
from adbench.baseline.PyOD import PYOD

FOLDS = range(1, 6)
DETECTORS = ["IForest", "LOF", "ECOD"]
#the 14 columns the first version of features.py produced, used for the legacy end_day comparison
OLD_COLS = ["n_plays", "win_rate", "avg_duration", "duration_std", "avg_retry", "retry_std", "retry_frac",
            "n_levels", "n_levels_won", "n_sessions", "avg_session_depth", "max_fail_streak", "n_stuck_levels",
            "plays_per_level"]
#heavy tailed, non-negative columns get log1p before scaling
LOG_COLS = ["n_plays", "avg_duration", "duration_std", "avg_retry", "retry_std", "n_levels", "n_levels_won",
            "max_level", "level_span", "n_sessions", "avg_session_depth", "max_fail_streak", "n_stuck_levels",
            "plays_per_level", "plays_per_session", "avg_items"]

def get_classifiers(seed):
    #LR is the original baseline; RF and GBDT use the hyper-parameters from the DAF README (basic features)
    return {
        "LR": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=500, max_depth=12, random_state=seed, n_jobs=-1),
        "GBDT": GradientBoostingClassifier(n_estimators=500, subsample=0.9, max_depth=6, learning_rate=0.3, random_state=seed),
    }

def prep(X_train, X_test):
    X_train, X_test = X_train.copy(), X_test.copy()
    for c in LOG_COLS:
        if c in X_train.columns:
            X_train[c] = np.log1p(X_train[c])
            X_test[c] = np.log1p(X_test[c])
    imp = SimpleImputer(strategy="median").fit(X_train)
    sc = StandardScaler().fit(imp.transform(X_train))
    return sc.transform(imp.transform(X_train)), sc.transform(imp.transform(X_test))

def anomaly_scores(Xtr, Xte, seed, names=DETECTORS):
    #unsupervised: ADBench's PYOD wrapper gets an all-zero label vector, churn labels never reach it
    out = {}
    for name in names:
        det = PYOD(seed=seed, model_name=name)
        det.fit(Xtr, np.zeros(len(Xtr)))
        #train scores come from the fit itself (LOF leaves the point out), test scores from decision_function
        out[name] = (det.model.decision_scores_, det.predict_score(Xte))
    return out

def check_direction(Xtr, seed):
    #higher score must mean more anomalous: planted far-away rows should outscore the data itself
    far = Xtr[:20] + 15.0
    for name, (s_tr, s_far) in anomaly_scores(Xtr, far, seed).items():
        assert s_far.mean() > np.median(s_tr), f"{name}: score direction looks wrong"

def evaluate(Xtr, ytr, Xte, yte, clf):
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(yte, prob),
        "pr_auc": average_precision_score(yte, prob),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred),
        "f1": f1_score(yte, pred),
    }

def split_ids(data_dir, fold):
    folder = f"{data_dir}/dataset_split/fold-{fold}"
    return np.load(f"{folder}/train.uid.npy"), np.load(f"{folder}/dev.uid.npy")

def fold_features(X, window, train_ids, use_ppd):
    #PPD level challenge is learned from the training players only, then applied to everybody
    if not use_ppd:
        return X
    ppd = ppd_features(window, level_challenge(window, train_ids))
    return X.join(ppd)

def run_fold(X, y, window, fold, data_dir, use_ppd):
    train_ids, test_ids = split_ids(data_dir, fold)
    assert len(set(train_ids) & set(test_ids)) == 0, "player in both train and test"
    Xf = fold_features(X, window, train_ids, use_ppd)
    Xtr, Xte = prep(Xf.loc[train_ids], Xf.loc[test_ids])
    ytr, yte = y.loc[train_ids], y.loc[test_ids]
    check_direction(Xtr, fold)
    scores = anomaly_scores(Xtr, Xte, fold)
    rows = []
    for cname in get_classifiers(fold):
        rows.append({"fold": fold, "classifier": cname, "model": "baseline",
                     **evaluate(Xtr, ytr, Xte, yte, get_classifiers(fold)[cname])})
        for det, (s_tr, s_te) in scores.items():
            Xtr_e = np.column_stack([Xtr, s_tr])
            Xte_e = np.column_stack([Xte, s_te])
            rows.append({"fold": fold, "classifier": cname, "model": f"baseline+{det}",
                         **evaluate(Xtr_e, ytr, Xte_e, yte, get_classifiers(fold)[cname])})
    #anomaly score on its own against churn (higher score = more anomalous, so >0.5 means anomalies churn more)
    alone = [{"fold": fold, "detector": d, "roc_auc_vs_churn": roc_auc_score(yte, s[1])} for d, s in scores.items()]
    return rows, alone

def run_setting(data_dir, cutoff, use_ppd, out_dir, tag):
    X, y, window = load_dataset(data_dir, cutoff)
    if cutoff == "end_day":
        X = X[OLD_COLS]
    print(f"[{tag}] {len(X)} players, {X.shape[1]} base features, churn rate {y.mean():.3f}")
    rows, alone = [], []
    for fold in FOLDS:
        r, a = run_fold(X, y, window, fold, data_dir, use_ppd)
        rows += r
        alone += a
        print(f"[{tag}] fold {fold} done")
    metrics = pd.DataFrame(rows)
    metrics.insert(0, "setting", tag)
    alone = pd.DataFrame(alone)
    alone.insert(0, "setting", tag)
    return metrics, alone

def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    #(name, cutoff, use DAF PPD features)
    settings = [
        ("day3_basic", 3, False),
        ("day3_ppd", 3, True),
        ("day7_basic", 7, False),
        ("day7_ppd", 7, True),
        ("legacy_end_day_basic", "end_day", False),
    ]
    all_m, all_a = [], []
    for tag, cutoff, use_ppd in settings:
        m, a = run_setting(data_dir, cutoff, use_ppd, out_dir, tag)
        all_m.append(m)
        all_a.append(a)
    metrics = pd.concat(all_m)
    metrics.to_csv(f"{out_dir}/metrics_per_fold.csv", index=False)
    cols = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
    summary = metrics.groupby(["setting", "classifier", "model"])[cols].agg(["mean", "std"])
    summary.to_csv(f"{out_dir}/metrics_summary.csv")
    alone = pd.concat(all_a)
    alone.to_csv(f"{out_dir}/anomaly_alone_per_fold.csv", index=False)
    alone.groupby(["setting", "detector"])["roc_auc_vs_churn"].agg(["mean", "std"]).to_csv(
        f"{out_dir}/anomaly_alone_summary.csv")
    print(summary.round(3).to_string())
    print(alone.groupby(["setting", "detector"])["roc_auc_vs_churn"].mean().round(3).to_string())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()
    main(args.data_dir, args.out_dir)