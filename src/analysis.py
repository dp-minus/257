import argparse
import os
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

from features import load_dataset
from experiment import FOLDS, split_ids, fold_features, prep, anomaly_scores

DETS = ["IForest", "LOF"]
SUBGROUPS = {
    "high_plays": ("n_plays", "high"),
    "low_plays": ("n_plays", "low"),
    "high_retry": ("avg_retry", "high"),
    "high_fail_streak": ("max_fail_streak", "high"),
    "fast_progress": ("level_span", "high"),
}

def collect(X, y, window, data_dir, use_ppd):
    parts = []
    for fold in FOLDS:
        train_ids, test_ids = split_ids(data_dir, fold)
        Xf = fold_features(X, window, train_ids, use_ppd)
        Xtr, Xte = prep(Xf.loc[train_ids], Xf.loc[test_ids])
        scores = anomaly_scores(Xtr, Xte, fold, DETS)
        base = Xf.loc[test_ids].copy()
        base["fold"] = fold
        base["churn"] = y.loc[test_ids].values
        for name, (col, side) in SUBGROUPS.items():
            q = Xf.loc[train_ids, col].quantile(0.9 if side == "high" else 0.1)
            base[name] = (base[col] >= q) if side == "high" else (base[col] <= q)
        for det, (s_tr, s_te) in scores.items():
            base[f"{det}_score"] = s_te
            base[f"{det}_pct"] = np.searchsorted(np.sort(s_tr), s_te) / len(s_tr)
            base[f"{det}_flag"] = s_te >= np.quantile(s_tr, 0.95)
        parts.append(base)
    return pd.concat(parts)

def decile_table(df, det):
    d = np.clip(np.ceil(df[f"{det}_pct"] * 10), 1, 10).astype(int)
    t = df.groupby(d)["churn"].agg(["size", "mean"])
    t.columns = ["n_players", "churn_rate"]
    t.index.name = "train_score_decile"
    return t

def compare(df, a, b, cols):
    rows = []
    for c in cols:
        xa, xb = df.loc[a, c].dropna(), df.loc[b, c].dropna()
        sd = df[c].std()
        p = stats.mannwhitneyu(xa, xb).pvalue if len(xa) > 0 and len(xb) > 0 else np.nan
        rows.append({"feature": c, "median_a": xa.median(), "median_b": xb.median(),
                     "std_diff": (xa.mean() - xb.mean()) / sd if sd > 0 else 0.0, "p_value": p})
    t = pd.DataFrame(rows).set_index("feature")
    p = t["p_value"].fillna(1.0)
    order = p.sort_values().index
    adj = (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1].clip(upper=1)
    t["p_adj"] = adj.reindex(t.index)
    return t.reindex(t["std_diff"].abs().sort_values(ascending=False).index)

def subgroup_table(df, det):
    rows = []
    flag = df[f"{det}_flag"]
    for name in SUBGROUPS:
        sub = df[name]
        rows.append({"subgroup": name,
                     "n_anomalous": int((flag & sub).sum()), "churn_anomalous": df.loc[flag & sub, "churn"].mean(),
                     "n_typical": int((~flag & sub).sum()), "churn_typical": df.loc[~flag & sub, "churn"].mean()})
    return pd.DataFrame(rows).set_index("subgroup")

def profiles(df, det, cols):
    out = {}
    flag = df[f"{det}_flag"] & (df["n_plays"] >= 30)
    for label, name in [(1, "player_A_churned"), (0, "player_B_retained")]:
        row = df[flag & (df["churn"] == label)].sort_values(f"{det}_score", ascending=False).iloc[0]
        out[name] = row[cols]
    out["typical_median"] = df.loc[~flag, cols].median()
    return pd.DataFrame(out)

def plot_scores(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, det in enumerate(DETS):
        for label, name in [(0, "retained"), (1, "churned")]:
            ax[i].hist(df.loc[df["churn"] == label, f"{det}_pct"], bins=20, alpha=0.6, density=True, label=name)
        ax[i].set_xlabel(f"{det} score (percentile of training scores)")
        ax[i].set_ylabel("density")
        ax[i].legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_deciles(tables, base_rate, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, det in enumerate(DETS):
        t = tables[det]
        ax[i].bar(t.index, t["churn_rate"])
        ax[i].axhline(base_rate, color="k", ls="--", lw=1, label="overall churn rate")
        ax[i].set_xlabel(f"{det} score decile (10 = most anomalous)")
        ax[i].set_xticks(range(1, 11))
        ax[i].legend()
    ax[0].set_ylabel("churn rate (held-out players)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_features(typ, within, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, t, title in [(ax[0], typ, "anomalous vs typical"), (ax[1], within, "anomalous churned vs anomalous retained")]:
        t = t["std_diff"].head(10)[::-1]
        a.barh(t.index, t.values)
        a.set_title(title)
        a.set_xlabel("standardized difference")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_models(out_dir):
    s = pd.read_csv(f"{out_dir}/metrics_summary.csv", header=[0, 1], index_col=[0, 1, 2])
    mean = s.xs("mean", axis=1, level=1)
    std = s.xs("std", axis=1, level=1)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharey="row")
    for r, setting in enumerate(["day3_basic", "day3_ppd"]):
        for c, clf in enumerate(["LR", "RF", "GBDT"]):
            m = mean.loc[(setting, clf)]
            e = std.loc[(setting, clf)]
            x = np.arange(len(m))
            ax[r, c].bar(x - 0.2, m["roc_auc"], 0.4, yerr=e["roc_auc"], label="ROC-AUC", capsize=2)
            ax[r, c].bar(x + 0.2, m["f1"], 0.4, yerr=e["f1"], label="F1", capsize=2)
            ax[r, c].set_xticks(x)
            ax[r, c].set_xticklabels([i.replace("baseline", "base") for i in m.index], rotation=20)
            ax[r, c].set_title(f"{clf}, {setting}")
            ax[r, c].set_ylim(0.5, 0.9)
    ax[0, 0].legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/model_comparison.png", dpi=150)
    plt.close()
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["legacy_end_day_basic", "day7_basic", "day3_basic"]
    vals = [mean.loc[(n, "LR", "baseline"), "roc_auc"] for n in names]
    ax.bar(["old end_day window", "fixed day-7 cutoff", "fixed day-3 cutoff"], vals)
    ax.set_ylabel("baseline LR ROC-AUC")
    ax.set_ylim(0.5, 1.0)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/leakage_comparison.png", dpi=150)
    plt.close()

def main(data_dir, out_dir, cutoff):
    os.makedirs(out_dir, exist_ok=True)
    X, y, window = load_dataset(data_dir, cutoff)
    df = collect(X, y, window, data_dir, use_ppd=False)
    print(f"{len(df)} held-out players scored out of {len(X)}")
    df.to_csv(f"{out_dir}/heldout_scores.csv")
    cols = list(X.columns)
    tables = {}
    lines = [f"held-out players: {len(df)}, overall churn rate {df['churn'].mean():.3f}", ""]
    for det in DETS:
        flag = df[f"{det}_flag"]
        tables[det] = decile_table(df, det)
        tables[det].to_csv(f"{out_dir}/{det}_churn_by_decile.csv")
        typ = compare(df, flag, ~flag, cols)
        typ.to_csv(f"{out_dir}/{det}_anomalous_vs_typical.csv")
        within = compare(df, flag & (df["churn"] == 1), flag & (df["churn"] == 0), cols)
        within.to_csv(f"{out_dir}/{det}_anomalous_churned_vs_retained.csv")
        subgroup_table(df, det).to_csv(f"{out_dir}/{det}_subgroups.csv")
        profiles(df, det, cols).to_csv(f"{out_dir}/{det}_example_profiles.csv")
        table = pd.crosstab(flag, df["churn"])
        p = stats.fisher_exact(table.values)[1]
        lines.append(f"{det}: flagged (top 5% of training scores) n={int(flag.sum())}, churn rate flagged "
                     f"{df.loc[flag, 'churn'].mean():.3f}, typical {df.loc[~flag, 'churn'].mean():.3f}, Fisher p={p:.3g}")
        lines.append(f"{det}: score vs churn ROC-AUC (held-out, pooled) {roc_auc_score(df['churn'], df[f'{det}_score']):.3f}")
        lines.append(f"{det}: churn rate by decile: " + ", ".join(f"{v:.2f}" for v in tables[det]["churn_rate"]))
        lines.append("")
        if det == "IForest":
            plot_features(typ, within, f"{out_dir}/feature_comparison.png")
    both = df["IForest_flag"] & df["LOF_flag"]
    lines.append(f"flagged by both IForest and LOF: {int(both.sum())}, churn rate {df.loc[both, 'churn'].mean():.3f}")
    with open(f"{out_dir}/anomaly_summary.txt", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    plot_scores(df, f"{out_dir}/anomaly_score_by_churn.png")
    plot_deciles(tables, df["churn"].mean(), f"{out_dir}/churn_by_score_decile.png")
    if os.path.exists(f"{out_dir}/metrics_summary.csv"):
        plot_models(out_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--cutoff", type=int, default=3)
    args = p.parse_args()
    main(args.data_dir, args.out_dir, args.cutoff)