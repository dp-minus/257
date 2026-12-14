import argparse
import os
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import load_dataset, level_challenge, ppd_features
from experiment import FOLDS, LOG_COLS, split_ids

DETS = ["IForest", "LOF"]
PPD_COLS = ["ppd_slope", "ppd_intercept", "ppd_gap"]
LEVEL_COLS = ["avg_retry", "max_level", "max_fail_streak", "win_rate", "n_plays", "ppd_gap"]
GROUPS = {
    "high retries + low progression": lambda d: d["avg_retry_hi"] & d["max_level_lo"],
    "high retries + high progression": lambda d: d["avg_retry_hi"] & d["max_level_hi"],
    "low retries + low progression": lambda d: d["avg_retry_lo"] & d["max_level_lo"],
    "low retries + high progression": lambda d: d["avg_retry_lo"] & d["max_level_hi"],
    "long fail streak + many plays": lambda d: d["max_fail_streak_hi"] & d["n_plays_hi"],
    "long fail streak + few plays": lambda d: d["max_fail_streak_hi"] & d["n_plays_lo"],
    "low win rate + many plays": lambda d: d["win_rate_lo"] & d["n_plays_hi"],
    "low win rate + few plays": lambda d: d["win_rate_lo"] & d["n_plays_lo"],
    "high PPD gap + high progression": lambda d: d["ppd_gap_hi"] & d["max_level_hi"],
    "high PPD gap + low progression": lambda d: d["ppd_gap_hi"] & d["max_level_lo"],
}

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def bh(p):
    p = pd.Series(p).astype(float).fillna(1.0)
    order = p.sort_values().index
    adj = (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1].clip(upper=1)
    return adj.reindex(p.index)

def prepare(data_dir, scores_file):
    df = pd.read_csv(scores_file, index_col=0)
    X, y, window = load_dataset(data_dir, 3)
    assert np.allclose(df["n_plays"], X.loc[df.index, "n_plays"]) and (df["churn"] == y.loc[df.index]).all()
    parts = []
    for fold in FOLDS:
        train_ids, test_ids = split_ids(data_dir, fold)
        ppd = ppd_features(window, level_challenge(window, train_ids))
        full = X.join(ppd)
        part = df[df["fold"] == fold].copy()
        assert set(part.index) == set(test_ids)
        part[PPD_COLS] = ppd.reindex(part.index)
        for c in LEVEL_COLS:
            lo, hi = full.loc[train_ids, c].quantile([1 / 3, 2 / 3])
            part[c + "_lo"] = part[c] <= lo
            part[c + "_hi"] = part[c] >= hi
        parts.append(part)
    return pd.concat(parts)

def auc_churn(x, y):
    ok = x.notna()
    x, y = x[ok], y[ok]
    a, b = x[y == 1], x[y == 0]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, len(a), len(b)
    u, p = stats.mannwhitneyu(a, b)
    return u / (len(a) * len(b)), p, len(a), len(b)

def compare_outcomes(df, mask, cols):
    sub = df[mask]
    rows = []
    for c in cols:
        auc, p, n1, n0 = auc_churn(sub[c], sub["churn"])
        rows.append({"feature": c, "n_churned": n1, "n_retained": n0,
                     "median_churned": sub.loc[sub["churn"] == 1, c].median(),
                     "median_retained": sub.loc[sub["churn"] == 0, c].median(),
                     "auc": auc, "p_value": p})
    t = pd.DataFrame(rows).set_index("feature")
    t["p_adj"] = bh(t["p_value"])
    return t.reindex((t["auc"] - 0.5).abs().sort_values(ascending=False).index)

def matched_auc(df, flag, cols, rng, draws):
    #AUC per feature inside the flagged group vs the same quantity in random non-flagged groups of the same size
    g, pool = df[flag], df[~flag]
    n1, n0 = int((g["churn"] == 1).sum()), int((g["churn"] == 0).sum())
    ch, re = pool.index[pool["churn"] == 1], pool.index[pool["churn"] == 0]
    obs = np.array([auc_churn(g[c], g["churn"])[0] for c in cols])
    sims = np.zeros((draws, len(cols)))
    for i in range(draws):
        idx = np.concatenate([rng.choice(ch, n1, replace=False), rng.choice(re, n0, replace=False)])
        ranks = stats.rankdata(pool.loc[idx, cols].values, axis=0)
        sims[i] = (ranks[:n1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    p = ((np.abs(sims - 0.5) >= np.abs(obs - 0.5)).sum(axis=0) + 1) / (draws + 1)
    t = pd.DataFrame({"auc_flagged": obs, "random_mean": sims.mean(axis=0), "random_lo": np.quantile(sims, 0.025, axis=0),
                      "random_hi": np.quantile(sims, 0.975, axis=0), "p_vs_random": p}, index=cols)
    t["p_adj"] = bh(t["p_vs_random"])
    return t.reindex((t["auc_flagged"] - 0.5).abs().sort_values(ascending=False).index)

def design(df, cols):
    M = df[cols].copy()
    for c in LOG_COLS:
        if c in M.columns:
            M[c] = np.log1p(M[c])
    return M

def cv_auc(M, y, seed):
    #all base features together, logistic regression, out-of-fold AUC inside group
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    prob = cross_val_predict(model, M.values, y.values, cv=folds, method="predict_proba")[:, 1]
    return roc_auc_score(y, prob)

def separability(df, cols, rng, draws):
    M = design(df, cols)
    y = df["churn"]
    rows = [{"group": "all held-out players", "n": len(df), "n_churned": int(y.sum()), "cv_auc": cv_auc(M, y, 0)}]
    for det in DETS:
        flag = df[f"{det}_flag"]
        n1, n0 = int(y[flag].sum()), int((1 - y[flag]).sum())
        ch, re = df.index[~flag & (y == 1)], df.index[~flag & (y == 0)]
        sims = []
        for i in range(draws):
            idx = np.concatenate([rng.choice(ch, n1, replace=False), rng.choice(re, n0, replace=False)])
            sims.append(cv_auc(M.loc[idx], y.loc[idx], i))
        obs = cv_auc(M[flag], y[flag], 0)
        rows.append({"group": f"{det} flagged", "n": int(flag.sum()), "n_churned": n1, "cv_auc": obs,
                     "random_mean": np.mean(sims), "random_lo": np.quantile(sims, 0.025),
                     "random_hi": np.quantile(sims, 0.975), "frac_random_ge": float((np.array(sims) >= obs).mean())})
    return pd.DataFrame(rows).set_index("group")

def group_table(df):
    rows = {}
    for name, rule in GROUPS.items():
        m = rule(df)
        g, rest = df[m], df[~m]
        k, n = int(g["churn"].sum()), len(g)
        kr = int(rest["churn"].sum())
        odds, p = stats.fisher_exact([[k, n - k], [kr, len(rest) - kr]])
        lo, hi = wilson(k, n)
        up, used = 0, 0
        for fold in FOLDS:
            f = df["fold"] == fold
            if m[f].sum() >= 10:
                used += 1
                up += df.loc[f & m, "churn"].mean() > df.loc[f & ~m, "churn"].mean()
        rows[name] = {"n": n, "n_churned": k, "churn_rate": k / n, "ci_lo": lo, "ci_hi": hi,
                      "churn_rate_rest": kr / len(rest), "odds_ratio": odds, "p_value": p,
                      "folds_higher_than_rest": f"{up}/{used}",
                      "share_IForest_flag": df.loc[m, "IForest_flag"].mean(), "share_LOF_flag": df.loc[m, "LOF_flag"].mean()}
    t = pd.DataFrame(rows).T.infer_objects()
    t["p_adj"] = bh(t["p_value"].astype(float))
    return t

def group_by_anomaly(df):
    rows = []
    for name, rule in GROUPS.items():
        m = rule(df)
        for det in DETS:
            flag = df[f"{det}_flag"]
            a, b = df[m & flag], df[m & ~flag]
            p = np.nan
            if len(a) >= 10 and len(b) >= 10:
                ka, kb = int(a["churn"].sum()), int(b["churn"].sum())
                p = stats.fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
            rows.append({"group": name, "detector": det, "n_flagged": len(a), "churn_flagged": a["churn"].mean(),
                         "n_not_flagged": len(b), "churn_not_flagged": b["churn"].mean(), "p_value": p})
    t = pd.DataFrame(rows)
    t["p_adj"] = bh(t["p_value"].where(t["p_value"].notna(), 1.0).set_axis(range(len(t))))
    return t

def top_features(df, flag, cols, how_many=2):
    #unsupervised choice (no churn labels): features that separate flagged from typical players
    sd = df[cols].std()
    diff = ((df.loc[flag, cols].mean() - df.loc[~flag, cols].mean()) / sd).dropna()
    chosen = []
    for c in diff.abs().sort_values(ascending=False).index:
        if all(abs(df[c].corr(df[o])) < 0.95 for o, _ in chosen):
            chosen.append((c, np.sign(diff[c])))
        if len(chosen) == how_many:
            break
    return chosen

def conventional_group(df, feature, sign, k, rng):
    key = sign * df[feature].values
    order = np.lexsort((rng.random(len(df)), -key))
    return pd.Series(df.index.isin(df.index[order[:k]]), index=df.index)

def anomaly_vs_conventional(df, cols, rng):
    rows, profiles = [], []
    for det in DETS:
        flag = df[f"{det}_flag"]
        k = int(flag.sum())
        for feature, sign in top_features(df, flag, cols):
            conv = conventional_group(df, feature, sign, k, rng)
            name = f"top {k} by {'high' if sign > 0 else 'low'} {feature}"
            subsets = {"flagged and conventional": flag & conv, "flagged only": flag & ~conv, "conventional only": conv & ~flag}
            kf, kc = int(df.loc[flag, "churn"].sum()), int(df.loc[conv, "churn"].sum())
            only_f, only_c, both = (df[subsets[s]] for s in ["flagged only", "conventional only", "flagged and conventional"])
            kfo, kco = int(only_f["churn"].sum()), int(only_c["churn"].sum())
            p_only = stats.fisher_exact([[kfo, len(only_f) - kfo], [kco, len(only_c) - kco]])[1]
            rows.append({"detector": det, "conventional_group": name, "n_each": k, "churn_flagged": kf / k,
                         "churn_conventional": kc / k, "n_both": len(both),
                         "churn_both": both["churn"].mean(), "n_flagged_only": len(only_f),
                         "churn_flagged_only": only_f["churn"].mean(), "n_conv_only": len(only_c),
                         "churn_conv_only": only_c["churn"].mean(), "p_flagged_only_vs_conv_only": p_only})
            for s, m in subsets.items():
                profiles.append({"detector": det, "conventional_group": name, "subset": s, "n": int(m.sum()),
                                 "churn_rate": df.loc[m, "churn"].mean(), **df.loc[m, cols].median().to_dict()})
    return pd.DataFrame(rows), pd.DataFrame(profiles)

def plot_features(conv, tabs, out):
    feats = list(conv.index[:10])[::-1]
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (label, t) in enumerate([("all players", conv)] + list(tabs.items())):
        ax.barh(y + (i - 1) * 0.27, t.loc[feats, "auc"] - 0.5, 0.27, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("AUC - 0.5 of the feature for churned vs retained (right = higher in churned players)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_groups(t, base_rate, out):
    t = t.sort_values("churn_rate")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(t["churn_rate"].astype(float), y,
                xerr=[(t["churn_rate"] - t["ci_lo"]).astype(float), (t["ci_hi"] - t["churn_rate"]).astype(float)], fmt="o", capsize=3)
    ax.axvline(base_rate, color="k", ls="--", lw=1, label="overall churn rate")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i} (n={int(n)})" for i, n in zip(t.index, t["n"])])
    ax.set_xlabel("churn rate, 95% Wilson interval (held-out players)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_profiles(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    xmax = df["avg_retry"].quantile(0.995)
    for a, det in zip(ax, DETS):
        flag = df[f"{det}_flag"]
        a.scatter(df.loc[~flag, "avg_retry"], df.loc[~flag, "max_level"], s=4, color="lightgray", label="typical")
        for label, color, name in [(0, "tab:blue", "flagged, retained"), (1, "tab:red", "flagged, churned")]:
            s = df[flag & (df["churn"] == label)]
            a.scatter(s["avg_retry"], s["max_level"], s=14, color=color, alpha=0.7, label=name)
        a.set_xlim(0, xmax)
        a.set_yscale("log")
        a.set_xlabel("average retries per play (first 3 days)")
        a.set_title(f"{det}")
        a.legend(markerscale=1.5)
    ax[0].set_ylabel("highest level reached (log scale)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def plot_vs_conventional(t, df, out):
    rows = []
    for det in DETS:
        for i, (_, r) in enumerate(t[t["detector"] == det].iterrows()):
            if i == 0:
                rows.append((f"{det} flagged", r["churn_flagged"], r["n_each"]))
            rows.append((r["conventional_group"], r["churn_conventional"], r["n_each"]))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    for yi, (label, rate, n) in zip(y, rows):
        lo, hi = wilson(round(rate * n), n)
        ax.errorbar(rate, yi, xerr=[[rate - lo], [hi - rate]], fmt="o", capsize=3,
                    color="tab:red" if "flagged" in label else "tab:gray")
    ax.axvline(df["churn"].mean(), color="k", ls="--", lw=1, label="overall churn rate")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]} (n={r[2]})" for r in rows])
    ax.set_xlabel("churn rate, 95% Wilson interval")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()

def main(data_dir, scores_file, out_dir, draws):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    df = prepare(data_dir, scores_file)
    base = [c for c in pd.read_csv(scores_file, nrows=1, index_col=0).columns[:23]]
    cols = base + PPD_COLS
    lines = [f"held-out players {len(df)}, churned {int(df['churn'].sum())}, overall churn rate {df['churn'].mean():.3f}",
             f"PPD missing (held-out): " + ", ".join(f"{c} {int(df[c].isna().sum())}" for c in PPD_COLS), ""]
    miss = df["ppd_slope"].isna()
    lines.append(f"players without ppd_slope: n={int(miss.sum())}, churn rate {df.loc[miss, 'churn'].mean():.3f} "
                 f"vs {df.loc[~miss, 'churn'].mean():.3f} for the rest")
    for det in DETS:
        m = df[f"{det}_flag"]
        lines.append(f"{det} flagged without ppd_slope: {int(df.loc[m, 'ppd_slope'].isna().sum())} of {int(m.sum())}")
    lines.append("")

    conv = compare_outcomes(df, pd.Series(True, index=df.index), cols)
    conv.to_csv(f"{out_dir}/conventional_churned_vs_retained.csv")
    tabs = {}
    for det in DETS:
        flag = df[f"{det}_flag"]
        tabs[f"{det} flagged"] = compare_outcomes(df, flag, cols)
        tabs[f"{det} flagged"].to_csv(f"{out_dir}/{det}_flagged_churned_vs_retained.csv")
        compare_outcomes(df, ~flag, cols).to_csv(f"{out_dir}/{det}_typical_churned_vs_retained.csv")
        matched_auc(df, flag, base, rng, draws).to_csv(f"{out_dir}/{det}_flagged_vs_random_matched_groups.csv")
    sep = separability(df, base, rng, 100)
    sep.to_csv(f"{out_dir}/within_group_separability.csv")

    groups = group_table(df)
    groups.to_csv(f"{out_dir}/difficulty_group_churn.csv")
    group_by_anomaly(df).to_csv(f"{out_dir}/difficulty_groups_by_anomaly_flag.csv", index=False)
    compare_outcomes(df, df["avg_retry_hi"], cols).to_csv(f"{out_dir}/difficulty_within_high_retry_churned_vs_retained.csv")

    vs, profiles = anomaly_vs_conventional(df, base, rng)
    vs.to_csv(f"{out_dir}/anomaly_vs_conventional_groups.csv", index=False)
    profiles.to_csv(f"{out_dir}/anomaly_vs_conventional_profiles.csv", index=False)
    rows = []
    for det in DETS:
        flag = df[f"{det}_flag"]
        for fold in FOLDS:
            f = df["fold"] == fold
            rows.append({"detector": det, "fold": fold, "n_flagged": int((flag & f).sum()),
                         "churn_flagged": df.loc[flag & f, "churn"].mean(), "churn_typical": df.loc[~flag & f, "churn"].mean()})
    pd.DataFrame(rows).to_csv(f"{out_dir}/flag_churn_by_fold.csv", index=False)

    plot_features(conv, tabs, f"{out_dir}/behavioral_feature_differences.png")
    plot_groups(groups, df["churn"].mean(), f"{out_dir}/difficulty_group_churn.png")
    plot_profiles(df, f"{out_dir}/retry_vs_progression_profiles.png")
    plot_vs_conventional(vs, df, f"{out_dir}/anomaly_vs_conventional.png")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    lines.append("conventional churned vs retained (top 8):\n" + conv.head(8).round(3).to_string())
    for name, t in tabs.items():
        lines.append(f"\n{name} churned vs retained (top 8):\n" + t.head(8).round(3).to_string())
    lines.append("\nwithin-group separability (cross-validated LR AUC):\n" + sep.round(3).to_string())
    lines.append("\ndifficulty groups:\n" + groups.drop(columns=["ci_lo", "ci_hi"]).astype({"n": int}).round(3).to_string())
    lines.append("\nanomaly vs conventional:\n" + vs.round(3).to_string())
    lines.append("\nanomaly vs conventional profiles:\n" + profiles[["detector", "conventional_group", "subset", "n", "churn_rate",
                 "n_plays", "n_levels", "max_level", "avg_retry", "max_fail_streak", "win_rate", "n_active_days"]].round(2).to_string())
    with open(f"{out_dir}/behavioral_summary.txt", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--scores", default="results/heldout_scores.csv")
    p.add_argument("--out_dir", default="results/behavioral")
    p.add_argument("--draws", type=int, default=1000)
    args = p.parse_args()
    main(args.data_dir, args.scores, args.out_dir, args.draws)