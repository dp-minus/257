import os
import sys
import numpy as np
import pandas as pd

#DAF's difficulty-flow fitting code (PPD)
DAF_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "DAF-for-churn", "src")
sys.path.insert(0, DAF_SRC)
from Difficulty_Flow.Difficulty_fitting import Fit_model

def load_logs(data_dir):
    logs = pd.read_csv(f"{data_dir}/interactions.csv")
    print(logs.dtypes, logs.shape, sep="\n")
    return logs

def clean_logs(logs):
    need = ["user_id", "session_id", "level_id", "win", "duration", "energy", "retry_time",
            "timestamp", "item_all", "session_depth", "time"]
    missing = [c for c in need if c not in logs.columns]
    assert not missing, f"missing columns: {missing}"
    logs = logs.copy()
    for c in ["win", "duration", "energy", "retry_time", "item_all", "session_depth", "timestamp"]:
        logs[c] = pd.to_numeric(logs[c], errors="coerce")
    logs["time"] = pd.to_datetime(logs["time"], errors="coerce")
    logs = logs.dropna(subset=["user_id", "level_id", "session_id", "win", "timestamp", "time"])
    logs = logs[logs["duration"].isna() | (logs["duration"] >= 0)]
    logs = logs[logs["retry_time"].isna() | (logs["retry_time"] >= 0)]
    assert len(logs) > 0, "no interactions left after cleaning"
    logs = logs.sort_values(["user_id", "timestamp"])
    date = (logs["time"] - pd.Timedelta(hours=4)).dt.normalize()
    logs["day"] = (date - date.groupby(logs["user_id"]).transform("min")).dt.days
    return logs

def fail_streaks(logs):
    lost = 1 - logs["win"]
    block = logs["win"].groupby(logs["user_id"]).cumsum()
    run = lost.groupby([logs["user_id"], block]).cumsum()
    return run.groupby(logs["user_id"]).max()

def stuck_levels(logs):
    g = logs.groupby(["user_id", "level_id"])["win"].agg(["size", "max"])
    stuck = (g["size"] >= 3) & (g["max"] == 0)
    return stuck.groupby("user_id").sum()

def apply_cutoff(logs, cutoff):
    #cutoff: series of user_id -> first day NOT visible (same value for everyone in the main runs)
    cut = logs["user_id"].map(cutoff)
    return logs[logs["day"] < cut], cut[logs["day"] < cut]

def build_features(logs, cutoff):
    logs, cut = apply_cutoff(logs, cutoff)
    g = logs.groupby("user_id")
    late = logs["day"] >= cut / 2
    feats = pd.DataFrame({
        "n_plays": g.size(),
        "win_rate": g["win"].mean(),
        "avg_duration": g["duration"].mean(),
        "duration_std": g["duration"].std(),
        "avg_retry": g["retry_time"].mean(),
        "retry_std": g["retry_time"].std(),
        "retry_frac": (logs["retry_time"] > 0).groupby(logs["user_id"]).mean(),
        "n_levels": g["level_id"].nunique(),
        "n_levels_won": logs[logs["win"] == 1].groupby("user_id")["level_id"].nunique(),
        "max_level": g["level_id"].max(),
        "level_span": g["level_id"].max() - g["level_id"].min(),
        "n_sessions": g["session_id"].nunique(),
        "avg_session_depth": g["session_depth"].mean(),
        "avg_energy": g["energy"].mean(),
        "avg_items": g["item_all"].mean(),
        "max_fail_streak": fail_streaks(logs),
        "n_stuck_levels": stuck_levels(logs),
        "n_active_days": g["day"].nunique(),
        "last_active_day": g["day"].max(),
        "late_play_share": late.groupby(logs["user_id"]).mean(),
    })
    feats["n_levels_won"] = feats["n_levels_won"].fillna(0)
    feats["plays_per_level"] = feats["n_plays"] / feats["n_levels"]
    feats["plays_per_session"] = feats["n_plays"] / feats["n_sessions"]
    feats["days_since_last"] = cutoff.reindex(feats.index) - 1 - feats["last_active_day"]
    feats[["duration_std", "retry_std"]] = feats[["duration_std", "retry_std"]].fillna(0)
    return feats.replace([np.inf, -np.inf], np.nan), logs

def level_challenge(logs, train_ids):
    #DAF's "global retry time" of a level: mean retry_time of first wins, from training players only
    wins = logs[logs["user_id"].isin(train_ids) & (logs["win"] == 1)]
    first_win = wins.groupby(["user_id", "level_id"]).head(1)
    return first_win.groupby("level_id")["retry_time"].mean()

def ppd_features(logs, challenge, min_levels=3):
    #per-player difficulty line (DAF Fit_model.oneuser_fit) + average gap to the level challenge
    model = Fit_model()
    wins = logs[logs["win"] == 1].groupby(["user_id", "level_id"]).head(1).copy()
    wins["challenge"] = wins["level_id"].map(challenge)
    wins = wins.dropna(subset=["challenge", "retry_time"])
    rows = {}
    for uid, w in wins.groupby("user_id"):
        gap = (w["retry_time"] - w["challenge"]).mean()
        w = w.groupby("challenge")["retry_time"].mean().sort_index()
        if len(w) >= min_levels:
            a, b, mse, r = model.oneuser_fit(w.index.to_numpy(), w.to_numpy())
        else:
            a, b = np.nan, np.nan
        rows[uid] = {"ppd_slope": a, "ppd_intercept": b, "ppd_gap": gap}
    return pd.DataFrame.from_dict(rows, orient="index")

def load_labels(data_dir):
    labels = pd.read_csv(f"{data_dir}/labels.csv").set_index("user_id")
    assert labels["label"].isin([0, 1]).all(), "labels must be 0/1"
    return labels

def load_dataset(data_dir, cutoff=3):
    #cutoff = int: same fixed observation window for every player (days 0..cutoff-1)
    #cutoff = "end_day": the old per-player window taken from the label file (kept only to show the leak)
    logs = clean_logs(load_logs(data_dir))
    labels = load_labels(data_dir)
    if cutoff == "end_day":
        cut = labels["end_day"]
    else:
        cut = pd.Series(cutoff, index=labels.index)
    feats, window = build_features(logs, cut)
    assert (window["day"] < window["user_id"].map(cut)).all()
    data = feats.join(labels["label"], how="inner")
    print(f"{len(data)} players, max day used {window['day'].max()}")
    return data.drop(columns="label"), data["label"].astype(int), window