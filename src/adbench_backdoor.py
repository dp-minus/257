import argparse
import os
import sys
import numpy as np
import pandas as pd

#uses the cloned ADBench repo directly
ADB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "ADBench")
sys.path.insert(0, ADB)
from adbench.baseline.PyOD import PYOD
from adbench.datasets.data_generator import DataGenerator
from adbench.myutils import Utils

DETECTORS = ["IForest", "LOF", "ECOD"]

def main(out_dir, seeds):
    os.makedirs(out_dir, exist_ok=True)
    utils = Utils()
    rows = []
    for seed in seeds:
        #DataGenerator uses ADBench's preprocessing: subsample to 10000, 70/30 split, min-max scaling
        gen = DataGenerator(seed=seed, dataset="3_backdoor")
        data = gen.generator(la=1.0)
        X_train, y_train, X_test, y_test = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
        print(f"seed {seed}: train {X_train.shape}, test {X_test.shape}, test anomaly rate {y_test.mean():.4f}")
        for name in DETECTORS:
            model = PYOD(seed=seed, model_name=name)
            #unsupervised run: fit gets zero labels, the real labels are used for the metrics
            model.fit(X_train, np.zeros(len(X_train)))
            score = model.predict_score(X_test)
            m = utils.metric(y_true=y_test, y_score=score)
            rows.append({"seed": seed, "detector": name, "aucroc": m["aucroc"], "aucpr": m["aucpr"]})
            print(f"  {name}: AUCROC {m['aucroc']:.4f}  AUCPR {m['aucpr']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out_dir}/adbench_backdoor_per_seed.csv", index=False)
    summary = res.groupby("detector")[["aucroc", "aucpr"]].agg(["mean", "std"])
    summary.to_csv(f"{out_dir}/adbench_backdoor_summary.csv")
    print(summary.round(4).to_string())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    main(args.out_dir, args.seeds)