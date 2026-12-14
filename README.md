# Anomaly-Aware Difficulty Modeling for Player Churn and Retention

## Data and references
- https://cloud.tsinghua.edu.cn/d/3a13277acd6b4daab1f3/
- https://github.com/JiayuLi-997/DAF-for-churn
- https://jiayuli-997.github.io/files/KDD2021-LiJY-Churn_Prediction.pdf
- https://github.com/Minqi824/ADBench

Data isn't included, please download the following and add to `data/`:
- `interactions.csv` - Tsinghua.
- `labels.csv`, `dataset_split/fold-1` to `fold-5` (`train.uid.npy`, `dev.uid.npy`) from the DAF repository's `data/` directory.

## Install + Run
Install dependencies and set up external repositories:
```bash
pip install -r requirements.txt
bash setup_external.sh
```

Run from the project root in the following order:
```bash
python src/experiment.py
python src/analysis.py
python src/behavioral.py
```

ADBench benchmark experiment:
```bash
python src/adbench_backdoor.py
```

Outputs write to `results/`.
