#!/bin/bash
#clones the two research repos into external (only what is needed from ADBench)
mkdir -p external
cd external
[ -d DAF-for-churn ] || git clone --depth 1 https://github.com/JiayuLi-997/DAF-for-churn.git
if [ ! -d ADBench ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/Minqi824/ADBench.git
  cd ADBench
  git sparse-checkout set --no-cone adbench/__init__.py adbench/myutils.py adbench/baseline/__init__.py     adbench/baseline/PyOD.py adbench/datasets/__init__.py adbench/datasets/data_generator.py     adbench/datasets/Classical/3_backdoor.npz LICENSE README.md
  mkdir -p adbench/datasets/CV_by_ResNet18 adbench/datasets/NLP_by_BERT
fi