"""Feedback round (items 2, 3, 4): ordinal models, gradient boosting vs the competition metric
(micro-F1 = accuracy), and probability-threshold tuning, all on the 20k subsample with the SAME
5-fold x 3 splits and the same te+eng pipeline as every other method. Results: results/fb/*.json.

    python code/feedback_experiments.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import OOFThreshold, OrdinalFH, OrdinalRFReg, build, get_subsample, run_all
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

FB = common.RES / "fb"
FB.mkdir(exist_ok=True)
common.RES = FB
X, y = get_subsample()
rf = lambda **kw: RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1, **kw)
hgb = lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0)
B = lambda clf: build(clf, te=True, eng=True)
O, T, G = "Ordinal", "Threshold tuning", "Gradient boosting"
jobs = [
    ("fb_RF", B(rf()), "ref", "Random forest"),
    ("fb_RF_bal", B(rf(class_weight="balanced_subsample")), "ref", "Random forest, class-weighted"),
    ("fb_RF_thr", B(OOFThreshold(rf())), T, "Random forest + threshold tuning"),
    ("fb_RF_bal_thr", B(OOFThreshold(rf(class_weight="balanced_subsample"))), T, "Class-weighted RF + threshold tuning"),
    ("fb_OrdFH", B(OrdinalFH(rf(class_weight="balanced_subsample"))), O, "Ordinal Frank-Hall RF (weighted)"),
    ("fb_OrdFH_plain", B(OrdinalFH(rf())), O, "Ordinal Frank-Hall RF (unweighted)"),
    ("fb_OrdReg", B(OrdinalRFReg()), O, "Ordinal regression RF + tuned cut-points"),
    ("fb_HistGB", B(hgb()), G, "HistGradientBoosting"),
    ("fb_HistGB_thr", B(OOFThreshold(hgb())), T, "HistGradientBoosting + threshold tuning"),
    ("fb_LGBM", B(LGBMClassifier(n_estimators=300, learning_rate=0.05, n_jobs=1, verbose=-1, random_state=0)), G, "LightGBM"),
    ("fb_LGBM_bal", B(LGBMClassifier(n_estimators=300, learning_rate=0.05, n_jobs=1, verbose=-1, random_state=0,
                                     class_weight="balanced")), G, "LightGBM, class-weighted"),
]
run_all(jobs, X, y)
print("done")
