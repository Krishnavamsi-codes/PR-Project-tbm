"""Feedback items 3/4 on all 260,601 rows (5-fold, 1 repeat): HistGradientBoosting with
probability-threshold tuning (the plain / class-weighted boosting runs exist in results/full).
    python code/full_feedback.py      -> results/fb/full_HistGB_thr.json"""
import json, os, sys
os.environ["PR_FULL"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import OOFThreshold, build, get_subsample, run_all
from sklearn.ensemble import HistGradientBoostingClassifier
FB = common.RES / "fb"; FB.mkdir(exist_ok=True); common.RES = FB
X, y = get_subsample()
hgb = lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0)
run_all([("full_HistGB_thr", build(OOFThreshold(hgb()), te=True, eng=True), "Threshold tuning", "HistGB + threshold tuning (all rows)")], X, y)
print("done")
