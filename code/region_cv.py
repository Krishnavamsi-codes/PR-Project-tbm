"""Feedback item 1: leave-region-out CV. All rows of one geo_level_1 region are held out together,
so level-2 / level-3 ids of the test buildings never occur in training (ids are nested: verified).
Compared with ordinary stratified 5-fold CV on the same rows (pooled out-of-fold predictions).

    python code/region_cv.py           # 20k subsample (all models) + all rows (4 models)
Writes results/fb/region_cv.json.
"""
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import build, get_subsample, load_data

FB = common.RES / "fb"
FB.mkdir(exist_ok=True)
rf = RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1, class_weight="balanced_subsample")
models = {
    "Decision tree, raw ids": build(DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=0)),
    "Decision tree, TE+eng": build(DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=0), te=True, eng=True),
    "Logistic regression, TE+eng": build(LogisticRegression(C=0.3, max_iter=1000), te=True, eng=True),
    "Linear SVM, balanced, TE+eng": build(LinearSVC(C=0.05, max_iter=3000, class_weight="balanced"), te=True, eng=True),
    "Random forest, balanced, TE+eng": build(rf, te=True, eng=True),
    "HistGradientBoosting, TE+eng": build(HistGradientBoostingClassifier(max_iter=200, random_state=0), te=True, eng=True),
}


def fit_pred(est, X, y, tr, te):
    m = clone(est).fit(X.iloc[tr], y[tr])
    return te, m.predict(X.iloc[te])


def pooled(est, X, y, splits, nj):
    out = Parallel(n_jobs=nj)(delayed(fit_pred)(est, X, y, tr, te) for tr, te in splits)
    p = np.zeros(len(y), int)
    fold_f1, fold_acc = [], []
    for te, pr in out:
        p[te] = pr
        fold_f1.append(f1_score(y[te], pr, average="macro"))
        fold_acc.append(accuracy_score(y[te], pr))
    return p, fold_f1, fold_acc


def summarise(y, p, ff, fa):
    return dict(acc=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average="macro")),
                rec=recall_score(y, p, average=None).tolist(),
                fold_f1_mean=float(np.mean(ff)), fold_f1_std=float(np.std(ff, ddof=1)),
                fold_acc_mean=float(np.mean(fa)), fold_acc_std=float(np.std(fa, ddof=1)), n_folds=len(ff))


def run(tag, X, y, names):
    g = X.geo_level_1_id.values
    res = {}
    for name in names:
        est = models[name]
        t0 = time.time()
        r = {}
        # (a) ordinary stratified 5-fold (seen regions)
        sp = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        r["random"] = summarise(y, *pooled(est, X, y, sp, 5))
        # (b) leave-region-out: 5 folds of ~6 regions
        sp = list(GroupKFold(5).split(X, y, g))
        p_g, ff, fa = pooled(est, X, y, sp, 5)
        r["region5"] = summarise(y, p_g, ff, fa)
        # (c) leave-one-region-out (31 folds) - only on the subsample
        if tag == "20k":
            sp = list(LeaveOneGroupOut().split(X, y, g))
            p_l, ff, fa = pooled(est, X, y, sp, 16)
            r["loro"] = summarise(y, p_l, ff, fa)
            r["per_region"] = [dict(region=int(k), n=int((g == k).sum()), acc=float(accuracy_score(y[g == k], p_l[g == k])),
                                    grade3=float((y[g == k] == 2).mean())) for k in np.unique(g)]
        r["seconds"] = time.time() - t0
        res[name] = r
        print(tag, name, {k: round(v["macro_f1"], 4) for k, v in r.items() if isinstance(v, dict) and "macro_f1" in v}, flush=True)
        json.dump(res, open(FB / f"region_cv_{tag}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    Xs, ys = get_subsample()
    run("20k", Xs, ys, list(models))
    Xf, yf = load_data()
    run("full", Xf, yf, ["Decision tree, TE+eng", "Linear SVM, balanced, TE+eng", "HistGradientBoosting, TE+eng", "Random forest, balanced, TE+eng"])
    print("done")
