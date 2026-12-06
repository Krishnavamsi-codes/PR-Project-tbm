"""Builds Earthquake_Damage_PR.ipynb (standalone notebook) from the project sources.
The reusable classes are copied verbatim from code/common.py so notebook and scripts cannot drift.
    python notebook/make_notebook.py
"""
import ast
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "code" / "common.py").read_text(encoding="utf-8")
tree = ast.parse(src)
lines = src.splitlines()


def grab(*names):
    out = []
    for node in tree.body:
        nm = getattr(node, "name", None)
        if nm is None and isinstance(node, ast.Assign):
            nm = node.targets[0].id if isinstance(node.targets[0], ast.Name) else None
        if nm in names:
            out.append("\n".join(lines[node.lineno - 1: node.end_lineno]))
    return "\n\n\n".join(out)


cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md("""# Earthquake building-damage grading: standalone project notebook
**Pattern Recognition project, Monsoon 2026.** Team: Sri Harasha Adithya, KVNM Krishnavamsi, Kommi Vishal Venkat Vaibhav.
Repository: https://github.com/Krishnavamsi-codes/PR-Project-tbm

This notebook runs the whole study **without any input**: *Kernel -> Restart & Run All*. It only needs
`train_values.csv` and `train_labels.csv` (the *Richter's Predictor* training files), found automatically in
`./data`, `../data` or the current folder. Everything learned from data (target encoding, scaling, PCA, class weights,
probability thresholds, ordinal cut-points) is fitted on the training part of each fold only.

| Section | Content | Feedback point |
|---|---|---|
| 1 | Data, EDA, is the 20k subsample representative? | - |
| 2 | Feature extraction ablation (target encoding, engineering, PCA, selection) | - |
| 3 | Model families on the 20k subsample, 5-fold x 3 repeats | 3 (gradient boosting) |
| 4 | Class weighting vs probability-threshold tuning | 4 |
| 5 | Ordinal models vs the balanced random forest | 2 |
| 6 | Gradient boosting and the competition metric (micro-F1), incl. boosting on all 260,601 rows vs published scores | 3 |
| 7 | Leave-region-out CV (grouped by `geo_level_1_id`) | 1 |
| 8 | 20k vs all-rows learning curve (and optional full 5-fold run) | - |

Run time: roughly 25 min on 16 cores, of which about 4 min is the all-rows boosting run in Section 6 (set `FAST = True` below for a 3-minute smoke test).""")

code('''
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")          # parallelism is across folds, one thread per worker
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import stats
try:
    from lightgbm import LGBMClassifier
except ImportError:                      # install once, non-interactively, if the package is missing
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "lightgbm"])
    from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score)
from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut, RepeatedStratifiedKFold, StratifiedKFold, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# ------------------------------------------------------------------ configuration (no prompts)
FAST = os.environ.get("PR_FAST") == "1"      # True: tiny smoke test; default False = the settings used in the report
SEED = 42
N_SUB = 4000 if FAST else 20000             # stratified subsample used for the main comparison
N_SPLITS, N_REPEATS = (3, 1) if FAST else (5, 3)
N_JOBS = max(1, os.cpu_count() or 1)
RUN_SLOW_SVM = False                         # exact RBF-SVM costs ~6 min on 16 cores; set True to include it
RUN_FULL_5FOLD = False                       # True: also run 5-fold CV of two models on all 260,601 rows (~15 min)
RUN_FULL_BOOST = not FAST                    # 5-fold CV of HistGB and LightGBM on all rows for the competition comparison (~4 min)
OUT = Path("notebook_outputs"); OUT.mkdir(exist_ok=True)
CANDIDATES = [Path("data"), Path("../data"), Path(".")]
DATA = next((p for p in CANDIDATES if (p / "train_values.csv").exists()), None)
assert DATA is not None, "Put train_values.csv and train_labels.csv into ./data (they are part of the repository)."
GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
print("data folder:", DATA.resolve(), "| cores:", N_JOBS, "| FAST:", FAST)
''')

md("## 0. Reusable components (copied from `code/common.py`)\nEngineered features, hierarchical out-of-fold target encoding, leak-free pipeline builder, metrics, ordinal and threshold-tuning estimators.")
code(grab("Engineer", "GeoTargetEncoder", "prep_steps", "build", "metrics", "OrdinalFH", "OrdinalRFReg", "OOFThreshold"))

code('''
def load_data():
    X = pd.read_csv(DATA / "train_values.csv"); y = pd.read_csv(DATA / "train_labels.csv")
    assert (X.building_id.values == y.building_id.values).all()
    return X.drop(columns="building_id"), y.damage_grade.values - 1

XA, yA = load_data()                                           # all 260,601 rows
sub_idx = train_test_split(np.arange(len(XA)), test_size=N_SUB, stratify=yA, random_state=SEED)[1]
X, y = XA.iloc[sub_idx].reset_index(drop=True), yA[sub_idx]    # the 20k subsample (class-proportional, seed 42)
SPLITS = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(X, y))
print("all rows:", XA.shape, "| subsample:", X.shape, "| runs per method:", len(SPLITS))

def _fold(est, X, y, tr, te):
    m = clone(est).fit(X.iloc[tr], y[tr]); p = m.predict(X.iloc[te])
    return metrics(y[te], p)

RES = {}
def run(name, est, label=None, X=X, y=y, splits=SPLITS, n_jobs=N_JOBS):
    """Repeated stratified CV for one pipeline; identical splits for every method (paired comparisons)."""
    t0 = time.time()
    f = Parallel(n_jobs=min(n_jobs, len(splits)))(delayed(_fold)(est, X, y, tr, te) for tr, te in splits)
    r = dict(label=label or name, acc=np.array([a["acc"] for a in f]), f1=np.array([a["macro_f1"] for a in f]),
             rec=np.mean([a["rec"] for a in f], 0), prec=np.mean([a["prec"] for a in f], 0),
             cm=np.sum([a["cm"] for a in f], 0), sec=time.time() - t0)
    RES[name] = r
    print(f"{r['label']:<44} acc {r['acc'].mean():.3f}+-{r['acc'].std(ddof=1):.3f}  macro-F1 {r['f1'].mean():.3f}+-{r['f1'].std(ddof=1):.3f}  rec1 {r['rec'][0]:.2f}  ({r['sec']:.0f}s)")
    return r

def corr_ttest(a, b, test_frac=1 / (N_SPLITS - 1)):
    """Nadeau-Bengio corrected resampled t-test on paired per-run scores (a better than b if diff > 0)."""
    d = RES[a]["f1"] - RES[b]["f1"]; k = len(d)
    t = d.mean() / np.sqrt((1 / k + test_frac) * d.var(ddof=1) + 1e-18)
    return d.mean(), 2 * stats.t.sf(abs(t), k - 1)

def table(names):
    rows = [dict(Model=RES[n]["label"], Accuracy=f"{RES[n]['acc'].mean():.3f} +- {RES[n]['acc'].std(ddof=1):.3f}",
                 MacroF1=f"{RES[n]['f1'].mean():.3f} +- {RES[n]['f1'].std(ddof=1):.3f}",
                 Rec1=round(RES[n]["rec"][0], 3), Rec2=round(RES[n]["rec"][1], 3), Rec3=round(RES[n]["rec"][2], 3),
                 Seconds=round(RES[n]["sec"])) for n in names]
    return pd.DataFrame(rows)
''')

md("## 1. Data, EDA and representativeness of the 20k subsample")
code('''
print("rows, columns:", XA.shape, "| missing values:", int(XA.isna().sum().sum()))
share = lambda v: np.bincount(v) / len(v)
print("class shares (all rows):", share(yA).round(4), "| subsample:", share(y).round(4))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
ax[0].bar(["1", "2", "3"], share(yA), color=["#4C9A2A", "#E69F00", "#C0392B"]); ax[0].set_title("Damage grade shares")
for g, c in zip(range(3), ["#4C9A2A", "#E69F00", "#C0392B"]):
    ax[1].hist(np.log1p(XA.age[yA == g].clip(upper=200)), 30, alpha=.5, color=c, density=True, label=f"grade {g+1}")
ax[1].legend(fontsize=7); ax[1].set_title("log(1 + age) by grade")
r = pd.Series(yA == 2).groupby(XA.geo_level_1_id.values).mean()
ax[2].bar(r.index, r.values, color="#2A7AB0"); ax[2].set_title("share of grade 3 per geo_level_1 region")
plt.tight_layout(); plt.savefig(OUT / "eda.png", dpi=150); plt.show()
print(f"grade-3 share per level-1 region: min {r.min():.3f}, max {r.max():.3f}")
rows = []
for c in ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families"]:
    ks = stats.ks_2samp(XA[c], X[c]); rows.append((c, round(XA[c].mean(), 3), round(X[c].mean(), 3), round(ks.statistic, 4), round(ks.pvalue, 3)))
print(pd.DataFrame(rows, columns=["attribute", "mean_all", "mean_subsample", "KS", "p"]).to_string(index=False))
l3a, l3s = XA.geo_level_3_id.value_counts(), X.geo_level_3_id.value_counts()
print(f"level-3 regions: {len(l3a)} (median {l3a.median():.0f} buildings) vs {len(l3s)} in the subsample (median {l3s.median():.0f})")
''')

md("## 2. Feature extraction ablation (RQ1)\nTarget encoding of the three geographic ids, engineered features, PCA, mutual-information top-20 and Fisher top-20 (decision tree and balanced linear SVM; all steps inside the pipeline).")
code('''
mi20 = [("sel", SelectKBest(mutual_info_classif, k=20))]
pca = [("pca", PCA(0.95, random_state=0))]
tree = lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=0)
svc = lambda: LinearSVC(C=0.05, max_iter=3000, class_weight="balanced")
run("tree_raw", build(tree()), "Decision tree, raw ids")
run("tree_te", build(tree(), te=True), "Decision tree, + target encoding")
run("tree_te_eng", build(tree(), te=True, eng=True), "Decision tree, + TE + engineered")
run("tree_mi", build(tree(), te=True, eng=True, extra=mi20), "Decision tree, TE+eng + MI top-20")
run("tree_pca", build(tree(), te=True, eng=True, extra=pca), "Decision tree, TE+eng + PCA 95%")
run("svc_raw", build(svc()), "Linear SVM bal., raw ids")
run("svc_te_eng", build(svc(), te=True, eng=True), "Linear SVM bal., TE + eng")
run("svc_pca", build(svc(), te=True, eng=True, extra=pca), "Linear SVM bal., TE+eng + PCA 95%")
for a, b in [("tree_te", "tree_raw"), ("svc_te_eng", "svc_raw"), ("tree_pca", "tree_te_eng")]:
    d, p = corr_ttest(a, b); print(f"{RES[a]['label']}  vs  {RES[b]['label']}:  diff {d:+.3f}  corrected p = {p:.4f}")
''')

md("## 3. Model families on te+eng features (20k subsample)\nDecision tree, random forest, linear models, MLP (reference only), optional SVM-RBF, and gradient boosting.")
code('''
rf = lambda **kw: RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1, **kw)
hgb = lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0)
lgbm = lambda **kw: LGBMClassifier(n_estimators=300, learning_rate=0.05, n_jobs=1, verbose=-1, random_state=0, **kw)
B = lambda clf: build(clf, te=True, eng=True)
run("RF", B(rf()), "Random forest")
run("RF_bal", B(rf(class_weight="balanced_subsample")), "Random forest, class-weighted")
run("LogReg", B(LogisticRegression(C=0.3, max_iter=1000)), "Logistic regression")
run("LogReg_bal", B(LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced")), "Logistic regression, class-weighted")
run("LinSVC_bal", B(svc()), "Linear SVM, class-weighted")
run("MLP", B(MLPClassifier((128, 64), early_stopping=True, max_iter=300, random_state=0)), "MLP 128-64 (reference only)")
if RUN_SLOW_SVM:
    from sklearn.svm import SVC
    run("SVM_rbf_bal", B(SVC(C=1, gamma="scale", class_weight="balanced")), "SVM-RBF, class-weighted")
run("HistGB", B(hgb()), "HistGradientBoosting")
run("LGBM", B(lgbm()), "LightGBM")
run("LGBM_bal", B(lgbm(class_weight="balanced")), "LightGBM, class-weighted")
fam = ["tree_raw", "tree_te_eng", "RF", "RF_bal", "LogReg", "LogReg_bal", "LinSVC_bal", "MLP"] + (["SVM_rbf_bal"] if RUN_SLOW_SVM else []) + ["HistGB", "LGBM", "LGBM_bal"]
tab_fam = table(fam); tab_fam.to_csv(OUT / "families.csv", index=False); tab_fam
''')

md("## 4. Class weighting versus probability-threshold tuning (feedback 4)\n`OOFThreshold` multiplies the predicted probabilities by per-class weights chosen to maximise macro-F1 on **out-of-fold training probabilities** (inner 3-fold CV), then refits the base model; the test fold is never used.")
code('''
run("RF_thr", B(OOFThreshold(rf())), "RF + threshold tuning (unweighted base)")
run("RF_bal_thr", B(OOFThreshold(rf(class_weight="balanced_subsample"))), "Class-weighted RF + threshold tuning")
run("HistGB_thr", B(OOFThreshold(hgb())), "HistGradientBoosting + threshold tuning")
run("LGBM_thr", B(OOFThreshold(lgbm())), "LightGBM + threshold tuning")
for a, b in [("RF_thr", "RF"), ("RF_thr", "RF_bal"), ("RF_bal_thr", "RF_bal"), ("HistGB_thr", "HistGB"), ("LGBM_thr", "LGBM")]:
    d, p = corr_ttest(a, b); print(f"{RES[a]['label']}  vs  {RES[b]['label']}:  diff {d:+.3f}  corrected p = {p:.4f}")
table(["RF", "RF_bal", "RF_thr", "RF_bal_thr", "HistGB", "HistGB_thr", "LGBM", "LGBM_thr"])
''')

md("## 5. Ordinal approaches versus the balanced random forest (feedback 2)\nThe grades are ordered 1 < 2 < 3. (a) **Frank-Hall**: two binary forests for P(y>1) and P(y>2); (b) **ordinal regression**: a forest regressor on the grade whose two cut-points are tuned for macro-F1 on out-of-bag predictions. Besides accuracy and macro-F1 we report the mean absolute grade error (MAE) and the rate of 1<->3 errors.")
code('''
run("OrdFH", B(OrdinalFH(rf(class_weight="balanced_subsample"))), "Ordinal Frank-Hall RF (weighted)")
run("OrdFH_plain", B(OrdinalFH(rf())), "Ordinal Frank-Hall RF (unweighted)")
run("OrdReg", B(OrdinalRFReg()), "Ordinal regression RF + tuned cut-points")
def ordinal_err(n):
    cm = RES[n]["cm"]; i, j = np.indices((3, 3)); return (np.abs(i - j) * cm).sum() / cm.sum(), (cm[0, 2] + cm[2, 0]) / cm.sum()
rows = []
for n in ["RF", "RF_bal", "OrdFH", "OrdFH_plain", "OrdReg"]:
    mae, far = ordinal_err(n); rows.append(dict(Model=RES[n]["label"], Accuracy=round(RES[n]["acc"].mean(), 3), MacroF1=round(RES[n]["f1"].mean(), 3),
                                              MAE=round(mae, 3), Err_1_vs_3_pct=round(100 * far, 2), Rec1=round(RES[n]["rec"][0], 3)))
tab_ord = pd.DataFrame(rows); tab_ord.to_csv(OUT / "ordinal.csv", index=False)
for n in ["OrdFH", "OrdReg"]:
    d, p = corr_ttest(n, "RF_bal"); print(f"{RES[n]['label']} vs class-weighted RF: macro-F1 diff {d:+.3f}, corrected p = {p:.4f}")
tab_ord
''')

md("## 6. Gradient boosting and the competition metric (feedback 3)\nThe DrivenData competition reports **micro-averaged F1**. For single-label multi-class prediction micro-F1 equals accuracy, so the accuracy column below is directly the competition metric (on our cross-validation folds, not on the hidden test set). The first table is on the 20k subsample; the second cell retrains the two boosting models on all 260,601 rows, the setting in which competition entries are trained, and puts them next to a published score.")
code('''
rows = []
for n in ["tree_raw", "RF", "RF_bal", "LinSVC_bal", "HistGB", "LGBM", "LGBM_bal", "HistGB_thr", "OrdFH"]:
    rows.append(dict(Model=RES[n]["label"], micro_F1=round(RES[n]["acc"].mean(), 4), macro_F1=round(RES[n]["f1"].mean(), 4), Rec_grade1=round(RES[n]["rec"][0], 3)))
tab_micro = pd.DataFrame(rows); tab_micro.to_csv(OUT / "micro_vs_macro.csv", index=False); tab_micro
''')
code('''
# Boosting on all 260,601 rows (5-fold, same pipeline and hyper-parameters as on the 20k subsample)
if RUN_FULL_BOOST:
    sp_full = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(XA, yA))
    run("full_HistGB", B(hgb()), "All rows: HistGradientBoosting", X=XA, y=yA, splits=sp_full, n_jobs=5)
    run("full_LGBM", B(lgbm()), "All rows: LightGBM", X=XA, y=yA, splits=sp_full, n_jobs=5)
    rows = [dict(Source="This work, 20k subsample, 5x3-fold CV", Model=RES[n]["label"], micro_F1=f"{RES[n]['acc'].mean():.4f}") for n in ["HistGB", "LGBM"]]
    rows += [dict(Source="This work, all 260,601 rows, 5-fold CV", Model=RES[n]["label"], micro_F1=f"{RES[n]['acc'].mean():.4f} +- {RES[n]['acc'].std(ddof=1):.4f}") for n in ["full_HistGB", "full_LGBM"]]
    rows += [dict(Source="Published solution (Goodsea, 'Richter's Eye', self-reported on the competition test set)", Model="(their best submission)", micro_F1="0.7521")]
    tab_comp = pd.DataFrame(rows); tab_comp.to_csv(OUT / "competition_comparison.csv", index=False)
    print("Splits differ (our CV folds vs the hidden test set), so the comparison is indicative only.")
else:
    tab_comp = None; print("Skipped in FAST mode (RUN_FULL_BOOST = False).")
tab_comp
''')

md("## 7. Leave-region-out CV, grouped by `geo_level_1_id` (feedback 1)\nAll buildings of a region are held out together; since region ids are nested (checked below) the level-2 and level-3 ids of the test buildings are then unseen too. The target encoder falls back to the global prior, so the geographic features carry no information for held-out regions. Predictions are pooled over folds; for 5-fold `GroupKFold` the per-fold spread is also reported.")
code('''
print("ids nested:", XA.groupby("geo_level_2_id").geo_level_1_id.nunique().max() == 1 and XA.groupby("geo_level_3_id").geo_level_2_id.nunique().max() == 1)
G = X.geo_level_1_id.values
region_models = {"Decision tree, TE+eng": B(tree()), "Logistic regression": B(LogisticRegression(C=0.3, max_iter=1000)),
                 "Linear SVM, class-weighted": B(svc()), "Random forest, class-weighted": B(rf(class_weight="balanced_subsample")),
                 "HistGradientBoosting": B(hgb())}
def fit_pred(est, X, y, tr, te):
    return te, clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
def pooled(est, splits):
    out = Parallel(n_jobs=min(N_JOBS, len(splits)))(delayed(fit_pred)(est, X, y, tr, te) for tr, te in splits)
    p = np.zeros(len(y), int); ff = []
    for te, pr in out: p[te] = pr; ff.append(f1_score(y[te], pr, average="macro"))
    return p, ff
rows, per_region = [], {}
for name, est in region_models.items():
    p_r, _ = pooled(est, list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)))
    p_g, ff = pooled(est, list(GroupKFold(5).split(X, y, G)))
    p_l, _ = pooled(est, list(LeaveOneGroupOut().split(X, y, G))) if not FAST else (p_g, None)
    per_region[name] = p_l
    rows.append(dict(Model=name, random_acc=accuracy_score(y, p_r), random_F1=f1_score(y, p_r, average="macro"),
                     region5_acc=accuracy_score(y, p_g), region5_F1=f1_score(y, p_g, average="macro"), region5_F1_fold_std=np.std(ff, ddof=1),
                     LORO_acc=accuracy_score(y, p_l), LORO_F1=f1_score(y, p_l, average="macro"), LORO_rec1=recall_score(y, p_l, average=None)[0]))
tab_region = pd.DataFrame(rows).round(3); tab_region.to_csv(OUT / "region_cv.csv", index=False); print(tab_region.to_string(index=False))
best = "Random forest, class-weighted"; pr_ = per_region[best]
reg = pd.DataFrame({"region": np.unique(G)}); reg["n"] = [(G == k).sum() for k in reg.region]
reg["acc"] = [accuracy_score(y[G == k], pr_[G == k]) for k in reg.region]; reg["grade3_share"] = [(y[G == k] == 2).mean() for k in reg.region]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
tab_region.set_index("Model")[["random_F1", "region5_F1", "LORO_F1"]].plot.bar(ax=ax[0], rot=25, color=["#2A7AB0", "#E69F00", "#C0392B"]); ax[0].set_ylabel("pooled macro-F1"); ax[0].set_ylim(.4, .75)
ax[1].scatter(reg.grade3_share, reg.acc, s=reg.n / 25, alpha=.7); ax[1].set_xlabel("true grade-3 share of the region"); ax[1].set_ylabel("accuracy when region held out"); ax[1].set_title("balanced RF, leave-one-region-out")
plt.tight_layout(); plt.savefig(OUT / "region_cv.png", dpi=150); plt.show()
''')

md("## 8. 20k versus larger training sets\nLearning curve on one fixed stratified 20 % hold-out of all 260,601 rows (training sizes up to 80 % of all rows).")
code('''
tr_all, te_all = train_test_split(np.arange(len(XA)), test_size=0.2, stratify=yA, random_state=SEED)
sizes = [2000, 5000, 20000] if FAST else [2000, 5000, 10000, 20000, 50000, 100000, len(tr_all)]
lc_models = {"Decision tree (TE+eng)": B(tree()), "Linear SVM, class-weighted": B(svc()),
             "Random forest, class-weighted": B(RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=N_JOBS, class_weight="balanced_subsample"))}
rows = []
for name, est in lc_models.items():
    for n in sizes:
        sel = tr_all if n >= len(tr_all) else train_test_split(tr_all, train_size=n, stratify=yA[tr_all], random_state=SEED)[0]
        m = clone(est).fit(XA.iloc[sel], yA[sel]); p = m.predict(XA.iloc[te_all])
        rows.append(dict(model=name, n=n, acc=accuracy_score(yA[te_all], p), macro_f1=f1_score(yA[te_all], p, average="macro"), rec1=recall_score(yA[te_all], p, average=None)[0]))
        print(name, n, round(rows[-1]["macro_f1"], 4), flush=True)
lc = pd.DataFrame(rows); lc.to_csv(OUT / "learning_curve.csv", index=False)
fig, ax = plt.subplots(figsize=(5.5, 3.3))
for name, d in lc.groupby("model"): ax.plot(d.n, d.macro_f1, "o-", label=name)
ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("macro-F1 (fixed hold-out)"); ax.axvline(20000, ls=":", c="k", lw=.8); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "learning_curve.png", dpi=150); plt.show()
lc.pivot(index="n", columns="model", values="macro_f1").round(3)
''')
code('''
if RUN_FULL_5FOLD:      # optional: the 5-fold confirmation on all rows reported in the paper (about 15 min on 16 cores)
    sp = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(XA, yA))
    for n, est in [("full_LinSVC_bal", B(svc())), ("full_RF_bal", B(rf(class_weight="balanced_subsample")))]:
        run(n, est, n.replace("full_", "All rows: "), X=XA, y=yA, splits=sp, n_jobs=5)
else:
    print("Skipped (RUN_FULL_5FOLD = False). Cached results of the paper's all-rows runs are in results_full/summary.md")
''')

md("""## Summary: which model is best?
Everything below is computed from the runs above, so it always reflects the current results.
* **Table A** ranks every model on the 20k subsample (identical 5x3 folds) by **macro-F1**, the project's selection metric. Models whose difference from the top model is *not* significant (corrected t-test, p >= 0.05) are marked as tied.
* **Table B** gives the competition metric (**micro-F1**) of gradient boosting trained on **all 260,601 rows**, next to a published solution.
* **Key findings** are printed at the end. All tables are also saved as CSV, and the figures as PNG, in `notebook_outputs/`.""")
code('''
# ---- Table A: leaderboard on the 20k subsample (selection metric: macro-F1)
ABLATION_ONLY = {"tree_te", "tree_mi", "tree_pca", "svc_raw", "svc_te_eng", "svc_pca"}   # feature-step variants, see Section 2
cand = [n for n in RES if not n.startswith("full_") and n not in ABLATION_ONLY]
rank = sorted(cand, key=lambda n: RES[n]["f1"].mean(), reverse=True)
best = rank[0]
rows = []
for i, n in enumerate(rank, 1):
    p = 1.0 if n == best else corr_ttest(best, n)[1]
    rows.append(dict(Rank=i, Model=RES[n]["label"], MacroF1=f"{RES[n]['f1'].mean():.3f} +- {RES[n]['f1'].std(ddof=1):.3f}",
                     micro_F1=round(RES[n]["acc"].mean(), 3), Rec_grade1=round(RES[n]["rec"][0], 3),
                     p_vs_best=("-" if n == best else f"{p:.3f}"),
                     Verdict=("BEST" if n == best else "tied with best" if p >= 0.05 else "worse")))
tab_A = pd.DataFrame(rows); tab_A.to_csv(OUT / "summary.csv", index=False)
print(f"Table A - all models on the {len(y):,}-row subsample, ranked by macro-F1 ({N_SPLITS}-fold x {N_REPEATS} repeats, identical splits)")
print(tab_A.to_string(index=False))
''')
code('''
# ---- Table B: competition metric (micro-F1) of boosting on all rows vs a published solution
if "full_LGBM" in RES:
    best_micro = max(["full_HistGB", "full_LGBM"], key=lambda n: RES[n]["acc"].mean())
    print("Table B - competition metric (micro-F1)")
    print(tab_comp.to_string(index=False))
else:
    best_micro = None
    print("Table B skipped (all-rows boosting run disabled in FAST mode).")
''')
code('''
# ---- Key findings (numbers taken from the runs above)
tied = [RES[n]["label"] for n in rank[1:] if corr_ttest(best, n)[1] >= 0.05]
sig = lambda p: "significant" if p < 0.05 else "not significant"
d_thr, p_thr = corr_ttest("HistGB_thr", "HistGB")
d_rw, p_rw = corr_ttest("RF_thr", "RF_bal")
d_ord, p_ord = corr_ttest("OrdFH", "RF_bal")
rf_reg = tab_region.set_index("Model").loc["Random forest, class-weighted"]
lc_rf = lc[lc.model == "Random forest, class-weighted"].set_index("n").macro_f1
lines = [
    f"1. Best model on macro-F1: {RES[best]['label']} ({RES[best]['f1'].mean():.3f}). "
    f"Statistically tied with it (p >= 0.05): {', '.join(tied) if tied else 'none'}.",
    f"2. Threshold tuning vs class weighting (RF): {d_rw:+.3f} macro-F1, p = {p_rw:.3f} ({sig(p_rw)}). "
    f"Threshold tuning on boosting: {d_thr:+.3f} macro-F1, p = {p_thr:.4f} ({sig(p_thr)}).",
    f"3. Ordinal Frank-Hall RF vs class-weighted RF: {d_ord:+.3f} macro-F1, p = {p_ord:.3f} ({sig(p_ord)}).",
]
if best_micro:
    lines.append(f"4. Best competition score (micro-F1): {RES[best_micro]['label']} = {RES[best_micro]['acc'].mean():.4f} on all rows "
                 f"(vs {RES['LGBM']['acc'].mean():.4f} on {len(y):,} rows); published solution: 0.7521 (different splits, indicative only).")
lines.append(f"5. Unseen regions: class-weighted RF macro-F1 is {rf_reg.random_F1:.3f} with random folds and {rf_reg.LORO_F1:.3f} "
             f"with leave-one-region-out, so the scores hold for regions already present in the training data.")
if lc_rf.index[-1] > 20000:
    lines.append(f"6. Training-set size: class-weighted RF macro-F1 on the fixed hold-out is {lc_rf.loc[20000]:.3f} with 20,000 rows "
                 f"and {lc_rf.iloc[-1]:.3f} with {lc_rf.index[-1]:,} rows.")
print("KEY FINDINGS")
for l in lines:
    print(l)
(OUT / "key_findings.txt").write_text("\\n".join(lines), encoding="utf-8")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = ROOT / "Earthquake_Damage_PR.ipynb"
nbf.write(nb, out)
print("written", out)
