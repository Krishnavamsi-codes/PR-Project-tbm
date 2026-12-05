"""Reference for the leave-region-out result: models that never see any geography (geo ids dropped),
ordinary stratified 5-fold on the 20k subsample, pooled out-of-fold predictions -> results/fb/structure_only.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import Engineer, get_subsample
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
X, y = get_subsample()
drop = FunctionTransformer(lambda d: d.drop(columns=common.GEO))
pipe = Pipeline([("eng", Engineer()), ("drop", drop), ("cols", ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), make_column_selector(dtype_include=object)),
    ("num", StandardScaler(), make_column_selector(dtype_exclude=object))])),
    ("clf", RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1, class_weight="balanced_subsample"))])
def pooled(sp):
    out = Parallel(n_jobs=min(16, len(sp)))(delayed(lambda tr, te: (te, clone(pipe).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])))(tr, te) for tr, te in sp)
    p = np.zeros(len(y), int)
    for te, pr in out: p[te] = pr
    return dict(acc=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average="macro")))
g = X.geo_level_1_id.values
r = dict(random=pooled(list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))),
         region5=pooled(list(GroupKFold(5).split(X, y, g))), loro=pooled(list(LeaveOneGroupOut().split(X, y, g))))
json.dump(r, open(common.RES / "fb" / "structure_only.json", "w")); print(r)
