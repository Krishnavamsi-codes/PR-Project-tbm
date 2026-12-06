"""Generates report/ieee/report.tex (IEEEtran, single column, A4) from the result files, then compile with
pdflatex (twice).   python report/ieee/make_report.py && cd report/ieee && pdflatex report.tex"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
J = lambda p: json.load(open(ROOT / p))
SD = J("report/build/short_data.json")
R20, FU = SD["r20"], SD["full"]
SC, IM, ES, CMP = J("results/scale_study.json"), J("results/importance.json"), J("results/error_study.json"), J("report/build/scale_cmp.json")
FB = {p.stem[3:]: json.load(open(p)) for p in (ROOT / "results/fb").glob("fb_*.json")}
RG, RGF, SO = J("results/fb/region_cv_20k.json"), J("results/fb/region_cv_full.json"), J("results/fb/structure_only.json")
FH, FL = J("results/full/full_HistGB.json"), J("results/full/full_LightGBM.json")
thr_full = ROOT / "results/fb/full_HistGB_thr.json"
FHT = json.load(open(thr_full)) if thr_full.exists() else None
ge = SC["dist"]["geo"]

f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
pc = lambda x, d=1: f"{100 * x:.{d}f}\\%"
sg = lambda x: f"{x:+.3f}".replace("-", "$-$")
pv = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
pm = lambda m, s: f"{m:.3f}$\\pm${s:.3f}"


def ctest(a, b, key="macro_f1"):
    d = np.array(FB[a][key] if a in FB else a) - np.array(FB[b][key] if b in FB else b)
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + 0.25) * d.var(ddof=1))
    return d.mean(), 2 * stats.t.sf(abs(t), k - 1)


def ordstats(r):
    cm = np.array(r["cm"]); i, j = np.indices((3, 3))
    return (np.abs(i - j) * cm).sum() / cm.sum(), (cm[0, 2] + cm[2, 0]) / cm.sum()


def table(caption, label, colspec, header, rows, note=None, size="\\footnotesize"):
    s = [f"\\begin{{table}}[!t]\\caption{{{caption}}}\\label{{{label}}}\\centering{size}", f"\\begin{{tabular}}{{{colspec}}}\\toprule", " & ".join(header) + " \\\\ \\midrule"]
    s += [" & ".join(r) + " \\\\" for r in rows]
    s += ["\\bottomrule\\end{tabular}"]
    if note:
        s.append(f"\\par\\vspace{{2pt}}{{\\scriptsize {note}}}")
    s.append("\\end{table}")
    return "\n".join(s)


def fig(file, caption, label, width="0.95\\linewidth"):
    return f"\\begin{{figure}}[!t]\\centering\\includegraphics[width={width}]{{figs/{file}}}\\caption{{{caption}}}\\label{{{label}}}\\end{{figure}}"


P = {}
# ---------------------------------------------------------------- Table I subsample vs full
num = {r["feature"]: r for r in SC["dist"]["numeric"]}
maxks = max(r["ks"] for r in num.values())
cat_gap = max(SC["dist"]["cat_maxdiff"].values())
g3 = ge["geo_level_3_id"]
P["T_dist"] = table("Subsample versus all rows (KS: two-sample Kolmogorov--Smirnov statistic).", "tab:dist", "lccc", ["Quantity", "All 260,601", "20k subsample", "KS / gap"], [
    ["Grade 1 / 2 / 3 share", " / ".join(f"{100 * v:.1f}" for v in SC["dist"]["class_full"]) + "\\%", " / ".join(f"{100 * v:.1f}" for v in SC["dist"]["class_sub"]) + "\\%", "0.000"],
    ["Numeric attributes (5), largest KS", "--", "--", f"{maxks:.4f}"],
    ["Categorical (8), largest level-share gap", "--", "--", pc(cat_gap, 2)],
    ["Level-1 regions; grade-3 share correlation", "31", "31", f"$r$={ge['l1_grade3_corr']:.3f}"],
    ["Level-2 regions present (median size)", f"{ge['geo_level_2_id']['n_full']:,} ({ge['geo_level_2_id']['median_full']:.0f})", f"{ge['geo_level_2_id']['n_sub']:,} ({ge['geo_level_2_id']['median_sub']:.0f})", "--"],
    ["Level-3 regions present (median size)", f"{g3['n_full']:,} ({g3['median_full']:.0f})", f"{g3['n_sub']:,} ({g3['median_sub']:.0f})", "--"],
    ["Buildings in level-3 regions with $\\leq$5 buildings", pc(g3["rows_in_regions_le5_full"]), pc(g3["rows_in_regions_le5_sub"]), "--"],
    ["Test rows whose level-3 region is unseen (80/20)", pc(ge["unseen_l3_test_share_full"]), pc(ge["unseen_l3_test_share_sub"]), "--"],
], note=None)

# ---------------------------------------------------------------- Table II families
fam = [("Decision tree, raw ids", "t1_DecisionTree"), ("Decision tree, TE+eng", "t4_Tree"), ("Random forest", "t4_RF"), ("Random forest, class-weighted", "t4_RF_bal"),
       ("Logistic regression", "t4_LogReg"), ("Logistic regression, class-weighted", "t4_LogReg_bal"), ("Linear SVM, class-weighted", "t4_LinSVC_bal"),
       ("SVM-RBF, class-weighted", "t4_SVM_rbf_bal"), ("MLP 128-64 (reference only)", "t4_MLP_128_64")]
rows = [[l, pm(R20[k]["acc"], R20[k]["acc_std"]), pm(R20[k]["f1"], R20[k]["f1_std"]), f2(R20[k]["rec"][0]), f"{R20[k]['sec']:.0f}"] for l, k in fam]
for lab, key in [("HistGradientBoosting", "HistGB"), ("LightGBM", "LGBM"), ("LightGBM, class-weighted", "LGBM_bal")]:
    r = FB[key]
    rows.append([lab, pm(r["acc_mean"], r["acc_std"]), pm(r["f1_mean"], r["f1_std"]), f2(r["rec"][0]), f"{r['seconds']:.0f}"])
P["T_fam"] = table("Model families on the 20k subsample (TE+eng features; 15 runs; Rec1: recall of grade 1; s: wall-clock seconds for the 15 runs, indicative only because jobs ran at different machine loads).", "tab:fam", "lcccr",
                   ["Model", "Accuracy (= micro-F1)", "Macro-F1", "Rec1", "s"], rows)

# ---------------------------------------------------------------- Table III ablation
ab = [("raw ids", "t1_", "t1_DecisionTree", "t1_SVM-RBF"), ("+ target encoding (TE)", None, "t2_te_DecisionTree", "t2_te_SVM-RBF"),
      ("+ TE + engineered", None, "t2_te_eng_DecisionTree", "t2_te_eng_SVM-RBF"), ("+ MI top-20", None, "t2_te_eng_mi_DecisionTree", "t2_te_eng_mi_SVM-RBF"),
      ("+ Fisher top-20", None, "t2_te_eng_fis_DecisionTree", "t2_te_eng_fis_SVM-RBF"), ("+ PCA 95\\%", None, "t2_te_eng_pca_DecisionTree", "t2_te_eng_pca_SVM-RBF")]
P["T_abl"] = table("Feature-extraction ablation, macro-F1 (20k, 15 runs; steps after TE+eng are added on top of it).", "tab:abl", "lcc", ["Feature set", "Decision tree", "SVM-RBF"],
                   [[l, pm(R20[t]["f1"], R20[t]["f1_std"]), pm(R20[s]["f1"], R20[s]["f1_std"])] for l, _, t, s in ab])

# ---------------------------------------------------------------- Table IV decision rules
def rowd(lab, key):
    r = FB[key]; mae, far = ordstats(r)
    return [lab, f3(r["acc_mean"]), pm(r["f1_mean"], r["f1_std"]), f2(r["rec"][0]), f3(mae), f"{100 * far:.2f}"]
dr = [rowd("RF, no correction", "RF"), rowd("RF, class-weighted", "RF_bal"), rowd("RF + threshold tuning", "RF_thr"), rowd("Class-weighted RF + threshold tuning", "RF_bal_thr"),
      rowd("Ordinal Frank--Hall RF, unweighted", "OrdFH_plain"), rowd("Ordinal Frank--Hall RF, class-weighted", "OrdFH"), rowd("Ordinal regression RF + tuned cut-points", "OrdReg"),
      rowd("HistGB, no correction", "HistGB"), rowd("HistGB + threshold tuning", "HistGB_thr"), rowd("LightGBM, class-weighted", "LGBM_bal")]
P["T_rule"] = table("Decision-rule alternatives on the 20k subsample (15 runs). MAE: mean absolute grade error; 1$\\leftrightarrow$3: share of buildings confused between grades 1 and 3 (\\%).", "tab:rule", "lccccc",
                    ["Model", "Acc.", "Macro-F1", "Rec1", "MAE", "1$\\leftrightarrow$3"], dr)
t_thr_rf, t_thr_rfw, t_thr_hgb = ctest("RF_thr", "RF"), ctest("RF_thr", "RF_bal"), ctest("HistGB_thr", "HistGB")
t_thr_hgb_rf = ctest("HistGB_thr", "RF_bal")
t_o1, t_o2, t_o3 = ctest("OrdFH", "RF_bal"), ctest("OrdFH_plain", "RF"), ctest("OrdReg", "RF_bal")
t_rfw_rf = ctest("RF_bal", "RF")
t_rfbt = ctest("RF_bal_thr", "RF_bal")
t_lg = ctest("LGBM_bal", "LGBM")
mae = {k: ordstats(FB[k]) for k in ["RF", "RF_bal", "OrdFH", "OrdFH_plain", "OrdReg"]}

# ---------------------------------------------------------------- Table V region CV
order = list(RG)
rows = []
for n in order:
    r = RG[n]
    rows.append([n, f3(r["random"]["macro_f1"]), f3(r["region5"]["macro_f1"]), pm(r["region5"]["fold_f1_mean"], r["region5"]["fold_f1_std"]),
                 f3(r["loro"]["macro_f1"]), f3(r["loro"]["acc"]), f2(r["loro"]["rec"][0])])
rows.append(["RF without any geography (reference)", f3(SO["random"]["macro_f1"]), f3(SO["region5"]["macro_f1"]), "--", f3(SO["loro"]["macro_f1"]), f3(SO["loro"]["acc"]), "--"])
P["T_reg"] = table("Leave-region-out CV on the 20k subsample, pooled out-of-fold macro-F1 (``random'': ordinary stratified 5-fold on the same rows; ``region-5'': 5 group folds of about six regions; fold mean$\\pm$std of the region-5 folds; LORO: 31 folds).", "tab:reg", "lccccc c",
                   ["Model", "Random", "Region-5", "Region-5 fold", "LORO F1", "LORO acc.", "LORO Rec1"], rows, size="\\scriptsize")
rf_reg = RG["Random forest, balanced, TE+eng"]
pr = rf_reg["per_region"]
from scipy.stats import spearmanr
sp_acc = spearmanr([r["grade3"] for r in pr], [r["acc"] for r in pr])
acc_min, acc_max = min(r["acc"] for r in pr), max(r["acc"] for r in pr)
full_reg_rows = []
for n, r in RGF.items():
    full_reg_rows.append([n, f3(r["random"]["macro_f1"]), f3(r["region5"]["macro_f1"]), f3(r["region5"]["acc"]), f2(r["region5"]["rec"][0])])
P["T_regfull"] = table("Leave-region-out (5 group folds) versus random 5-fold on all 260,601 rows, pooled.", "tab:regfull", "lcccc", ["Model", "Random F1", "Region-5 F1", "Region-5 acc.", "Region-5 Rec1"], full_reg_rows)


# ---------------------------------------------------------------- Table VI full data
fr = []
for lab, key in [("Random forest, class-weighted", "RF_bal"), ("Linear SVM, class-weighted", "LinSVC_bal"), ("MLP 128-64 (reference)", "MLP_128_64"), ("Logistic regression", "LogReg"),
                 ("Decision tree, TE+eng", "t2_te_eng_DecisionTree"), ("Decision tree, raw ids", "t1_DecisionTree")]:
    v = FU[key]; fr.append([lab, pm(v["acc"], v["acc_std"]), pm(v["f1"], v["f1_std"]), f3(v["f1_20k"]), sg(v["f1"] - v["f1_20k"]), f2(v["rec"][0])])
for lab, d, k20 in [("HistGradientBoosting", FH, FB["HistGB"]), ("LightGBM", FL, FB["LGBM"])]:
    fr.append([lab, pm(d["acc_mean"], d["acc_std"]), pm(d["f1_mean"], d["f1_std"]), f3(k20["f1_mean"]), sg(d["f1_mean"] - k20["f1_mean"]), f2(d["rec"][0])])
if FHT:
    fr.append(["HistGB + threshold tuning", pm(FHT["acc_mean"], FHT["acc_std"]), pm(FHT["f1_mean"], FHT["f1_std"]), f3(FB["HistGB_thr"]["f1_mean"]), sg(FHT["f1_mean"] - FB["HistGB_thr"]["f1_mean"]), f2(FHT["rec"][0])])
P["T_full"] = table("All 260,601 rows (5-fold CV, 5 runs) versus the 20k subsample (macro-F1 gain = all rows $-$ 20k).", "tab:full", "lccccc",
                    ["Model", "Accuracy (= micro-F1)", "Macro-F1", "MF1 20k", "Gain", "Rec1"], fr)

# ---------------------------------------------------------------- learning curve table
# taken from the notebook's own run (Section 8), so report and notebook show the same learning curve
import pandas as pd
_LC = pd.read_csv(ROOT / "notebook_outputs/learning_curve.csv")
_ALIAS = {"Linear SVM, balanced": "Linear SVM, class-weighted", "Random forest, balanced": "Random forest, class-weighted"}
def cv(m, n):
    r = _LC[(_LC.model == _ALIAS.get(m, m)) & (_LC.n == n)].iloc[0]
    return {"f1": float(r.macro_f1), "rec1": float(r.rec1), "acc": float(r.acc)}
sizes = [2000, 5000, 20000, 50000, 208480]
LM = ["Decision tree (TE+eng)", "Linear SVM, balanced", "Random forest, balanced"]
P["T_lc"] = table("Macro-F1 on a fixed 20\\% hold-out versus training size (grade-1 recall in brackets).", "tab:lc", "rccc", ["Training rows"] + ["Tree (TE+eng)", "Linear SVM bal.", "RF bal."],
                  [[f"{n:,}"] + [f"{cv(m, n)['f1']:.3f} ({cv(m, n)['rec1']:.2f})" for m in LM] for n in sizes])


# ---------------------------------------------------------------- significance and tuning tables
sigrows = []
for s_ in SD["sig20"]:
    sigrows.append([s_["label"].replace("%",'\\%'), "20k", sg(s_["diff"]), pv(s_["p_corr"])])
for lab, a, b in [("Threshold tuning RF vs plain RF", "RF_thr", "RF"), ("Threshold tuning RF vs class-weighted RF", "RF_thr", "RF_bal"), ("Threshold tuning HistGB vs plain HistGB", "HistGB_thr", "HistGB"),
                  ("Ordinal Frank--Hall (weighted) vs class-weighted RF", "OrdFH", "RF_bal"), ("Ordinal regression vs class-weighted RF", "OrdReg", "RF_bal")]:
    d_, p_ = ctest(a, b); sigrows.append([lab, "20k", sg(d_), pv(p_)])
for s_ in SD["sigfull"]:
    sigrows.append([s_["label"].replace("%",'\\%'), "all rows", sg(s_["diff"]), pv(s_["p_corr"])])
P["T_sig"] = table("Selected paired comparisons of macro-F1 (Nadeau--Bengio corrected $p$; first method minus second).", "tab:sig", "lccc", ["Comparison", "Data", "Mean diff.", "Corrected $p$"], sigrows)
P["T_tune"] = table("Nested-CV tuning (20k, 15 outer runs): macro-F1 before and after tuning.", "tab:tune", "lcccc", ["Model", "Untuned", "Tuned", "Gain", "Corrected $p$"],
                    [[t["Model"], f3(t["Untuned_F1"]), f3(t["Tuned_F1"]), sg(t["Gain"]), pv(t["p_corrected"])] for t in sorted(SD["tuned"], key=lambda t: -t["Gain"])])

# ---------------------------------------------------------------- numbers used in text
S = {s["label"]: s for s in SD["sig20"]}
V = dict(
    rfbal=f3(R20["t4_RF_bal"]["f1"]), rfbal_s=f3(R20["t4_RF_bal"]["f1_std"]), rfbal_acc=f3(R20["t4_RF_bal"]["acc"]), tree=f3(R20["t1_DecisionTree"]["f1"]),
    dd=sg(S["Balanced random forest vs raw decision tree"]["diff"]), te_svm=sg(S["Target encoding: SVM-RBF on TE vs raw"]["diff"]), te_mlp=sg(S["Feature extraction: MLP on TE+eng vs raw"]["diff"]),
    te_tree=sg(S["Target encoding: tree on TE vs raw"]["diff"]), pca=sg(S["PCA 95 % vs none (SVM-RBF)"]["diff"]),
    full_rf=f3(FU["RF_bal"]["f1"]), full_rf_acc=f3(FU["RF_bal"]["acc"]), full_lgb_acc=f3(FL["acc_mean"]), full_hgb_acc=f3(FH["acc_mean"]),
    full_lgb_f1=f3(FL["f1_mean"]), full_hgb_f1=f3(FH["f1_mean"]),
    rf_rand=f3(rf_reg["random"]["macro_f1"]), rf_r5=f3(rf_reg["region5"]["macro_f1"]), rf_loro=f3(rf_reg["loro"]["macro_f1"]),
    so_rand=f3(SO["random"]["macro_f1"]), so_loro=f3(SO["loro"]["macro_f1"]), so_r5=f3(SO["region5"]["macro_f1"]),
    thr_rf=sg(t_thr_rf[0]), thr_rf_p=pv(t_thr_rf[1]), thr_rfw=sg(t_thr_rfw[0]), thr_rfw_p=pv(t_thr_rfw[1]), thr_hgb=sg(t_thr_hgb[0]), thr_hgb_p=pv(t_thr_hgb[1]),
    thr_hgb_rf=sg(t_thr_hgb_rf[0]), thr_hgb_rf_p=pv(t_thr_hgb_rf[1]), rfw_rf=sg(t_rfw_rf[0]), rfw_rf_p=pv(t_rfw_rf[1]), rfbt=sg(t_rfbt[0]), rfbt_p=pv(t_rfbt[1]),
    o1=sg(t_o1[0]), o1_p=pv(t_o1[1]), o2=sg(t_o2[0]), o2_p=pv(t_o2[1]), o3=sg(t_o3[0]), o3_p=pv(t_o3[1]), lg=sg(t_lg[0]), lg_p=pv(t_lg[1]),
    mae_rf=f3(mae["RF"][0]), mae_rfw=f3(mae["RF_bal"][0]), mae_fh=f3(mae["OrdFH"][0]), mae_fhp=f3(mae["OrdFH_plain"][0]), mae_or=f3(mae["OrdReg"][0]),
    far_rf=f"{100 * mae['RF'][1]:.2f}", far_rfw=f"{100 * mae['RF_bal'][1]:.2f}", far_fh=f"{100 * mae['OrdFH'][1]:.2f}", far_fhp=f"{100 * mae['OrdFH_plain'][1]:.2f}",
    sp=f"{sp_acc.correlation:.2f}".replace("-", "$-$"), acc_min=pc(acc_min, 0), acc_max=pc(acc_max, 0),
    unseen_sub=pc(ge["unseen_l3_test_share_sub"]), unseen_full=pc(ge["unseen_l3_test_share_full"]), med_sub=f"{g3['median_sub']:.0f}", med_full=f"{g3['median_full']:.0f}",
    le5_sub=pc(g3["rows_in_regions_le5_sub"], 0), le5_full=pc(g3["rows_in_regions_le5_full"], 0),
    ks=f"{maxks:.4f}", catgap=pc(cat_gap, 2), l1corr=f"{ge['l1_grade3_corr']:.3f}",
    lc_rf=sg(cv("Random forest, balanced", 208480)["f1"] - cv("Random forest, balanced", 20000)["f1"]),
    lc_rf_last=sg(cv("Random forest, balanced", 208480)["f1"] - cv("Random forest, balanced", 100000)["f1"]),
    lc_gap20=sg(cv("Random forest, balanced", 20000)["f1"] - cv("Linear SVM, balanced", 20000)["f1"]),
    lc_gap208=sg(cv("Random forest, balanced", 208480)["f1"] - cv("Linear SVM, balanced", 208480)["f1"]),
    lc_rf208=f3(cv("Random forest, balanced", 208480)["f1"]), lc_svm208=f3(cv("Linear SVM, balanced", 208480)["f1"]),
    te_share20=pc(IM["20k"]["groups"]["target-encoded geography"], 0), te_sharefull=pc(IM["full"]["groups"]["target-encoded geography"], 0),
    es_acc20=f3(ES["20k"]["acc"]), es_accf=f3(ES["full"]["acc"]), big_gain=sg(ES["big_gain_median"]), small_gain=sg(ES["small_gain_median"]),
    reg_imp=ES["regions_improved_acc"], nreg=ES["n_regions"], nbig=ES["big_regions"], nsmall=ES["small_regions"],
    hgb_thr_full=(f3(FHT["f1_mean"]) if FHT else "n/a"),
)
V["thr_full_text"] = (f"On all rows, threshold-tuned HistGradientBoosting reaches macro-F1 {f3(FHT['f1_mean'])} and micro-F1 {f3(FHT['acc_mean'])} (Table~\\ref{{tab:full}}), against {f3(FU['RF_bal']['f1'])} / {f3(FU['RF_bal']['acc'])} for the class-weighted forest."
                      if FHT else "")
V["gain_tree"] = sg(next(c for c in CMP if c["label"] == "Decision tree (TE+eng)")["f1_full"] - next(c for c in CMP if c["label"] == "Decision tree (TE+eng)")["f1_20"])
V["gain_rf"] = sg(next(c for c in CMP if c["label"] == "Random forest balanced")["f1_full"] - next(c for c in CMP if c["label"] == "Random forest balanced")["f1_20"])
V["gain_lr"] = sg(next(c for c in CMP if c["label"] == "Logistic regression")["f1_full"] - next(c for c in CMP if c["label"] == "Logistic regression")["f1_20"])

tpl = (Path(__file__).parent / "template.tex").read_text(encoding="utf-8")
figs = dict(F_eda=fig("eda.png", "Class shares (left), log(1+age) by damage grade (middle) and share of grade-3 buildings per \\texttt{geo\\_level\\_1} region (right).", "fig:eda", "0.8\\linewidth"),
            F_dist=fig("dist.png", "20k subsample (orange) versus all rows (blue): class shares, building age, footprint area, and buildings per level-3 region (density scale).", "fig:dist"),
            F_abl=fig("ablation.png", "Macro-F1 as feature steps are added (mean $\\pm$ std over 15 runs).", "fig:abl", "0.78\\linewidth"),
            F_reg=fig("region.png", "Leave-region-out CV on the 20k subsample. Left: pooled macro-F1 under three protocols; the dashed line is a forest that never sees geography. Right: accuracy of the balanced forest on each held-out region against its grade-3 share (point size: region size).", "fig:reg"),
            F_cmp=fig("cmp.png", "Left: macro-F1 on the 20k subsample and on all rows (gain printed above the second bar). Right: per-class recall (dashed: 20k, solid: all rows).", "fig:cmp"),
            F_lc=fig("lc.png", "Learning curves on a fixed hold-out: macro-F1 (left) and grade-1 recall (right) against training-set size (dotted line: 20k).", "fig:lc", "0.78\\linewidth"),
            F_bars=fig("bars.png", "Macro-F1 (mean $\pm$ std over 15 runs) of the main models on the 20k subsample.", "fig:bars", "0.8\linewidth"),
            F_err=fig("err.png", "Balanced forest trained on 20k versus 208k rows, tested on the same hold-out: confusion matrices and accuracy gain per level-1 region.", "fig:err"))
allv = {**P, **figs}


def sub(m):
    k = m.group(1)
    if k in allv:
        return allv[k]
    if k in V:
        return str(V[k])
    raise KeyError(k)


out = re.sub(r"@@(\w+)@@", sub, tpl)
out = out.replace("$p$=$<$0.001", "$p<0.001$").replace(chr(13) + "ef{", chr(92) + "ref{")
(Path(__file__).parent / "report.tex").write_text(out, encoding="utf-8")
print("report.tex written;", len(out.split()), "words")
