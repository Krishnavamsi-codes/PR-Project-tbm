"""Figures for the IEEE report (one consistent style). Reads results/, writes report/ieee/figs/."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})
for src, dst in [("figures/eda_overview.png", "eda.png"), ("report/build/fig_bars.png", "bars.png"), ("report/build/fig_ablation.png", "ablation.png"),
                 ("figures/scale_distributions.png", "dist.png"),
                 ("report/build/fig_scale_cmp.png", "cmp.png"), ("figures/error_study.png", "err.png")]:
    shutil.copy(ROOT / src, OUT / dst)
import lc_figure  # learning curve drawn from the notebook's results (notebook_outputs/learning_curve.csv)
lc_figure.draw(OUT / "lc.png")

R = json.load(open(ROOT / "results/fb/region_cv_20k.json"))
SO = json.load(open(ROOT / "results/fb/structure_only.json"))
names = list(R)
short = {"Decision tree, raw ids": "Tree (raw ids)", "Decision tree, TE+eng": "Tree (TE+eng)", "Logistic regression, TE+eng": "Log. reg.",
         "Linear SVM, balanced, TE+eng": "Linear SVM bal.", "Random forest, balanced, TE+eng": "RF bal.", "HistGradientBoosting, TE+eng": "HistGB"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(names)); w = .27
for k, (key, lab, col) in enumerate([("random", "random 5-fold", "#4C72B0"), ("region5", "leave-region-out, 5 folds", "#DD8452"), ("loro", "leave-one-region-out (31)", "#C44E52")]):
    ax[0].bar(x + (k - 1) * w, [R[n][key]["macro_f1"] for n in names], w, label=lab, color=col)
ax[0].axhline(SO["loro"]["macro_f1"], color="k", ls="--", lw=.9, label="geography-free RF (LORO 0.480)")
ax[0].set_xticks(x); ax[0].set_xticklabels([short[n] for n in names], rotation=25, ha="right"); ax[0].set_ylabel("pooled macro-F1"); ax[0].set_ylim(.25, .72)
ax[0].legend(fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.2)
pr = R["Random forest, balanced, TE+eng"]["per_region"]
ax[1].scatter([r["grade3"] for r in pr], [r["acc"] for r in pr], s=[max(6, r["n"] / 22) for r in pr], alpha=.7, color="#4C72B0", edgecolor="w", lw=.4)
ax[1].set_xlabel("true grade-3 share of the held-out region"); ax[1].set_ylabel("accuracy on the held-out region")
ax[1].set_title("Balanced RF, one point per held-out region", fontsize=7.5)
plt.tight_layout(); plt.savefig(OUT / "region.png", dpi=200); plt.close()
print("figures written")
