"""Learning-curve figure for the report (figs/lc.png), drawn from the notebook's own results
(notebook_outputs/learning_curve.csv) so that report and notebook show the same numbers.
    python report/ieee/lc_figure.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STYLE = [("Decision tree (TE+eng)", "Decision tree (TE+eng)", "#7f7f7f"),
         ("Random forest, class-weighted", "Random forest, balanced", "#2a78b0"),
         ("Linear SVM, class-weighted", "Linear SVM, balanced", "#d35f00")]


def draw(out=Path(__file__).resolve().parent / "figs" / "lc.png"):
    lc = pd.read_csv(ROOT / "notebook_outputs" / "learning_curve.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    for model, label, col in STYLE:
        d = lc[lc.model == model].sort_values("n")
        ax[0].plot(d.n, d.macro_f1, "o-", color=col, label=label)
        ax[1].plot(d.n, d.rec1, "o-", color=col, label=label)
    for a, title in zip(ax, ["Macro-F1 on fixed 20 % hold-out", "Grade-1 recall"]):
        a.set_xscale("log")
        a.axvline(20000, color="k", ls=":", lw=.8)
        a.set_xlabel("training rows")
        a.set_title(title)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    draw()
