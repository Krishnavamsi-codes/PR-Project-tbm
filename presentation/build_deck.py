"""Short deck: how the five review comments were addressed. python presentation/build_deck.py"""
import json
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.load(open(ROOT / p))
FB = {p.stem[3:]: json.load(open(p)) for p in (ROOT / "results/fb").glob("fb_*.json")}
RG, SO = J("results/fb/region_cv_20k.json"), J("results/fb/structure_only.json")
RGF = J("results/fb/region_cv_full.json") if (ROOT / "results/fb/region_cv_full.json").exists() else {}
FH, FL = J("results/full/full_HistGB.json"), J("results/full/full_LightGBM.json")
SD = J("report/build/short_data.json")

INK, MUTED, TEAL, CORAL, SAND = RGBColor(0x1B, 0x2A, 0x38), RGBColor(0x5F, 0x6B, 0x76), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0xD9, 0x5D, 0x39), RGBColor(0xF3, 0xF1, 0xEC)
GREY = RGBColor(0xB8, 0xC0, 0xC8)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(6)
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return tb


def title(slide, s, tag):
    text(slide, 0.6, 0.35, 12.1, 0.3, tag.upper(), 12, True, TEAL)
    text(slide, 0.6, 0.7, 12.1, 1.1, s, 30, True, INK)


def bullets(slide, x, y, w, items, size=16, gap=0.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(4.5))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        head, _, rest = it.partition("|")
        r = p.add_run(); r.text = head; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = "Calibri"
        if rest:
            r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(size); r2.font.color.rgb = MUTED; r2.font.name = "Calibri"


def bar_chart(slide, x, y, w, h, cats, series, colors, ymin=None, ymax=None, fmt="0.000", legend=True, horizontal=False):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(12)
    va = ch.value_axis
    if ymin is not None: va.minimum_scale = ymin
    if ymax is not None: va.maximum_scale = ymax
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE6, 0xE9)
    va.tick_labels.font.size = Pt(12); va.tick_labels.font.color.rgb = MUTED; va.format.line.fill.background()
    ch.category_axis.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.color.rgb = INK
    plot = ch.plots[0]; plot.gap_width = 60; plot.overlap = -5 if len(series) > 1 else 0
    plot.has_data_labels = True; dl = plot.data_labels
    dl.number_format = fmt; dl.number_format_is_linked = False; dl.font.size = Pt(11); dl.font.color.rgb = INK; dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for s, c in zip(plot.series, colors):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = c
    return ch


f3 = lambda x: f"{x:.3f}"
# ------------------------------------------------------------- 1 title
s = prs.slides.add_slide(blank)
text(s, 0.8, 2.2, 11.5, 1.6, "How we addressed the review comments", 46, True, INK)
text(s, 0.8, 3.7, 11.5, 0.8, "Earthquake building-damage grading: leave-region-out validation, ordinal models, boosting, threshold tuning", 20, False, MUTED)
text(s, 0.8, 5.6, 11.5, 0.9, ["Sri Harasha Adithya  |  KVNM Krishnavamsi  |  Kommi Vishal Venkat Vaibhav", "Pattern Recognition, Monsoon 2026  |  github.com/Krishnavamsi-codes/PR-Project-tbm"], 14, False, MUTED)

# ------------------------------------------------------------- 2 overview
s = prs.slides.add_slide(blank)
title(s, "All five comments were valid; each now has an experiment and a section in the report", "Overview")
rows = [("1  Leave-region-out CV", "New: GroupKFold + leave-one-region-out", "Macro-F1 falls 0.66 to 0.43-0.45"),
        ("2  Ordinal approach", "New: Frank-Hall and ordinal regression", "No gain over the weighted forest"),
        ("3  Boosting vs competition score", "HistGB, LightGBM; micro-F1 = accuracy", f"Micro-F1 {f3(FL['acc_mean'])} on all rows"),
        ("4  Threshold tuning", "New: out-of-fold probability weights", "Ties class weighting (p = 0.40)"),
        ("5  Page footer", "Report footer now generated by LaTeX", "Reads 'Page X of 9'")]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(2.0), Inches(12.1), Inches(3.9)).table
for j, (w, h) in enumerate(zip([3.9, 4.4, 3.8], ["Comment", "What we did", "Outcome"])):
    tbl.columns[j].width = Inches(w)
    c = tbl.cell(0, j); c.text = h
for i, r in enumerate(rows, 1):
    for j, v in enumerate(r):
        tbl.cell(i, j).text = v
for i in range(len(rows) + 1):
    for j in range(3):
        c = tbl.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (SAND if i % 2 == 0 else RGBColor(255, 255, 255))
        c.margin_left = Inches(0.12); c.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in c.text_frame.paragraphs:
            for r_ in p.runs:
                r_.font.size = Pt(16); r_.font.name = "Calibri"; r_.font.bold = (i == 0 or j == 0); r_.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else INK
text(s, 0.6, 6.25, 12.1, 0.6, "Also delivered: IEEE single-column report (9 pages), standalone notebook that runs without input, this deck.", 16, False, MUTED)

# ------------------------------------------------------------- 3 region CV
s = prs.slides.add_slide(blank)
title(s, "Unseen regions break the models: macro-F1 drops from about 0.66 to 0.43-0.45", "Comment 1  |  leave-region-out CV, grouped by geo_level_1")
names = ["Random forest, balanced, TE+eng", "Linear SVM, balanced, TE+eng", "HistGradientBoosting, TE+eng", "Decision tree, TE+eng"]
lab = ["Balanced RF", "Linear SVM", "HistGB", "Tree (TE+eng)"]
bar_chart(s, 0.5, 1.9, 7.6, 4.9, lab + ["RF, no geography"],
          [("Random 5-fold", [RG[n]["random"]["macro_f1"] for n in names] + [SO["random"]["macro_f1"]]),
           ("5 region folds", [RG[n]["region5"]["macro_f1"] for n in names] + [SO["region5"]["macro_f1"]]),
           ("Leave-one-region-out", [RG[n]["loro"]["macro_f1"] for n in names] + [SO["loro"]["macro_f1"]])],
          [GREY, TEAL, CORAL], ymin=0.3, ymax=0.75, fmt="0.00")
bullets(s, 8.5, 2.0, 4.3, [
    "Why it matters|  ids are nested, so held-out regions are unseen at all three geographic levels.",
    "Surprise|  a forest that never sees geography (0.48) beats every model trained with the encoding (0.39-0.43).",
    "Reading|  random-CV scores describe inference inside surveyed regions, not a new district."], 15)

# ------------------------------------------------------------- 4 ordinal
s = prs.slides.add_slide(blank)
title(s, "Ordinal models do not beat the class-weighted random forest", "Comment 2  |  ordered damage grades")
cats = ["RF, class-weighted", "Ordinal FH, weighted", "Ordinal FH, unweighted", "Ordinal regression", "RF, plain"]
keys = ["RF_bal", "OrdFH", "OrdFH_plain", "OrdReg", "RF"]
bar_chart(s, 0.5, 1.9, 7.6, 4.9, cats, [("Macro-F1 (20k, 15 runs)", [FB[k]["f1_mean"] for k in keys])], [TEAL], ymin=0.6, ymax=0.68, fmt="0.000", legend=False)
bullets(s, 8.5, 2.0, 4.3, [
    "Frank-Hall|  two forests for P(y>1) and P(y>2); weighted version ties the baseline (+0.001, p = 0.69).",
    "Regression + cut-points|  tuned on out-of-bag predictions; slightly lower (-0.005).",
    "Why|  1-vs-3 errors are already only 0.3-0.6 %, so ordering leaves little to fix."], 15)

# ------------------------------------------------------------- 5 boosting
s = prs.slides.add_slide(blank)
title(s, "Boosting is the most accurate family and lands in the range of public competition scores", "Comment 3  |  gradient boosting and micro-F1")
cats = ["HistGB", "LightGBM", "RF, class-weighted"]
full_rf = SD["full"]["RF_bal"]
bar_chart(s, 0.5, 1.9, 7.6, 4.9, cats, [("Micro-F1 = accuracy", [FH["acc_mean"], FL["acc_mean"], full_rf["acc"]]), ("Macro-F1", [FH["f1_mean"], FL["f1_mean"], full_rf["f1"]])], [CORAL, TEAL], ymin=0.6, ymax=0.78, fmt="0.000")
bullets(s, 8.5, 2.0, 4.3, [
    "Metric|  the competition scores micro-F1, which equals accuracy for one label per building.",
    f"All rows, 5-fold CV|  LightGBM {f3(FL['acc_mean'])}, HistGB {f3(FH['acc_mean'])}; strong public solutions report about 0.75 (informal, different splits).",
    "Trade-off|  the weighted forest gives up 0.3 points of micro-F1 for 1.4 points of macro-F1."], 15)

# ------------------------------------------------------------- 6 thresholds
s = prs.slides.add_slide(blank)
title(s, "Threshold tuning is as good as class weighting, and the better fix for boosting", "Comment 4  |  probability thresholds that maximise macro-F1")
cats = ["RF plain", "RF weighted", "RF + thresholds", "HistGB plain", "HistGB + thresholds"]
keys = ["RF", "RF_bal", "RF_thr", "HistGB", "HistGB_thr"]
bar_chart(s, 0.5, 1.9, 7.6, 4.9, cats, [("Macro-F1 (20k, 15 runs)", [FB[k]["f1_mean"] for k in keys])], [TEAL], ymin=0.6, ymax=0.68, fmt="0.000", legend=False)
bullets(s, 8.5, 2.0, 4.3, [
    "Method|  class weights chosen on out-of-fold training probabilities; no test data used.",
    "Forest|  thresholds +0.020 over plain (p < 0.001); equal to weighting (+0.002, p = 0.40).",
    "Boosting|  +0.019 (p = 0.002), tying the weighted forest at lower cost."], 15)

# ------------------------------------------------------------- 7 deliverables
s = prs.slides.add_slide(blank)
title(s, "Format, code and footer requirements are met", "Comment 5 and deliverables")
bullets(s, 0.6, 2.0, 5.8, [
    "Report|  IEEEtran, A4, single column, 9 pages, numbered figures and tables.",
    "Footer|  the old Word footer had a stale page total of 2; the IEEE report is built in LaTeX and every page reads Page X of 9.",
    "Code|  Earthquake_Damage_PR.ipynb runs top to bottom with no prompts; data found automatically in ./data."], 16)
bullets(s, 6.9, 2.0, 5.8, [
    "Reproducible|  fixed seed 42, identical folds for every method, all learned steps fitted on training folds only.",
    "Runtime|  about 17 minutes on 16 cores; setting FAST = True gives a 3-minute smoke test.",
    "Repository|  scripts for every new experiment under code/, results cached under results/fb."], 16)

# ------------------------------------------------------------- 8 takeaways
s = prs.slides.add_slide(blank)
title(s, "What the review changed in our conclusions", "Take-aways")
bullets(s, 0.6, 2.0, 12.0, [
    "Model choice|  class-weighted forest for macro-F1, boosting for micro-F1; threshold tuning is a cheap way to reach the same macro-F1.",
    "Ordinal structure|  no measurable benefit here; reported as a negative result.",
    "Main caveat|  the headline scores hold inside surveyed regions only. For a new district a geography-free model, or encodings recalibrated on a few local buildings, is safer (second idea untested).",
    "Next|  geography-robust training, for example masking the encoding at random during training."], 18)

out = ROOT / "presentation" / "Feedback_Response.pptx"
prs.save(out)
print("saved", out)
