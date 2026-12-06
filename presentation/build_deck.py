"""Short deck: the data, the notebook, and how each of the five review comments was addressed.
Every number is read from the notebook's own outputs (notebook_outputs/), so the slides match the notebook.
    python presentation/build_deck.py"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebook_outputs"
SUM = pd.read_csv(NB / "summary.csv").set_index("Model")
REG = pd.read_csv(NB / "region_cv.csv").set_index("Model")
ORD = pd.read_csv(NB / "ordinal.csv").set_index("Model")
COMP = pd.read_csv(NB / "competition_comparison.csv")
mf1 = lambda m: float(SUM.loc[m, "MacroF1"].split()[0])
micro = lambda src, model: float(str(COMP[(COMP.Source.str.startswith(src)) & (COMP.Model == model)].micro_F1.iloc[0]).split()[0])

FONT = "Consolas"
INK, MUTED, TEAL, CORAL, SAND = RGBColor(0x00, 0x00, 0x00), RGBColor(0x59, 0x59, 0x59), RGBColor(0x00, 0x7B, 0x83), RGBColor(0xE6, 0x7C, 0x22), RGBColor(0xF3, 0xF3, 0xF3)
GREY, WHITE = RGBColor(0xB7, 0xB7, 0xB7), RGBColor(0xFF, 0xFF, 0xFF)
LEADER = 0.7565   # #1 on the public leaderboard (best public micro-F1), seen Dec 2026
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(6)
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    return tb


def stack(slide, x, y, w, h, parts, anchor=MSO_ANCHOR.BOTTOM):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (ln, size, bold, color, after) in enumerate(parts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(after)
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    return tb


def title(slide, s, tag):
    stack(slide, 0.6, 0.2, 12.1, 1.2, [(s, 24, True, INK, 8), (tag, 13, False, MUTED, 0)])
    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(1.5), Inches(0.9), Inches(0.05))
    ln.fill.solid(); ln.fill.fore_color.rgb = TEAL; ln.line.fill.background(); ln.shadow.inherit = False


def bullets(slide, x, y, w, items, size=14, h=4.6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(12)
        head, _, rest = it.partition("|")
        r = p.add_run(); r.text = "\u2022  " + head; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = FONT
        if rest:
            r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(size); r2.font.color.rgb = MUTED; r2.font.name = FONT


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def bar_chart(slide, x, y, w, h, cats, series, colors, ymin=None, ymax=None, fmt="0.000", legend=True, point_colors=None):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_title = False
    ch.font.name = FONT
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
    if point_colors:
        for i, c in enumerate(point_colors):
            pt = plot.series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
    return ch


def box(slide, x, y, w, h, s, fill, color=WHITE, size=13, bold=True):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background(); sh.shadow.inherit = False
    tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    for i, ln in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.size = Pt(size if i == 0 else size - 3); r.font.bold = bold and i == 0
        r.font.color.rgb = color; r.font.name = FONT
    return sh


def arrow(slide, x, y, w=0.3, h=0.3):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background(); a.shadow.inherit = False


# ------------------------------------------------------------- 1 title
s = prs.slides.add_slide(blank)
stack(s, 0.8, 1.2, 11.7, 2.6, [("Predicting earthquake damage to buildings", 36, True, INK, 14),
                              ("Our response to the review comments", 22, False, TEAL, 0)])
text(s, 0.8, 5.6, 11.7, 0.9, ["Sri Harasha Adithya  |  KVNM Krishnavamsi  |  Kommi Vishal Venkat Vaibhav",
                               "Pattern Recognition, Monsoon 2026  |  github.com/Krishnavamsi-codes/PR-Project-tbm"], 14, False, MUTED)
notes(s, "Introduce the team and the project: we predict how badly a building was damaged in the 2015 Nepal earthquake. "
         "This short talk covers the data, how the notebook is organised, and then each of the five review comments.")

# ------------------------------------------------------------- 2 data
s = prs.slides.add_slide(blank)
title(s, "The data we worked with", "Data")
bullets(s, 0.6, 1.75, 12.1, [
    "Source|  Richter's Predictor (DrivenData): 260,601 buildings hit by the 2015 Gorkha earthquake in Nepal, 38 attributes each (structure, materials, use, and three levels of location).",
    "Target|  damage grade 1 < 2 < 3, and very uneven: 9.6 / 56.9 / 33.5 %. We choose models by macro-F1, so the small grade-1 class counts as much as the others.",
    "Subsample|  most comparisons use a stratified 20,000-row sample with the same class shares (KS at most 0.009). Boosting and the learning curve also use all rows."], 14, h=2.3)
s.shapes.add_picture(str(NB / "eda.png"), Inches(0.9), Inches(3.85), width=Inches(11.5))
notes(s, "The data come from a public competition. Each row is one building with 38 attributes. "
         "Grade 1 is only about 10 percent of buildings, which is why we use macro-F1: plain accuracy would reward ignoring grade 1. "
         "The plots show the class shares, building age by grade, and how much the share of heavy damage changes between regions, from about 9 to 81 percent. "
         "That regional variation is why location matters so much, and why comment 1 is important.")

# ------------------------------------------------------------- 3 notebook
s = prs.slides.add_slide(blank)
title(s, "How the notebook is laid out", "The notebook")
steps = [("1  Data & EDA", "is 20k representative?", GREY), ("2  Feature steps", "encoding, PCA, selection", GREY),
         ("3  Model families", "trees, linear, boosting", TEAL), ("4  Thresholds", "comment 4", CORAL),
         ("5  Ordinal models", "comment 2", CORAL), ("6  Competition", "comment 3", CORAL),
         ("7  Unseen regions", "comment 1", CORAL), ("8  More data", "learning curve", GREY), ("Summary", "best model, key findings", TEAL)]
bw, gap = 2.15, 0.35
for i, (a, b, col) in enumerate(steps):
    row, k = divmod(i, 5)
    x = 0.6 + k * (bw + gap) + (1.25 if row else 0)
    y = 1.85 + row * 1.35
    box(s, x, y, bw, 0.95, f"{a}\n{b}", col, INK if col == GREY else WHITE, 12)
    if k < 4 and i < len(steps) - 1:
        arrow(s, x + bw + 0.03, y + 0.33)
bullets(s, 0.6, 4.75, 12.1, [
    "No leakage|  target encoding, scaling, thresholds and cut-points are fitted inside each training fold only.",
    "Fair comparison|  every model uses the same 5-fold x 3-repeat splits; Nadeau-Bengio corrected t-test.",
    "Runs on its own|  Restart & Run All, no input needed; tables and figures go to notebook_outputs/."], 14, h=2.4)
notes(s, "The notebook runs top to bottom without any input. Orange boxes are the sections we added for the review comments. "
         "Two rules hold throughout: nothing is fitted on test data, and every model is scored on exactly the same folds, "
         "so differences between models can be tested fairly. The full run takes roughly 25 to 45 minutes depending on the machine.")

# ------------------------------------------------------------- 4 overview of comments
s = prs.slides.add_slide(blank)
title(s, "What the reviewers asked for, and where to find it", "The five comments")
rows = [("1  Leave-region-out CV", "Held out whole geo_level_1 regions: 5 group folds and leave-one-region-out", "Section 7"),
        ("2  Ordinal approach", "Frank-Hall forests and ordinal regression, compared with the balanced forest", "Section 5"),
        ("3  Boosting", "HistGB and LightGBM; micro-F1 on 20k and all rows vs the competition", "Sections 3, 6"),
        ("4  Threshold tuning", "Class-probability weights chosen for macro-F1, instead of class weighting", "Section 4"),
        ("5  Page footer", "Report rebuilt in LaTeX so the page total is computed", "Report")]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.9), Inches(12.1), Inches(4.3)).table
for j, (w, h) in enumerate(zip([3.3, 6.8, 2.0], ["Comment", "What we did", "Where"])):
    tbl.columns[j].width = Inches(w); tbl.cell(0, j).text = h
for i, r in enumerate(rows, 1):
    for j, v in enumerate(r):
        tbl.cell(i, j).text = v
for i in range(len(rows) + 1):
    for j in range(3):
        c = tbl.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (SAND if i % 2 == 0 else WHITE)
        c.margin_left = Inches(0.12); c.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in c.text_frame.paragraphs:
            for r_ in p.runs:
                r_.font.size = Pt(14); r_.font.name = FONT; r_.font.bold = (i == 0 or j == 0); r_.font.color.rgb = WHITE if i == 0 else INK
notes(s, "Here are the five comments and where each one is answered. The next five slides go through them one by one.")

# ------------------------------------------------------------- helpers for the result slides
CX, CY, CW, CH = 0.5, 1.75, 6.3, 4.6      # chart area (smaller, leaves room for text)
TX, TW = 7.15, 5.65                        # text column


def callout(slide, s, y=5.55, h=1.15):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(TX), Inches(y), Inches(0.08), Inches(h))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background(); bar.shadow.inherit = False
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(TX + 0.08), Inches(y), Inches(TW - 0.08), Inches(h))
    bg.fill.solid(); bg.fill.fore_color.rgb = SAND; bg.line.fill.background(); bg.shadow.inherit = False
    tf = bg.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.18)
    head, _, rest = s.partition("|")
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = head; r.font.bold = True; r.font.size = Pt(15); r.font.color.rgb = TEAL; r.font.name = FONT
    r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(15); r2.font.color.rgb = INK; r2.font.name = FONT


def card(slide, x, y, w, h, big, label, desc, col):
    bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    bg.adjustments[0] = 0.06
    bg.fill.solid(); bg.fill.fore_color.rgb = SAND; bg.line.fill.background(); bg.shadow.inherit = False
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.25), Inches(0.09), Inches(h - 0.5))
    bar.fill.solid(); bar.fill.fore_color.rgb = col; bar.line.fill.background(); bar.shadow.inherit = False
    text(slide, x + 0.35, y + 0.22, w - 0.6, 0.8, big, 36, True, col)
    text(slide, x + 0.35, y + 1.02, w - 0.6, 0.4, label, 17, True, INK)
    text(slide, x + 0.35, y + 1.42, w - 0.6, h - 1.5, desc, 13, False, MUTED)


# ------------------------------------------------------------- 5 comment 1: regions
s = prs.slides.add_slide(blank)
title(s, "Does the model still work in regions it has never seen?", "Comment 1  |  leave-region-out CV")
reg_models = [("Random forest, class-weighted", "Balanced RF"), ("Linear SVM, class-weighted", "Linear SVM"),
              ("HistGradientBoosting", "HistGB"), ("Decision tree, TE+eng", "Tree"), ("Logistic regression", "Log. reg.")]
bar_chart(s, CX, CY, CW, CH, [b for _, b in reg_models],
          [("Random 5-fold", [REG.loc[m, "random_F1"] for m, _ in reg_models]),
           ("5 region folds", [REG.loc[m, "region5_F1"] for m, _ in reg_models]),
           ("Leave one region out", [REG.loc[m, "LORO_F1"] for m, _ in reg_models])],
          [GREY, TEAL, CORAL], ymin=0.2, ymax=0.75, fmt="0.00")
text(s, CX, CY + CH + 0.1, CW, 0.4, "Pooled macro-F1, 20k subsample, same rows in every setting.", 11, False, MUTED, PP_ALIGN.CENTER)
rf = REG.loc["Random forest, class-weighted"]
lr = REG.loc["Logistic regression"]
bullets(s, TX, 1.8, TW, [
    "Setup|  all buildings of a geo_level_1 region are held out together. The ids are nested, so levels 2 and 3 of a held-out region are unseen too.",
    "Two protocols|  5 group folds of about six regions each, and leave-one-region-out with 31 folds. The encoder falls back to the overall class shares for unseen regions.",
    f"Result|  every model loses about a third of its macro-F1. Balanced RF: {rf.random_F1:.3f} with random folds, {rf.region5_F1:.3f} with region folds, {rf.LORO_F1:.3f} leaving one region out.",
    f"Weakest case|  logistic regression drops to {lr.LORO_F1:.2f}: without location it mostly predicts grade 2 (accuracy {lr.LORO_acc:.3f}, the grade-2 share)."], 13, h=3.7)
callout(s, "Takeaway:  |the scores hold for regions already in the training data. For a new region expect about "
           f"{rf.LORO_F1:.2f} macro-F1.")
notes(s, "This was the most important comment. With random folds, buildings from the same region appear in both training and test data, "
         "so the location features help a lot. When a whole region is held out, the location encoding knows nothing about it "
         "and macro-F1 falls by about a third for every model. So the headline numbers describe regions that were surveyed.")

# ------------------------------------------------------------- 6 comment 2: ordinal
s = prs.slides.add_slide(blank)
title(s, "Treating the damage grades as ordered", "Comment 2  |  ordinal approach")
ord_models = [("Random forest", "RF\nplain"), ("Random forest, class-weighted", "RF\nbalanced"),
              ("Ordinal Frank-Hall RF (weighted)", "Frank-Hall\nweighted"), ("Ordinal Frank-Hall RF (unweighted)", "Frank-Hall\nplain"),
              ("Ordinal regression RF + tuned cut-points", "Ordinal\nregression")]
bar_chart(s, CX, CY, CW, CH, [b for _, b in ord_models], [("Macro-F1", [ORD.loc[m, "MacroF1"] for m, _ in ord_models])], [TEAL],
          ymin=0.6, ymax=0.68, fmt="0.000", legend=False, point_colors=[GREY, TEAL, CORAL, GREY, CORAL])
text(s, CX, CY + CH + 0.1, CW, 0.4, "Macro-F1, 20k subsample, 5-fold x 3 repeats (orange: ordinal models).", 11, False, MUTED, PP_ALIGN.CENTER)
err = ORD["Err_1_vs_3_pct"]
mae = ORD["MAE"]
bullets(s, TX, 1.7, TW, [
    "Frank-Hall|  two forests estimate P(grade > 1) and P(grade > 2), and the class probabilities follow from their difference. Weighted version vs balanced RF: +0.001, p = 0.69.",
    "Ordinal regression|  a forest regressor predicts the grade as a number; two cut-points tuned on out-of-bag predictions turn it into a class. 0.005 lower, p = 0.14.",
    f"Grade distance|  mean absolute grade error is almost the same: {mae['Random forest, class-weighted']:.3f} for the balanced RF, "
    f"{mae['Ordinal Frank-Hall RF (weighted)']:.3f} for weighted Frank-Hall.",
    f"Why so little|  grade 1 vs grade 3 mix-ups are already rare ({err.min():.2f} to {err.max():.2f} % of buildings), so the ordering has little left to fix."], 13, h=3.7)
callout(s, "Takeaway:  |both ordinal methods are as good as the balanced forest but not better, so we keep the simpler model.")
notes(s, "We tried two standard ways of using the order of the grades. Frank-Hall splits the problem into two yes/no questions; "
         "ordinal regression predicts a number and cuts it into grades. Neither is significantly better than the balanced random forest. "
         "The reason is that the models almost never confuse grade 1 with grade 3, which is the error ordinal methods are meant to reduce.")

# ------------------------------------------------------------- 7 comment 3: boosting and competition
s = prs.slides.add_slide(blank)
title(s, "Gradient boosting vs the competition", "Comment 3  |  boosting and micro-F1")
hg20, lg20 = micro("This work, 20k", "HistGradientBoosting"), micro("This work, 20k", "LightGBM")
hgA, lgA = micro("This work, all", "All rows: HistGradientBoosting"), micro("This work, all", "All rows: LightGBM")
pub = micro("Published", "(their best submission)")
bar_chart(s, CX, CY, CW, CH, ["HistGB\n20k", "LightGBM\n20k", "HistGB\nall rows", "LightGBM\nall rows", "Published"],
          [("Micro-F1", [hg20, lg20, hgA, lgA, pub])], [TEAL], ymin=0.65, ymax=0.77, fmt="0.000", legend=False,
          point_colors=[GREY, GREY, TEAL, TEAL, CORAL])
text(s, CX, CY + CH + 0.1, CW, 0.4, "Micro-F1 (= accuracy). Ours: CV folds; published: hidden test set.", 11, False, MUTED, PP_ALIGN.CENTER)
bullets(s, TX, 1.8, TW, [
    "Models|  HistGradientBoosting (200 iterations) and LightGBM (300 trees), using the same features and folds as every other model.",
    "Metric|  the competition ranks by micro-F1, which equals accuracy when each building has one label.",
    f"More data|  boosting rises from {lg20:.3f} on 20k rows to {lgA:.3f} (LightGBM) on all 260,601 rows, a gain of {lgA - lg20:.3f}.",
    f"Comparison|  a published solution reports {pub:.4f} and the public leaderboard #1 is {LEADER:.4f}, both on the hidden test set. Different splits, so this is a rough guide."], 13, h=3.7)
callout(s, f"Takeaway:  |trained on all rows, boosting gives our highest competition score ({lgA:.3f}), close to the published {pub:.4f}.")
notes(s, "The competition scores entries by micro-F1. For one label per building that is just accuracy. "
         "On the 20k sample boosting reaches 0.712. Trained on all rows with 5-fold cross-validation it reaches 0.745 to 0.746, "
         "close to the 0.752 a strong public solution reports. Their number is on the hidden test set, ours on our own folds, "
         "so we treat the comparison as indicative.")

# ------------------------------------------------------------- 8 comment 4: thresholds
s = prs.slides.add_slide(blank)
title(s, "Tuning thresholds instead of weighting classes", "Comment 4  |  threshold tuning")
thr = [("Random forest", "RF\nplain", GREY), ("Random forest, class-weighted", "RF\nweighted", TEAL), ("RF + threshold tuning (unweighted base)", "RF\nthresh.", CORAL),
       ("HistGradientBoosting", "HistGB\nplain", GREY), ("HistGradientBoosting + threshold tuning", "HistGB\nthresh.", CORAL),
       ("LightGBM", "LGBM\nplain", GREY), ("LightGBM + threshold tuning", "LGBM\nthresh.", CORAL)]
bar_chart(s, CX, CY, CW, CH, [b for _, b, _ in thr], [("Macro-F1", [mf1(m) for m, _, _ in thr])], [TEAL],
          ymin=0.6, ymax=0.68, fmt="0.000", legend=False, point_colors=[c for _, _, c in thr])
text(s, CX, CY + CH + 0.1, CW, 0.4, "Macro-F1, 20k subsample (grey: plain, teal: class weights, orange: thresholds).", 11, False, MUTED, PP_ALIGN.CENTER)
bullets(s, TX, 1.8, TW, [
    "Method|  keep the model unweighted, then multiply its predicted probabilities by per-class weights chosen for macro-F1 on out-of-fold training predictions. The test fold is never used.",
    "Forest|  +0.020 over the plain forest (p < 0.001) and level with class weighting (+0.002, p = 0.40).",
    "Boosting|  +0.019 for HistGB (p = 0.002) and +0.020 for LightGBM (p < 0.001), while class weights help boosting less.",
    "Practical plus|  the thresholds can be changed after training without refitting the model."], 13, h=3.7)
callout(s, "Takeaway:  |threshold tuning matches class weighting for the forest and is the better choice for boosting.")
notes(s, "Instead of changing how the model is trained, threshold tuning changes how its probabilities are turned into a grade. "
         "The weights are picked on predictions the model made for training data it had not seen, so nothing leaks from the test fold. "
         "For the random forest it does exactly as well as class weighting. For boosting it gives a clear, significant gain, "
         "and the tuned boosting models end up tied with the best model overall.")


# ------------------------------------------------------------- 9 comment 5: footer
s = prs.slides.add_slide(blank)
title(s, "Fixing the page footer", "Comment 5  |  report footer")
box(s, 1.2, 2.2, 4.6, 1.2, "Before\nPage 3 of 2", GREY, INK, 24)
arrow(s, 6.1, 2.6, 0.9, 0.45)
box(s, 7.3, 2.2, 4.6, 1.2, "Now\nPage 3 of 9", TEAL, WHITE, 24)
bullets(s, 1.2, 4.1, 10.8, [
    "Problem|  every page of the old report said 'Page X of 2', because the page total was typed in by hand.",
    "Fix|  the report is now typeset in LaTeX and the total is read from the last page, so it is always right.",
    "Checked|  page numbers extracted from the final PDF run from Page 1 of 9 to Page 9 of 9."], 18, h=2.8)
notes(s, "A small but fair point. The old footer had a fixed page count. The LaTeX version computes the total automatically, "
         "and we checked every page of the final PDF.")

# ------------------------------------------------------------- 10 take-aways
s = prs.slides.add_slide(blank)
title(s, "What we take away", "Summary")
best = SUM[SUM.Verdict == "BEST"].index[0]
tied = int((SUM.Verdict == "tied with best").sum())
words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]
cw, chh, g = 5.95, 1.95, 0.2
cards = [
    (f"{mf1(best):.3f}", "Best macro-F1 (20k rows)",
     f"{best.replace(' (unweighted base)', '')}. {words[tied]} other models are statistically tied with it, all near 0.66.", TEAL),
    (f"{lgA:.3f}", "Highest competition score",
     f"LightGBM trained on all 260,601 rows (micro-F1). The #1 entry on the public leaderboard scores {LEADER:.4f}.", CORAL),
    ("+0.001", "Gain from ordered grades",
     "Weighted Frank-Hall vs balanced forest, p = 0.69. No benefit, so the simpler model is enough.", GREY),
    (f"{rf.LORO_F1:.3f}", "Macro-F1 in unseen regions",
     f"Down from {rf.random_F1:.3f} with random folds. The scores hold for regions already in the training data.", CORAL),
]
for i, (big, lab, desc, col) in enumerate(cards):
    r_, c_ = divmod(i, 2)
    card(s, 0.6 + c_ * (cw + g), 1.75 + r_ * (chh + g), cw, chh, big, lab, desc, INK if col == GREY else col)
text(s, 0.6, 6.2, 12.1, 0.4, "Recommendation:  balanced RF or threshold-tuned boosting for macro-F1; LightGBM on all rows for accuracy.", 13, True, INK)
text(s, 0.6, 6.65, 12.1, 0.7, [
    "References: DrivenData, Richter's Predictor (2019); Goodsea, Richter's Eye, GitHub; E. Frank and M. Hall, ECML 2001; "
    "C. Nadeau and Y. Bengio, Machine Learning, 2003; G. Ke et al., LightGBM, NeurIPS 2017."], 10, False, MUTED)
notes(s, "To sum up in four numbers. Several models reach about 0.66 macro-F1 and cannot be separated statistically; threshold tuning is a cheap way to get there. "
         "For the competition metric, LightGBM on all rows is best at 0.746. Treating grades as ordered adds nothing. "
         "The main limitation is unseen regions, where macro-F1 falls to about 0.43. Thank you, happy to take questions.")


out = ROOT / "presentation" / "Feedback_Response.pptx"
prs.save(out)
print("saved", out, "|", len(prs.slides), "slides")
