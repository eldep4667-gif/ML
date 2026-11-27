"""Build student.pptx (15 slides) then export student.pdf via PowerPoint."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).parent
FIG = ROOT / "submission" / "figures"
R = json.load(open(ROOT / "submission" / "results.json"))
M = R["models"]; PM = R["proposal_math"]; CAP = R["capture"]

NAVY = RGBColor(0x1B, 0x3A, 0x5C)
BLUE = RGBColor(0x2E, 0x86, 0xAB)
ORANGE = RGBColor(0xE4, 0x57, 0x2E)
GRAY = RGBColor(0x44, 0x44, 0x44)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def add_slide():
    return prs.slides.add_slide(BLANK)

def box(slide, l, t, w, h, fill=None):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid() if fill else sh.fill.background()
    if fill: sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh

def txt(slide, l, t, w, h, runs, size=18, color=GRAY, bold=False, align=PP_ALIGN.LEFT, font="Calibri"):
    """runs: str or list of (text, dict-overrides)."""
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if isinstance(runs, str): runs = [(runs, {})]
    for i, (text, ov) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ov.get("align", align)
        r = p.add_run(); r.text = text
        f = r.font
        f.size = Pt(ov.get("size", size)); f.bold = ov.get("bold", bold)
        f.color.rgb = ov.get("color", color); f.name = font
        if "space_after" in ov: p.space_after = Pt(ov["space_after"])
    return tb

def header(slide, title, sub=None):
    box(slide, 0, 0, 13.333, 0.9, NAVY)
    txt(slide, 0.5, 0.12, 12.3, 0.7, title, size=28, color=RGBColor(0xFF,0xFF,0xFF), bold=True)
    if sub:
        txt(slide, 0.5, 0.62, 12.3, 0.3, sub, size=13, color=RGBColor(0xBF,0xD4,0xEE))

def footer(slide, n):
    txt(slide, 11.8, 7.05, 1.4, 0.35, str(n), size=11, color=GRAY, align=PP_ALIGN.RIGHT)

def img(slide, path, l, t, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    slide.shapes.add_picture(str(path), Inches(l), Inches(t), **kw)

def bullets(slide, l, t, w, h, items, size=16):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        if isinstance(it, tuple):
            text, lvl = it
        else:
            text, lvl = it, 0
        r = p.add_run(); r.text = ("•  " if lvl == 0 else "–  ") + text
        r.font.size = Pt(size - lvl*2); r.font.color.rgb = GRAY; r.font.name = "Calibri"
    return tb

# ---------------- 1. Title
s = add_slide()
box(s, 0, 0, 13.333, 7.5, NAVY)
txt(s, 1, 2.2, 11.3, 1.2, "Reducing Subscriber Churn", size=44, color=RGBColor(0xFF,0xFF,0xFF), bold=True, align=PP_ALIGN.CENTER)
txt(s, 1, 3.4, 11.3, 0.8, "A Data-Driven Business Proposal for Company A", size=26, color=RGBColor(0x9F,0xC1,0xE0), align=PP_ALIGN.CENTER)
txt(s, 1, 5.6, 11.3, 0.6, "GCI World 2026 — Final Assignment  |  PoC: EDA + Machine Learning + Business Proposal", size=15, color=RGBColor(0xBF,0xD4,0xEE), align=PP_ALIGN.CENTER)

# ---------------- 2. Market analysis
s = add_slide(); header(s, "Market Analysis — Egypt's Mobile Market", "Why churn is the lever that matters")
bullets(s, 0.5, 1.2, 6.1, 5.6, [
    ("~134M mobile subscriptions (end-2024), ~97% mobile internet penetration — a saturated market", 0),
    ("Growth now comes from retention & ARPU, not acquisition", 0),
    ("4 operators: WE ~35%, Vodafone ~29%, e& ~20%, Orange ~16% revenue share", 0),
    ("2024 price rises (+20–33%) lifted industry revenue ~44% → every retained subscriber is worth more", 0),
    ("Acquiring a subscriber costs multiples of retaining one (Reichheld & Sasser, HBR 1990)", 0),
    ("Usage decline & equipment ageing are observable months before churn — exactly what the data captures", 0),
], size=15)
box(s, 6.9, 1.2, 5.9, 5.6, LIGHT)
txt(s, 7.1, 1.35, 5.5, 0.4, "Egypt mobile market at a glance", size=15, bold=True, color=NAVY)
bullets(s, 7.2, 1.85, 5.5, 4.8, [
    "Subscriptions: ~134.3M (+11M YoY, 2024)",
    "Mobile internet penetration: ~97%",
    "Mobile revenue: ~231B EGP (+43.6% in 2024)",
    "Operators: WE, Vodafone, e&, Orange",
    "Sources: DataReportal Digital 2025: Egypt; TRA/MCIT; operator FY2024 reports",
], size=13)
footer(s, 2)

# ---------------- 3. The data
s = add_slide(); header(s, "The Data — Company A", "Two linked tables, one row per customer")
bullets(s, 0.5, 1.2, 12.3, 2.4, [
    ("Client.csv — account & demographic attributes: tenure, plan, credit class, region, equipment age/price, household data", 0),
    ("Record.csv — mean monthly usage & billing metrics (calls, data, revenue, overage, quality) + churn flag", 0),
    ("Merged on Customer_ID → 100,000 customers × ~100 features", 0),
    ("churn = 1 if the customer left within 31–60 days after the observation date", 0),
], size=17)
box(s, 0.5, 3.9, 6, 2.9, LIGHT)
txt(s, 0.7, 4.05, 5.6, 0.4, "Data quality", size=16, bold=True, color=NAVY)
bullets(s, 0.7, 4.5, 5.6, 2.2, [
    "No duplicate Customer_IDs; clean 1:1 join",
    "Missing values concentrated in demographics (~338K cells)",
    "Usage/billing fields in Record.csv are nearly complete",
    "Many near-duplicate revenue/usage aggregates → feature selection matters",
], size=14)
box(s, 6.8, 3.9, 6, 2.9, LIGHT)
txt(s, 7.0, 4.05, 5.6, 0.4, "Why this dataset", size=16, bold=True, color=NAVY)
bullets(s, 7.0, 4.5, 5.6, 2.2, [
    "Real operator-style data: billing, usage, care calls, handset lifecycle",
    "churn is balanced (~50/50) — accuracy is a meaningful metric",
    "Rich enough for segmentation AND individual-level scoring",
], size=14)
footer(s, 3)

# ---------------- 4. EDA: churn + missing
s = add_slide(); header(s, "EDA — Who churns, and what the data looks like")
img(s, FIG/"f1_churn_dist.png", 0.4, 1.3, w=5.6)
img(s, FIG/"f2_missing.png", 6.4, 1.3, w=6.5)
txt(s, 0.5, 5.9, 6, 1.0, [
    ("Churn is ~49.6% — balanced classes mean a model must earn its accuracy", {"size":15,"bold":True,"color":NAVY}),
    ("Missing data is concentrated in household/demographic fields — low signal, handled by imputation", {"size":13}),
], size=15)
footer(s, 4)

# ---------------- 5. EDA: segments
s = add_slide(); header(s, "EDA — Churn is not uniform", "Segment-level differences reveal where to intervene")
img(s, FIG/"f4_segments.png", 0.4, 1.25, w=12.5)
txt(s, 0.5, 5.75, 12.3, 1.2, [
    ("Churn ranges from ~47% to ~57% across regions and credit classes — a one-size-fits-all campaign would waste spend", {"size":15,"bold":True,"color":NAVY}),
    ("Handset web-capability and renter status also separate churners from stayers", {"size":13}),
], size=15)
footer(s, 5)

# ---------------- 6. EDA: equipment age insight
s = add_slide(); header(s, "EDA — The standout signal: equipment age", "eqpdays: stayer mean 1,161d vs churner mean 1,783d")
img(s, FIG/"f3_eqpdays.png", 0.4, 1.3, w=7.2)
bullets(s, 8.0, 1.4, 5.0, 5.2, [
    ("Churners skew toward older handsets — visible in mean AND right tail", 0),
    ("Hypothesis: an outdated device makes the next contract renewal unattractive", 0),
    ("This is an ACTIONABLE lever: Company A can refresh handsets", 0),
    ("Other candidates tested: revenue, usage, tenure, region, credit class", 0),
    ("Revenue/usage variables are correlated proxies; equipment age is the cleanest story", 0),
], size=15)
footer(s, 6)

# ---------------- 7. Problem definition
s = add_slide(); header(s, "Problem Definition", "From 'use AI' to 'call these customers'")
box(s, 0.5, 1.3, 6.0, 5.3, LIGHT)
txt(s, 0.75, 1.5, 5.5, 0.4, "The business question", size=16, bold=True, color=NAVY)
bullets(s, 0.75, 2.0, 5.5, 4.4, [
    "Which subscribers will leave in the next 30–60 days?",
    "What should Company A do about it — and for whom?",
], size=15)
box(s, 6.8, 1.3, 6.0, 5.3, LIGHT)
txt(s, 7.05, 1.5, 5.5, 0.4, "Formal definition", size=16, bold=True, color=NAVY)
bullets(s, 7.05, 2.0, 5.5, 4.4, [
    ("Target y: churn ∈ {0,1} — left within 31–60 days post-observation", 0),
    ("Task: binary classification, one row per customer (100K rows)", 0),
    ("Output: churn probability per subscriber → ranked call list", 0),
    ("Metric choice: accuracy meaningful (balanced); AUC/F1 also reported", 0),
    ("Model must be actionable: top features must be things the business can change", 0),
], size=15)
footer(s, 7)

# ---------------- 8. Models
s = add_slide(); header(s, "Experiments — Model Selection", "Three classifiers compared on a held-out 30% test set")
img(s, FIG/"f7_models.png", 0.5, 1.3, w=7.4)
bullets(s, 8.1, 1.4, 4.8, 5.3, [
    ("Logistic Regression — interpretable baseline", 0),
    ("Random Forest — nonlinear tabular baseline", 0),
    ("XGBoost — gradient boosting; best on all metrics", 0),
    ("All models beat the ~0.50 majority baseline", 0),
    ("XGBoost chosen: highest Accuracy/AUC/F1 + feature importances for the story", 0),
], size=15)
footer(s, 8)

# ---------------- 9. Results
s = add_slide(); header(s, "Results — XGBoost Classifier", "Model: XGBoost (400 trees, lr=0.05, depth=6) | Test n=30,000")
# metrics table
tbl_data = [
    ["Metric", "Score", "Reading"],
    ["Accuracy", f"{M['XGBoost']['accuracy']:.3f}", "vs 0.504 majority baseline"],
    ["ROC-AUC",   f"{M['XGBoost']['auc']:.3f}",      "ranking quality"],
    ["F1",        f"{M['XGBoost']['f1']:.3f}",       "balanced precision/recall"],
    ["Precision", f"{M['XGBoost']['precision']:.3f}", "of predicted churners, share real"],
    ["Recall",    f"{M['XGBoost']['recall']:.3f}",    "of real churners, share caught"],
]
rows, cols = len(tbl_data), 3
gt = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.35), Inches(6.4), Inches(2.6)).table
for ri, row in enumerate(tbl_data):
    for ci, val in enumerate(row):
        cell = gt.cell(ri, ci); cell.text = str(val)
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(13 if ri else 14)
                r.font.bold = (ri == 0)
                r.font.color.rgb = RGBColor(0xFF,0xFF,0xFF) if ri == 0 else GRAY
        if ri == 0: cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
img(s, FIG/"f8_cm.png", 7.3, 1.3, w=5.5)
txt(s, 0.5, 4.3, 12.3, 2.4, [
    ("How to read this for the business: accuracy is NOT the KPI — the capture curve (next slide) is.", {"size":15,"bold":True,"color":NAVY}),
    ("The model converts 100K subscribers into a ranked call list. The proposal is about WHO to call and WHAT to offer — not the model itself.", {"size":14}),
], size=15)
footer(s, 9)

# ---------------- 10. Capture curve
s = add_slide(); header(s, "Results — Whom to Call First", "Ranking customers by churn score concentrates real churners")
img(s, FIG/"f9_capture.png", 0.4, 1.25, w=8.0)
box(s, 8.7, 1.3, 4.2, 5.4, LIGHT)
txt(s, 8.9, 1.5, 3.8, 0.4, "Precision at key cutoffs", size=15, bold=True, color=NAVY)
bullets(s, 8.9, 2.0, 3.8, 4.5, [
    (f"Top 5% ({CAP['top5pct']['k']:,}): {CAP['top5pct']['precision']:.0%} are real churners", 0),
    (f"Top 10% ({CAP['top10pct']['k']:,}): {CAP['top10pct']['precision']:.0%} real — {CAP['top10pct']['recall']:.0%} of ALL churners", 0),
    (f"Top 20% ({CAP['top20pct']['k']:,}): {CAP['top20pct']['precision']:.0%} real — {CAP['top20pct']['recall']:.0%} of ALL churners", 0),
    ("Random list would be ~50% pure; top-10% list is ~78% pure → 1.6× lift", 0),
], size=13)
footer(s, 10)

# ---------------- 11. Feature importance
s = add_slide(); header(s, "What Drives Churn — Feature Importance", "The model's top signals point to an actionable lever")
img(s, FIG/"f10_importance.png", 0.4, 1.25, w=8.2)
bullets(s, 8.9, 1.35, 4.1, 5.5, [
    ("1. eqpdays — equipment age (days)", 0),
    ("2. refurb_new — handset is refurbished", 0),
    ("3. months — customer tenure", 0),
    ("4. hnd_price — current handset price", 0),
    ("5. mou_Mean / change_mou — usage level & decline", 0),
], size=14)
txt(s, 8.9, 5.4, 4.1, 1.4, [
    ("Device lifecycle dominates: ageing/cheap handsets → churn", {"size":14,"bold":True,"color":ORANGE}),
    ("Tenure & usage trajectory are context; demographics barely matter", {"size":13}),
], size=14)
footer(s, 11)

# ---------------- 12. Proposal
s = add_slide(); header(s, "Business Proposal — 'Refresh & Retain' Program", "Two stages: score everyone, intervene on the top decile")
box(s, 0.5, 1.3, 6.0, 5.3, LIGHT)
txt(s, 0.75, 1.5, 5.5, 0.4, "Stage 1 — Score (monthly)", size=16, bold=True, color=NAVY)
bullets(s, 0.75, 2.0, 5.5, 4.4, [
    "Run XGBoost churn model over all ~100K subscribers",
    "Output: churn probability + top-driver explanation per customer",
    "Refresh scores monthly as new usage/billing data arrives",
], size=15)
box(s, 6.8, 1.3, 6.0, 5.3, LIGHT)
txt(s, 7.05, 1.5, 5.5, 0.4, "Stage 2 — Intervene (top 10%)", size=16, bold=True, color=NAVY)
bullets(s, 7.05, 2.0, 5.5, 4.4, [
    "Contact ~10K highest-risk subscribers",
    "Primary offer: handset refresh/upgrade (attacks #1 churn driver)",
    "Secondary: plan/price adjustment for usage-decliners",
    "Track save rate per cohort → retrain model quarterly",
], size=15)
footer(s, 12)

# ---------------- 13. Quantified impact
s = add_slide(); header(s, "Quantified Impact — The ROI Case", "Assumptions stated; conservative save rate")
tbl_data = [
    ["Step", "Value", "Basis"],
    ["Customers contacted (top 10%)", "10,000", "capture curve cutoff"],
    ["Expected churners in list", "~7,760", "77.6% precision on top decile"],
    ["Intervention save rate", "30%", "assumption (industry range 20–40%)"],
    ["Subscribers retained", "~2,330", "7,760 × 30%"],
    ["Annual value / subscriber", "$705", "12 × $58.72 avg monthly revenue"],
    ["Gross retained revenue", "~$1.64M", "2,330 × $705"],
    ["Campaign cost ($25/contact)", "$250K", "offer + care-call cost"],
    [("NET VALUE / ROI", "~$1.39M / ~5.6×", "even at 15% save rate: net-positive"),],
]
# fix row shape
tbl_data = [r if isinstance(r, list) else list(r) for r in tbl_data]
rows, cols = len(tbl_data), 3
gt = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.3), Inches(12.3), Inches(4.6)).table
widths = [Inches(4.6), Inches(2.6), Inches(5.1)]
for ci, w in enumerate(widths):
    gt.columns[ci].width = w
for ri, row in enumerate(tbl_data):
    for ci, val in enumerate(row):
        cell = gt.cell(ri, ci); cell.text = str(val)
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(15 if ri else 16); r.font.bold = (ri == 0 or ri == rows-1)
                r.font.color.rgb = RGBColor(0xFF,0xFF,0xFF) if ri == 0 else (NAVY if ri==rows-1 else GRAY)
        if ri == 0: cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        elif ri == rows-1: cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xD9,0xE8,0xF5)
footer(s, 13)

# ---------------- 14. Risks & next steps
s = add_slide(); header(s, "Risks, Assumptions & Next Steps", "What could go wrong — and how we de-risk it")
bullets(s, 0.5, 1.3, 6.1, 5.5, [
    ("Model risk: AUC 0.69 is good, not perfect — mitigated by focusing spend on top decile, not all customers", 0),
    ("Save-rate assumption (30%) unvalidated — pilot on 1K customers before full rollout", 0),
    ("Churn label covers only 31–60 days — monitor longer horizons post-launch", 0),
    ("Offer cannibalization: upgrades may pull forward revenue — measure net revenue, not just retention", 0),
], size=15)
bullets(s, 6.9, 1.3, 6.0, 5.5, [
    ("Next steps:", 0),
    ("1. Pilot 'Refresh & Retain' on 1,000 top-score customers; A/B vs control", 0),
    ("2. Instrument handset-age-triggered upgrade path in CRM/offer engine", 0),
    ("3. Retrain quarterly; expand features (support tickets, network quality)", 0),
    ("4. Extend to revenue/ARPU uplift modeling (second proposal phase)", 0),
], size=15)
footer(s, 14)

# ---------------- 15. References
s = add_slide(); header(s, "References", "Sources cited in this proposal")
refs = [
    "1. DataReportal. Digital 2025: Egypt — internet & mobile penetration (~97% mobile).",
    "2. Telecom Regulatory Authority (TRA), Egypt / MCIT — subscriber & licensing statistics.",
    "3. e& Egypt. 2024 Sustainability Report — 38M subscribers, +50% revenue growth.",
    "4. Vodafone Egypt / TE Data (WE) / Orange Egypt — FY2024 results & subscriber disclosures.",
    "5. MarketLine. Telecommunication Services in Egypt (2025) — market size & structure.",
    "6. Reichheld, F. F. & Sasser, W. E. 'Zero Defections.' Harvard Business Review, 1990 — retention economics.",
    "7. Chen, T. & Guestrin, C. 'XGBoost.' KDD 2016.",
    "8. Pedregosa et al. 'scikit-learn.' JMLR 2011.",
]
bullets(s, 0.5, 1.2, 12.3, 5.8, refs, size=14)
footer(s, 15)

out = ROOT / "submission" / "student.pptx"
prs.save(out)
print("saved", out, "slides:", len(prs.slides.__iter__.__self__._sldIdLst))
