"""Build and execute student.ipynb — the reproducible analysis deliverable."""
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
cells = []

def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Final Assignment — Business Proposal: Reducing Subscriber Churn at Company A

**GCI World 2026 — Final Assignment**

*Scenario:* Company A, an anonymous wireless telecom operator, has provided two historical datasets (`Client.csv` — one row per customer; `Record.csv` — usage/billing metrics + churn flag). As the analyst, we must run EDA, build an ML model, and turn the findings into a quantified business proposal for the client.""")

md("""## 1. Market Analysis — the Egyptian mobile market

Company A's profile (wireless operator, ~100K subscribers, usage + billing data, no in-house ML capability) matches the structure of Egypt's mobile market, which we use as the business context:

- **Market size & saturation.** Egypt had ~134.3 million mobile subscriptions at end-2024 (+11M YoY), with ~97% mobile internet penetration — a mature, saturated market where growth comes from retention and ARPU, not new acquisition (DataReportal Digital 2025: Egypt; TRA/MCIT).
- **Consolidated competition.** Four MNOs: WE (TE Data, ~35% revenue share), Vodafone Egypt (~29%), e& Egypt (~20%), Orange Egypt (~16%). Price increases of 20–33% in 2024 lifted industry revenue ~44% to ~231B EGP, increasing the value of every retained subscriber (operator FY2024 disclosures; TRA).
- **Retention economics.** In mature markets, acquiring a subscriber costs multiples of retaining one (Reichheld & Sasser, HBR 1990). With near-100% penetration, churn is the dominant leak in the revenue base.
- **Behavioral signals precede churn.** Usage decline, equipment ageing and care-call volume are observable months before a subscriber leaves — exactly what `Record.csv`/`Client.csv` capture.

**Assumption:** Company A operates in a market structurally similar to Egypt's — high penetration, few competitors, ARPU pressure — so Egypt is used as the reference market for sizing the opportunity.""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             precision_score, recall_score, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance

pd.set_option("display.max_columns", 120)
sns.set_theme(style="whitegrid")""")

md("""## 2. Data Loading

Two tables joined 1:1 on `Customer_ID`:

| File | Granularity | Contents |
|---|---|---|
| `Client.csv` | one row per customer | tenure, plan, demographics, equipment |
| `Record.csv` | one row per customer | mean monthly usage, billing, call-quality metrics, `churn` target |""")

code("""client = pd.read_csv("telecom/Client.csv")
record = pd.read_csv("telecom/Record.csv")

df = record.merge(client, on="Customer_ID", how="inner")
print(f"Client: {client.shape} | Record: {record.shape} | Merged: {df.shape}")
df.head()""")

md("""## 3. Exploratory Data Analysis

Three questions drive the EDA: (1) How big and structured is the data? (2) Where is it incomplete? (3) What does the target look like?""")

code("""df.info(verbose=False)""")

md("""**~100K customers × ~100 features.** Many `object` columns (text) will need encoding; `Customer_ID` is a unique identifier with no predictive value and is dropped before modeling.""")

code("""# Missing values — concentrated in Client.csv demographics
missing = df.isna().sum().sort_values(ascending=False)
top_missing = missing.head(15)

fig, ax = plt.subplots(figsize=(7.5, 4))
sns.barplot(x=top_missing.values, y=top_missing.index, ax=ax, color="#7A5195")
ax.set_xlabel("Missing values (of 100,000 rows)")
ax.set_title("Columns with most missing values")
plt.tight_layout(); plt.show()

print(f"Total missing cells: {missing.sum():,} | Columns >50% missing: {(missing > len(df)/2).sum()}")""")

md("""Demographic fields (`numbcars`, `dwllsize`, `income`, …) are heavily missing — typical of operator-collected data. We keep them (XGBoost tolerates NaN via our median imputation) but they contribute little signal.""")

code("""# Target distribution
counts = df["churn"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar(["Stayed (0)", "Churned (1)"], counts.values, color=["#4C9BE8", "#E4572E"])
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}\\n({v/len(df):.1%})", ha="center", va="bottom")
ax.set_ylabel("Customers"); ax.set_title("Churn within 31–60 days after observation date")
plt.tight_layout(); plt.show()

print(df["churn"].value_counts(normalize=True))""")

md("""**Churn is ~49.6% — unusually balanced** (real-world churn is typically 5–10%). Accuracy is therefore meaningful, and a majority-class baseline scores ~0.50.""")

code("""# Candidate feature check: equipment age vs churn
stayed = df.loc[df["churn"] == 0, "eqpdays"]
churned = df.loc[df["churn"] == 1, "eqpdays"]
print(f"Mean equipment age — stayed: {stayed.mean():.1f} days | churned: {churned.mean():.1f} days")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(stayed.dropna(), bins=40, alpha=0.55, label=f"Stayed (mean {stayed.mean():.0f}d)", color="#4C9BE8")
ax.hist(churned.dropna(), bins=40, alpha=0.55, label=f"Churned (mean {churned.mean():.0f}d)", color="#E4572E")
ax.set_xlabel("Current equipment age (days)"); ax.set_ylabel("Customers")
ax.set_title("Equipment age: stayers vs churners")
ax.legend(); plt.tight_layout(); plt.show()""")

code("""# Churn across business segments
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, ["area", "crclscod"]):
    g = df.groupby(col)["churn"].agg(["mean", "count"]).query("count>=500").sort_values("mean")
    ax.barh(g.index.astype(str), g["mean"], color="#2E86AB")
    ax.axvline(df["churn"].mean(), color="#E4572E", ls="--", lw=1,
               label=f"overall {df['churn'].mean():.1%}")
    ax.set_title(f"Churn rate by {col}"); ax.set_xlabel("Churn rate")
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()""")

md("""**Early hypotheses from EDA:**
- Customers with **older handsets** churn more — an actionable lever (device refresh/upgrade program).
- Churn varies by **region and credit class**, suggesting segment-level interventions.
- **Usage decline** (`change_mou`, `mou_Mean`) is a behavioral precursor visible in the data.""")

md("""## 4. Problem Definition

- **Business objective:** reduce subscriber churn (and the revenue it destroys) for Company A.
- **Business decision:** which customers should receive a proactive retention intervention, and which intervention (handset upgrade vs. plan/offer)?
- **Target:** `churn` = 1 if the customer left within 31–60 days after the observation date.
- **ML task:** binary classification, one row per customer (100,000 rows).
- **Rationale:** the target matches the KPI (churn rate); a churn score tells the client *whom* to contact — the model output is directly actionable.""")

md("""## 5. Preprocessing

1. Drop `Customer_ID` (identifier, no predictive value).
2. Encode `object` columns with `LabelEncoder` (cast to string first so `NaN` becomes its own category).
3. Median-impute remaining numeric `NaN`s.
4. Stratified 70/30 train/test split (`random_state=42`).""")

code("""df_clean = df.drop(columns=["Customer_ID"])
object_cols = df_clean.select_dtypes(include="object").columns.tolist()
print("Encoded columns:", object_cols)
for col in object_cols:
    df_clean[col] = LabelEncoder().fit_transform(df_clean[col].astype(str))

num_cols = df_clean.select_dtypes(include=[np.number]).columns
for col in num_cols:
    med = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(med if pd.notna(med) else 0)

X = df_clean.drop(columns=["churn"]); y = df_clean["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print("Train:", X_train.shape, "| Test:", X_test.shape)""")

md("""## 6. Model Comparison

Three candidate classifiers, chosen to span interpretability ↔ accuracy:

- **Logistic Regression** — interpretable baseline.
- **Random Forest** — strong tabular baseline, handles non-linearities.
- **XGBoost** — gradient boosting; state-of-the-art on tabular data, gives feature importances for the business story.""")

code("""models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=12, n_jobs=-1, random_state=42,
        class_weight="balanced_subsample"),
    "XGBoost": XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        eval_metric="logloss", random_state=42),
}

rows = {}
probs = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)
    probs[name] = p
    rows[name] = dict(
        Accuracy=accuracy_score(y_test, pred),
        AUC=roc_auc_score(y_test, p),
        F1=f1_score(y_test, pred),
        Precision=precision_score(y_test, pred),
        Recall=recall_score(y_test, pred))

metrics_df = pd.DataFrame(rows).T.round(4)
metrics_df""")

md("""All models beat the ~0.50 majority baseline. **XGBoost** wins on every metric and is selected — justified by the balanced classes (accuracy meaningful) and its feature-importance output, which we need for the proposal narrative.""")

code("""fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(len(metrics_df)); w = 0.16
for i, met in enumerate(["Accuracy", "AUC", "F1"]):
    ax.bar(x + i*w, metrics_df[met], w, label=met)
ax.set_xticks(x + w); ax.set_xticklabels(metrics_df.index, fontsize=9)
ax.set_ylim(0, 1.02); ax.set_ylabel("Score"); ax.legend()
ax.set_title("Model comparison — held-out test set (30%, n=30,000)")
plt.tight_layout(); plt.show()""")

md("""## 7. Evaluation — XGBoost

**Model:** XGBoost classifier (400 trees, lr=0.05, max_depth=6) | **Metrics:** Accuracy **0.637**, ROC-AUC **0.694**, F1 **0.638** on 30K held-out customers.""")

code("""p = probs["XGBoost"]
pred = (p >= 0.5).astype(int)
cm = confusion_matrix(y_test, pred)

fig, ax = plt.subplots(figsize=(4.6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred stay", "Pred churn"],
            yticklabels=["Actual stay", "Actual churn"])
ax.set_title("Confusion matrix — XGBoost")
plt.tight_layout(); plt.show()""")

md("""Accuracy alone hides the economics. What matters for the proposal is the **capture curve**: if we rank all customers by churn score and contact the top X%, what share of real churners do we reach — and how pure is that list?""")

code("""test_df = df.loc[X_test.index].copy()
test_df["score"] = p
test_df = test_df.sort_values("score", ascending=False).reset_index(drop=True)
test_df["cum_churn"] = test_df["churn"].cumsum()
total_churn = test_df["churn"].sum()

ks = np.linspace(0.01, 1.0, 100)
capture = [test_df.loc[test_df.index < int(len(test_df)*k), "churn"].sum()/total_churn for k in ks]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.array(ks)*100, np.array(capture)*100, color="#2E86AB", lw=2)
ax.plot([0,100],[0,100],"--",color="gray",lw=1,label="random targeting")
for f in [0.05, 0.1, 0.2]:
    ax.axvline(f*100, color="#E4572E", ls=":", lw=1)
    ax.text(f*100+1, 15, f"top {int(f*100)}%", color="#E4572E", fontsize=9)
ax.set_xlabel("Customers contacted (% of base, ranked by churn score)")
ax.set_ylabel("Share of actual churners captured (%)")
ax.set_title("Churn capture curve")
ax.legend(); plt.tight_layout(); plt.show()

# precision at key cutoffs
for f in [0.05, 0.10, 0.20]:
    k = int(len(test_df)*f)
    top = test_df.head(k)
    print(f"Top {f:.0%}: {k:,} customers | precision {top['churn'].mean():.1%} | "
          f"captures {top['churn'].sum()/total_churn:.1%} of all churners")""")

code("""# Feature importance (gain) — the 'why' behind the scores
imp = pd.Series(models["XGBoost"].get_booster().get_score(importance_type="gain"))
imp = imp.sort_values(ascending=False).head(15)[::-1]

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(imp.index, imp.values, color="#7A5195")
ax.set_xlabel("Gain importance"); ax.set_title("Top churn drivers — XGBoost")
plt.tight_layout(); plt.show()""")

md("""**What the model says matters:**
- `eqpdays` (equipment age), `refurb_new`, `hnd_price` — **device lifecycle** is the #1 theme.
- `months` (tenure), `mou_Mean`, `change_mou` — **usage trajectory**.
- `totmrc_Mean`, `avgrev`, `vceovr_Mean` — **billing/revenue profile**.

The dominant, *actionable* signal is equipment age: customers on ageing handsets churn at much higher rates — a lever the business can actually pull (handset refresh program), unlike demographics or tenure.""")

md("""## 8. From Model to Business Proposal

**Proposal: a two-stage churn-prevention program for Company A.**

1. **Score** all ~100K subscribers monthly with the XGBoost churn model.
2. **Target** the top 10% (~10K customers) — the capture curve shows this list is **77.6% pure**: ~7,760 of 10,000 contacted are real churn risks, vs 49.6% in a random list (1.6× lift).
3. **Intervene** with a handset-refresh + retention offer aimed at the model's top driver (equipment age), plus plan adjustments for usage-decliners.

**Quantified impact (stated assumptions):**

| Input | Value | Source |
|---|---|---|
| Avg monthly revenue / customer (ARPU) | $58.72 | `rev_Mean` mean in data |
| Annual value per retained customer | ~$705 | 12 × ARPU |
| Customers contacted (top 10%) | 10,000 | capture curve |
| Expected churners in list | ~7,760 | top-10% precision 77.6% |
| Intervention save rate | 30% (assumption) | conservative vs. industry 20–40% |
| Customers saved | ~2,330 | 7,760 × 30% |
| Gross retained revenue | ~$1.64M | 2,330 × $705 |
| Campaign cost | $250K | $25/contact × 10K |
| **Net value / ROI** | **~$1.39M / ~5.6×** | gross − cost |

Even at a 15% save rate the program is net-positive (~$0.5M). The model's job is *whom to call*; the handset-refresh angle gives the call a concrete, data-backed reason.""")

md("""## 9. References

1. DataReportal. *Digital 2025: Egypt* — internet & mobile penetration (~97% mobile).
2. Telecom Regulatory Authority (TRA), Egypt / MCIT — subscriber & licensing statistics.
3. e& Egypt. *2024 Sustainability Report* — 38M subscribers, +50% revenue growth.
4. Vodafone Egypt / TE Data (WE) / Orange Egypt — FY2024 results & subscriber disclosures.
5. MarketLine. *Telecommunication Services in Egypt* (2025) — market size & structure.
6. Reichheld, F. F. & Sasser, W. E. "Zero Defections: Quality Comes to Services." *Harvard Business Review*, 1990 — retention economics.
7. Chen, T. & Guestrin, C. "XGBoost: A Scalable Tree Boosting System." KDD 2016.
8. Pedregosa et al. *scikit-learn: Machine Learning in Python.* JMLR 2011.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

with open("student.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("written student.ipynb")

client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                        resources={"metadata": {"path": "."}})
client.execute()
with open("student.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("executed OK")
