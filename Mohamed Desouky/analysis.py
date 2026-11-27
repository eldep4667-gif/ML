"""Final Assignment analysis — Company A (telecom) churn.

Produces figures/ and results.json used by the notebook and slides.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATA = Path(__file__).parent / "drive"
OUT = Path(__file__).parent / "submission"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

R = {}  # results dict

# ---------------------------------------------------------------- load
client = pd.read_csv(DATA / "Client.csv")
record = pd.read_csv(DATA / "Record.csv")
R["client_shape"] = list(client.shape)
R["record_shape"] = list(record.shape)

df = record.merge(client, on="Customer_ID", how="inner")
R["merged_shape"] = list(df.shape)
R["dup_ids"] = int(df["Customer_ID"].duplicated().sum())

# ---------------------------------------------------------------- EDA
R["churn_rate"] = float(df["churn"].mean())
R["n_customers"] = int(len(df))
R["months_min"], R["months_max"] = int(df["months"].min()), int(df["months"].max())

# missingness
miss = df.isna().sum().sort_values(ascending=False)
R["missing_total"] = int(miss.sum())
R["missing_cols_gt50"] = int((miss > len(df) * 0.5).sum())
R["top_missing"] = {k: int(v) for k, v in miss.head(10).items()}

# churn by segments (from Client.csv categoricals)
segs = {}
for col in ["area", "crclscod", "eqpdays", "hnd_webcap", "ownrent", "marital", "creditcd", "new_cell"]:
    if col in df.columns:
        g = df.groupby(col)["churn"].agg(["mean", "count"])
        g = g[g["count"] >= 1000].sort_values("mean", ascending=False)
        segs[col] = {str(k): {"rate": round(float(v["mean"]), 4), "n": int(v["count"])}
                     for k, v in g.head(5).iterrows()}
R["churn_by_segment"] = segs

# equipment age comparison
stayed = df.loc[df["churn"] == 0, "eqpdays"]
churned = df.loc[df["churn"] == 1, "eqpdays"]
R["eqpdays_mean_stay"] = float(stayed.mean())
R["eqpdays_mean_churn"] = float(churned.mean())

# revenue per customer (monthly avg)
R["avg_rev_Mean"] = float(df["rev_Mean"].mean())
R["median_rev_Mean"] = float(df["rev_Mean"].median())
R["avg_totrev"] = float(df["totrev"].mean())
R["avg_months"] = float(df["months"].mean())

# churners' revenue at stake
R["churner_rev_Mean_mean"] = float(df.loc[df["churn"] == 1, "rev_Mean"].mean())
R["stayer_rev_Mean_mean"] = float(df.loc[df["churn"] == 0, "rev_Mean"].mean())

# ---------------- figures ----------------
# F1: churn distribution
fig, ax = plt.subplots(figsize=(5, 3.6))
counts = df["churn"].value_counts().sort_index()
ax.bar(["Stayed", "Churned"], counts.values, color=["#4C9BE8", "#E4572E"])
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}\n({v/len(df):.1%})", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Customers")
ax.set_title("Churn within 31–60 days after observation")
fig.tight_layout(); fig.savefig(FIG / "f1_churn_dist.png", dpi=160); plt.close(fig)

# F2: missing values top 15
fig, ax = plt.subplots(figsize=(7.5, 4))
top = miss.head(15)[::-1]
ax.barh(top.index, top.values, color="#7A5195")
ax.set_xlabel("Missing values")
ax.set_title("Columns with most missing values (of 100,000 rows)")
fig.tight_layout(); fig.savefig(FIG / "f2_missing.png", dpi=160); plt.close(fig)

# F3: eqpdays distribution by churn
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(stayed.dropna(), bins=40, alpha=0.55, label=f"Stayed (mean {stayed.mean():.0f}d)", color="#4C9BE8")
ax.hist(churned.dropna(), bins=40, alpha=0.55, label=f"Churned (mean {churned.mean():.0f}d)", color="#E4572E")
ax.set_xlabel("Current equipment age (days)"); ax.set_ylabel("Customers")
ax.set_title("Equipment age: stayers vs churners")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "f3_eqpdays.png", dpi=160); plt.close(fig)

# F4: churn rate by area + credit class
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, ["area", "crclscod"]):
    g = df.groupby(col)["churn"].agg(["mean", "count"]).query("count>=500").sort_values("mean")
    ax.barh(g.index.astype(str), g["mean"], color="#2E86AB")
    ax.axvline(df["churn"].mean(), color="#E4572E", ls="--", lw=1, label=f"overall {df['churn'].mean():.1%}")
    ax.set_title(f"Churn rate by {col}")
    ax.set_xlabel("Churn rate")
    ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "f4_segments.png", dpi=160); plt.close(fig)

# F5: revenue/usage vs churn (monthly revenue distribution)
fig, ax = plt.subplots(figsize=(7, 4))
for val, lab, c in [(0, "Stayed", "#4C9BE8"), (1, "Churned", "#E4572E")]:
    s = df.loc[df["churn"] == val, "rev_Mean"].clip(upper=df["rev_Mean"].quantile(0.99))
    ax.hist(s, bins=50, alpha=0.5, label=lab, color=c)
ax.set_xlabel("Average monthly revenue ($, clipped at 99th pct)")
ax.set_ylabel("Customers"); ax.set_title("Revenue distribution by churn status")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "f5_rev.png", dpi=160); plt.close(fig)

# F6: pairplot-style small multiples (sample)
plot_df = df[["months", "rev_Mean", "mou_Mean", "eqpdays", "churn"]].dropna().copy()
plot_df["log_rev"] = np.log1p(plot_df["rev_Mean"])
plot_df["log_mou"] = np.log1p(plot_df["mou_Mean"])
plot_df["log_eqp"] = np.log1p(plot_df["eqpdays"])
plot_df["churn_label"] = plot_df["churn"].map({0: "stayed", 1: "churned"})
sample = plot_df.sample(n=4000, random_state=42)
fig = sns.pairplot(sample[["months", "log_rev", "log_mou", "log_eqp", "churn_label"]],
                   hue="churn_label", corner=True, diag_kind="kde", plot_kws={"alpha": 0.4})
fig.fig.suptitle("Tenure, revenue, usage, equipment age vs churn", y=1.02)
fig.savefig(FIG / "f6_pairplot.png", dpi=140, bbox_inches="tight"); plt.close("all")

# ------------------------------------------------------- preprocessing
df_clean = df.drop(columns=["Customer_ID"])

# drop columns that are >80% missing or constant
miss_frac = df_clean.isna().mean()
drop_cols = miss_frac[miss_frac > 0.8].index.tolist()
const_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=True) <= 1]
for c in drop_cols + const_cols:
    if c != "churn":
        df_clean = df_clean.drop(columns=[c])
R["dropped_cols"] = drop_cols + const_cols
R["n_features_after_drop"] = int(df_clean.shape[1] - 1)

# encode object columns
object_cols = df_clean.select_dtypes(include="object").columns.tolist()
for col in object_cols:
    df_clean[col] = LabelEncoder().fit_transform(df_clean[col].astype(str))
R["encoded_cols"] = object_cols

# numeric: median impute remaining NaNs
num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    med = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(med if pd.notna(med) else 0)

X = df_clean.drop(columns=["churn"])
y = df_clean["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# ------------------------------------------------------- models
models = {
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

results = {}
probs = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(X_test)[:, 1]
    else:
        p = m.decision_function(X_test)
    pred = (p >= 0.5).astype(int)
    results[name] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, p)),
        "f1": float(f1_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
    }
    probs[name] = p
    print(name, results[name])

R["models"] = results
best = max(results, key=lambda k: results[k]["auc"])
R["best_model"] = best
print("best:", best)

# ------------------------------------------------------- business quantification (best model)
p = probs[best]
test_df = df.loc[X_test.index].copy()
test_df["score"] = p

def capture_at(frac):
    k = int(len(test_df) * frac)
    top = test_df.nlargest(k, "score")
    return {
        "k": k,
        "precision": float(top["churn"].mean()),
        "recall": float(top["churn"].sum() / test_df["churn"].sum()),
        "churners_captured": int(top["churn"].sum()),
    }

R["capture"] = {f"top{int(f*100)}pct": capture_at(f) for f in [0.05, 0.1, 0.2, 0.3]}
print(json.dumps(R["capture"], indent=1))

# expected value math (assumptions documented in slides)
arpu = float(df["rev_Mean"].mean())          # avg monthly revenue per customer
months_avg = float(df["months"].mean())
# annual value per retained customer ~ 12 * ARPU
annual_value = arpu * 12
# intervention: retention offer cost per targeted customer
cost_per_contact = 25.0      # $ assumption
save_rate = 0.30             # assumption: intervention saves 30% of targeted churners

cap = R["capture"]["top10pct"]
n_target_year = R["n_customers"] * 0.10        # top 10% of base
churners_captured_year = n_target_year * cap["precision"]
saved = churners_captured_year * save_rate
gross_value = saved * annual_value
campaign_cost = n_target_year * cost_per_contact
R["proposal_math"] = {
    "arpu_monthly": round(arpu, 2),
    "annual_value_per_customer": round(annual_value, 2),
    "top10pct_precision": round(cap["precision"], 4),
    "n_targeted": int(n_target_year),
    "churners_captured": int(round(churners_captured_year)),
    "save_rate": save_rate,
    "customers_saved": int(round(saved)),
    "gross_retained_revenue": round(gross_value, 0),
    "cost_per_contact": cost_per_contact,
    "campaign_cost": round(campaign_cost, 0),
    "net_value": round(gross_value - campaign_cost, 0),
    "roi": round((gross_value - campaign_cost) / campaign_cost, 2),
}
print(json.dumps(R["proposal_math"], indent=1))

# ------------------------------------------------------- feature importance (XGBoost gain)
xgb = models["XGBoost"]
imp = xgb.get_booster().get_score(importance_type="gain")
imp = pd.Series(imp).sort_values(ascending=False).head(20)
R["top_features"] = {k: float(v) for k, v in imp.items()}
print(imp)

imp_named_gain = {k: float(v) for k, v in imp.items()}
R["top_features_named"] = imp_named_gain
inv_gain = imp_named_gain
print(inv_gain)

# ------------------------------------------------------- figures for models
# F7: model comparison bar chart
fig, ax = plt.subplots(figsize=(7.5, 4))
names = list(results.keys())
x = np.arange(len(names)); w = 0.2
for i, met in enumerate(["accuracy", "auc", "f1"]):
    ax.bar(x + i * w, [results[n][met] for n in names], w, label=met.upper())
ax.set_xticks(x + w); ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.legend()
ax.set_title("Model comparison on held-out test set (30%)")
fig.tight_layout(); fig.savefig(FIG / "f7_models.png", dpi=160); plt.close(fig)

# F8: confusion matrix of best model
pred_best = (p >= 0.5).astype(int)
cm = confusion_matrix(y_test, pred_best)
fig, ax = plt.subplots(figsize=(4.6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred stay", "Pred churn"], yticklabels=["Actual stay", "Actual churn"])
ax.set_title(f"Confusion matrix — {best}")
fig.tight_layout(); fig.savefig(FIG / "f8_cm.png", dpi=160); plt.close(fig)

# F9: precision-recall / capture curve
order = test_df.sort_values("score", ascending=False).reset_index(drop=True)
order["cum_churn"] = order["churn"].cumsum()
total_churn = order["churn"].sum()
ks = np.linspace(0.01, 1.0, 100)
capture_curve = [order.loc[order.index < int(len(order) * k), "churn"].sum() / total_churn for k in ks]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.array(ks) * 100, np.array(capture_curve) * 100, color="#2E86AB", lw=2)
ax.plot([0, 100], [0, 100], "--", color="gray", lw=1, label="random")
for f in [0.1, 0.2]:
    ax.axvline(f * 100, color="#E4572E", ls=":", lw=1)
    ax.text(f * 100 + 1, 20, f"top {int(f*100)}%", color="#E4572E", fontsize=9)
ax.set_xlabel("Customers targeted (% of base, ranked by churn score)")
ax.set_ylabel("Share of actual churners captured (%)")
ax.set_title("Churn capture curve — who to call first")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "f9_capture.png", dpi=160); plt.close(fig)

# F10: top feature importances (gain)
imp_named = pd.Series(inv_gain).sort_values(ascending=False).head(15)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(imp_named.index, imp_named.values, color="#7A5195")
ax.set_xlabel("Gain importance")
ax.set_title(f"Top features driving churn — {best}")
fig.tight_layout(); fig.savefig(FIG / "f10_importance.png", dpi=160); plt.close(fig)

# save everything
with open(OUT / "results.json", "w") as f:
    json.dump(R, f, indent=1, default=str)

print("DONE")
print(json.dumps(R["proposal_math"], indent=1))
