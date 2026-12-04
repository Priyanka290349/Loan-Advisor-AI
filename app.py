import streamlit as st, pandas as pd, numpy as np, joblib, json, shap
import plotly.express as px, plotly.graph_objects as go

st.set_page_config(page_title="XAI Loan Advisor", page_icon="🏦", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#0f172a 0%,#1e293b 100%);}
html, body, [class*="css"] {color:#e2e8f0;}
.hero {padding:28px 32px;border-radius:20px;margin-bottom:20px;
  background:linear-gradient(135deg,#6366f1,#8b5cf6 55%,#ec4899);}
.hero h1 {color:white;margin:0;font-size:2.2rem;}
.hero p {color:#f1f5f9;margin:6px 0 0 0;font-size:1.05rem;}
.card {background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.12);
  border-radius:16px;padding:18px 22px;margin-bottom:12px;}
.big {font-size:2rem;font-weight:700;}
.ok {color:#34d399;} .bad {color:#f87171;}
.tip {background:rgba(99,102,241,0.15);border-left:4px solid #818cf8;
  padding:12px 16px;border-radius:8px;margin:8px 0;}
section[data-testid="stSidebar"] {background:#0b1220;}
</style>
""", unsafe_allow_html=True)

# ---------- Load ----------
@st.cache_resource
def load():
    art = joblib.load("data/model.joblib")
    return art["model"], art["features"], shap.TreeExplainer(art["model"])

model, FEATURES, explainer = load()
metrics = json.load(open("data/metrics.json"))
fair = json.load(open("data/fairness.json"))
imp = pd.read_csv("data/shap_importance.csv", index_col=0).iloc[:, 0]

NICE = {"no_of_dependents": "Dependents", "education": "Education", "self_employed": "Self-employed",
        "income_annum": "Annual income", "loan_amount": "Loan amount", "loan_term": "Loan term",
        "cibil_score": "CIBIL score", "residential_assets_value": "Residential assets",
        "commercial_assets_value": "Commercial assets", "luxury_assets_value": "Luxury assets",
        "bank_asset_value": "Bank assets"}

def shap_for(row_df):
    sv = explainer.shap_values(row_df)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    return sv[0]

def counterfactuals(row, top=3):
    """Search small changes to CIBIL score, loan amount and term that flip a rejection."""
    cib = np.arange(row.cibil_score, 901, 10)
    mult = np.arange(1.0, 0.44, -0.05)
    terms = np.arange(2, 21)
    c, m, t = np.meshgrid(cib, mult, terms, indexing="ij")
    grid = pd.DataFrame([row.values] * c.size, columns=FEATURES)
    grid["cibil_score"] = c.ravel()
    grid["loan_amount"] = (row.loan_amount * m.ravel()).astype(int)
    grid["loan_term"] = t.ravel()
    ok = model.predict_proba(grid[FEATURES])[:, 1] >= 0.5
    grid = grid[ok]
    if grid.empty:
        return []
    cost = (np.abs(grid.cibil_score - row.cibil_score) / 600
            + np.abs(grid.loan_amount - row.loan_amount) / row.loan_amount
            + np.abs(grid.loan_term - row.loan_term) / 20)
    best = grid.assign(cost=cost).sort_values("cost").head(40)
    out, seen = [], set()
    for _, r in best.iterrows():
        parts = []
        if r.cibil_score != row.cibil_score:
            parts.append(f"raise your CIBIL score from **{row.cibil_score:.0f}** to **{r.cibil_score:.0f}**")
        if r.loan_amount != int(row.loan_amount):
            parts.append(f"reduce the loan from **₹{row.loan_amount:,.0f}** to **₹{r.loan_amount:,.0f}**")
        if r.loan_term != row.loan_term:
            parts.append(f"change the term from **{row.loan_term:.0f}** to **{r.loan_term:.0f}** years")
        txt = " and ".join(parts)
        if txt and txt not in seen:
            seen.add(txt); out.append(txt)
        if len(out) == top:
            break
    return out

# ---------- Header ----------
st.markdown("""<div class="hero"><h1>🏦 Why Was My Loan Rejected?</h1>
<p>An Explainable AI Loan Advisor: every decision comes with reasons and a path to approval.</p></div>""",
            unsafe_allow_html=True)

# ---------- Sidebar inputs ----------
with st.sidebar:
    st.header("📝 Applicant details")
    dep = st.slider("Dependents", 0, 5, 2)
    edu = st.radio("Education", ["Graduate", "Not Graduate"], horizontal=True)
    selfemp = st.radio("Self-employed", ["No", "Yes"], horizontal=True)
    income = st.number_input("Annual income (₹)", 200_000, 10_000_000, 600_000, step=50_000)
    loan = st.number_input("Loan amount (₹)", 300_000, 40_000_000, 2_500_000, step=100_000)
    term = st.slider("Loan term (years)", 2, 20, 10)
    cibil = st.slider("CIBIL score", 300, 900, 480)
    res = st.number_input("Residential assets (₹)", 0, 30_000_000, 1_000_000, step=100_000)
    com = st.number_input("Commercial assets (₹)", 0, 20_000_000, 0, step=100_000)
    lux = st.number_input("Luxury assets (₹)", 0, 40_000_000, 1_000_000, step=100_000)
    bank = st.number_input("Bank assets (₹)", 0, 15_000_000, 500_000, step=100_000)

row = pd.Series({"no_of_dependents": dep, "education": int(edu == "Graduate"),
                 "self_employed": int(selfemp == "Yes"), "income_annum": income,
                 "loan_amount": loan, "loan_term": term, "cibil_score": cibil,
                 "residential_assets_value": res, "commercial_assets_value": com,
                 "luxury_assets_value": lux, "bank_asset_value": bank})[FEATURES]
row_df = row.to_frame().T.astype(float)

tab1, tab2, tab3, tab4 = st.tabs(["🎯 My Decision", "🌍 How the AI thinks", "⚖️ Fairness", "📘 About"])

# ---------- Tab 1 ----------
with tab1:
    prob = model.predict_proba(row_df)[0][1]
    approved = prob >= 0.5
    c1, c2 = st.columns([1, 1])
    with c1:
        cls = "ok" if approved else "bad"
        st.markdown(f"""<div class="card"><div>Decision</div>
        <div class="big {cls}">{'✅ APPROVED' if approved else '❌ REJECTED'}</div></div>""",
                    unsafe_allow_html=True)
    with c2:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100,
            number={"suffix": "%"}, title={"text": "Approval probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#818cf8"},
                   "threshold": {"line": {"color": "white", "width": 3}, "value": 50}}))
        fig.update_layout(height=230, margin=dict(t=40, b=0, l=20, r=20),
                          paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔍 Why this decision? (SHAP explanation)")
    sv = shap_for(row_df)
    df_sv = pd.DataFrame({"Feature": [NICE[f] for f in FEATURES], "Impact": sv}) \
              .sort_values("Impact")
    df_sv["Effect"] = np.where(df_sv.Impact > 0, "Helps approval", "Hurts approval")
    fig = px.bar(df_sv, x="Impact", y="Feature", orientation="h", color="Effect",
                 color_discrete_map={"Helps approval": "#34d399", "Hurts approval": "#f87171"})
    fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#e2e8f0")
    st.plotly_chart(fig, use_container_width=True)

    top = df_sv.reindex(df_sv.Impact.abs().sort_values(ascending=False).index).head(3)
    for _, r in top.iterrows():
        icon = "🟢" if r.Impact > 0 else "🔴"
        st.markdown(f"{icon} **{r.Feature}** {'helped' if r.Impact > 0 else 'hurt'} your application.")

    if not approved:
        st.subheader("💡 How to get approved (counterfactual advice)")
        tips = counterfactuals(row)
        if tips:
            for t in tips:
                st.markdown(f'<div class="tip">To get approved, {t}.</div>', unsafe_allow_html=True)
        else:
            st.info("No simple change was enough. Try improving assets or income as well.")

# ---------- Tab 2 ----------
with tab2:
    st.subheader("Which factors matter most overall?")
    d = imp.rename(index=NICE).reset_index()
    d.columns = ["Feature", "Importance"]
    fig = px.bar(d, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Purples")
    fig.update_layout(height=450, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#e2e8f0")
    st.plotly_chart(fig, use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall", f"{metrics['recall']:.1%}")

# ---------- Tab 3 ----------
with tab3:
    st.subheader("Does the AI treat groups differently?")
    for k, title in [("education", "Education"), ("self_employed", "Self-employed")]:
        d = pd.DataFrame({"Group": list(fair[k].keys()), "Approval rate": list(fair[k].values())})
        fig = px.bar(d, x="Group", y="Approval rate", title=title, color="Group")
        fig.update_layout(height=320, yaxis_tickformat=".0%", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Large gaps between groups would indicate possible bias. Here the data was built so "
               "that education and employment type do not drive approval.")

# ---------- Tab 4 ----------
with tab4:
    st.markdown("""
**Why Explainable AI?** Banks use AI to approve loans, but applicants rarely know why they were rejected.
This project makes the model transparent.

**Techniques used**
- **Random Forest**: the prediction model
- **SHAP**: explains each decision and overall feature importance
- **Counterfactual explanations**: "what is the smallest change that would flip the decision?"
- **Fairness check**: compares approval rates across groups

**Dataset**: synthetic data modelled on the public Kaggle *Loan Approval Prediction* dataset (4,269 records).
""")