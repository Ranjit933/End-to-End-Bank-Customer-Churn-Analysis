import pickle
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "churn_model.pkl"

FEATURE_ORDER = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(120deg, #1e3c72 0%, #2a5298 50%, #6a3de8 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(42, 82, 152, 0.35);
    }
    .hero h1 { margin: 0; font-size: 2.2rem; color: white; }
    .hero p  { margin: .4rem 0 0 0; font-size: 1.05rem; opacity: .92; color: white; }

    .risk-badge {
        display: inline-block;
        padding: .45rem 1.1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.05rem;
        color: white;
    }
    .low    { background: #2ecc71; }
    .medium { background: #f39c12; }
    .high   { background: #e74c3c; }

    .card {
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: .7rem;
    }
    .card b { font-size: 1.02rem; }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: .8rem 1rem;
        border-radius: 14px;
    }
    .footer { text-align: center; opacity: .6; font-size: .85rem; margin-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


try:
    model = load_model()
except FileNotFoundError:
    st.error(
        f"Model file not found: `{MODEL_PATH.name}`. "
        "Put `churn_model.pkl` in the same folder as `app.py`."
    )
    st.stop()
except Exception as e:
    st.error(
        "The model could not be loaded. This usually means the library versions "
        "(scikit-learn, xgboost, imbalanced-learn) differ from the ones used for training."
    )
    st.exception(e)
    st.stop()

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def risk_level(p: float):
    if p < 0.30:
        return "Low risk", "low", "#2ecc71"
    if p < 0.60:
        return "Medium risk", "medium", "#f39c12"
    return "High risk", "high", "#e74c3c"


def make_gauge(p: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%", "font": {"size": 46}},
            title={"text": "Churn probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color, "thickness": 0.28},
                "steps": [
                    {"range": [0, 30], "color": "rgba(46, 204, 113, 0.25)"},
                    {"range": [30, 60], "color": "rgba(243, 156, 18, 0.25)"},
                    {"range": [60, 100], "color": "rgba(231, 76, 60, 0.25)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=20, r=20, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def risk_factors(row: dict):
    """Rule-based notes drawn from the EDA findings in the notebook."""
    notes = []
    if row["Geography"] == "Germany":
        notes.append(("🌍", "Customer is in <b>Germany</b>: churn was about 32% there, versus about 16% in France and Spain."))
    if row["IsActiveMember"] == 0:
        notes.append(("😴", "Customer is <b>not an active member</b>: inactive customers churned more often."))
    if row["Age"] >= 40:
        notes.append(("🎂", "Customer is <b>40 or older</b>: churners skewed older (typically mid-40s)."))
    if row["NumOfProducts"] >= 3:
        notes.append(("📦", "Customer holds <b>3–4 products</b>: in the data, almost all of these customers left."))
    elif row["NumOfProducts"] == 1:
        notes.append(("📦", "Customer has <b>only 1 product</b>: customers with 2 products were the most likely to stay."))
    if row["Balance"] >= 100000:
        notes.append(("💰", "Customer has a <b>high balance</b>: higher balances were linked to more churn, so more value is at risk."))
    return notes


def retention_actions(level: str):
    if level == "low":
        return [
            "Keep the relationship healthy with regular, light-touch engagement.",
            "Consider offering a second product to deepen the relationship.",
        ]
    if level == "medium":
        return [
            "Run a short check-in survey or satisfaction call.",
            "Offer a personalised product bundle or a loyalty benefit.",
            "Encourage app or account activity with targeted reminders.",
        ]
    return [
        "Escalate to a relationship manager for a personal call.",
        "Prepare a tailored retention offer (fee waiver, better rate, bundle).",
        "Ask about pain points and follow up within a week.",
    ]


# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🏦 Bank Customer Churn Predictor</h1>
        <p>Enter a customer's details in the sidebar to estimate how likely they are to leave the bank.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sidebar: customer inputs
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("👤 Customer details")
    with st.form("customer_form"):
        geography = st.selectbox("Country", ["France", "Germany", "Spain"])
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        age = st.slider("Age", 18, 92, 40)
        credit_score = st.slider("Credit score", 350, 850, 650)
        tenure = st.slider("Tenure (years with bank)", 0, 10, 5)
        balance = st.number_input(
            "Account balance", min_value=0.0, max_value=250000.0,
            value=75000.0, step=1000.0,
        )
        salary = st.number_input(
            "Estimated salary", min_value=0.0, max_value=200000.0,
            value=100000.0, step=1000.0,
        )
        num_products = st.select_slider("Number of products", options=[1, 2, 3, 4], value=2)
        has_card = st.toggle("Has credit card", value=True)
        is_active = st.toggle("Is active member", value=True)
        submitted = st.form_submit_button("🔮 Predict churn risk")

if submitted:
    customer = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_card),
        "IsActiveMember": int(is_active),
        "EstimatedSalary": salary,
    }
    input_df = pd.DataFrame([customer])[FEATURE_ORDER]
    probability = float(model.predict_proba(input_df)[0][1])
    st.session_state["result"] = {"customer": customer, "probability": probability}

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_pred, tab_insights, tab_about = st.tabs(
    ["🔮 Prediction", "📊 Data & model insights", "ℹ️ About"]
)

# ---- Prediction tab --------------------------------------------------------
with tab_pred:
    result = st.session_state.get("result")

    if result is None:
        st.info("👈 Fill in the customer details in the sidebar and click **Predict churn risk**.")
    else:
        customer = result["customer"]
        prob = result["probability"]
        label, css, color = risk_level(prob)

        left, right = st.columns([1.1, 1])

        with left:
            st.plotly_chart(make_gauge(prob, color))
            st.markdown(
                f'<div style="text-align:center">'
                f'<span class="risk-badge {css}">{label}</span></div>',
                unsafe_allow_html=True,
            )

        with right:
            st.subheader("Customer summary")
            m1, m2 = st.columns(2)
            m1.metric("Country", customer["Geography"])
            m2.metric("Age", customer["Age"])
            m3, m4 = st.columns(2)
            m3.metric("Products", customer["NumOfProducts"])
            m4.metric("Active member", "Yes" if customer["IsActiveMember"] else "No")
            m5, m6 = st.columns(2)
            m5.metric("Balance", f"{customer['Balance']:,.0f}")
            m6.metric("Credit score", customer["CreditScore"])

        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("⚠️ Factors to note")
            factors = risk_factors(customer)
            if factors:
                for icon, text in factors:
                    st.markdown(f'<div class="card">{icon} {text}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="card">✅ None of the main risk patterns found in the data apply to this customer.</div>',
                    unsafe_allow_html=True,
                )
        with c2:
            st.subheader("🎯 Suggested actions")
            for action in retention_actions(css):
                st.markdown(f'<div class="card">• {action}</div>', unsafe_allow_html=True)

        st.caption(
            "Factors above come from patterns in the training data (exploratory analysis), "
            "not from the model's internal reasoning."
        )

# ---- Insights tab ----------------------------------------------------------
with tab_insights:
    st.subheader("Who churns in the training data?")
    st.caption("Churn rates from the 10,000-customer dataset used to build the model.")

    col_a, col_b = st.columns(2)

    with col_a:
        geo = pd.DataFrame({
            "Country": ["France", "Germany", "Spain"],
            "Churn rate (%)": [16.15, 32.44, 16.67],
        })
        fig_geo = go.Figure(go.Bar(
            x=geo["Country"], y=geo["Churn rate (%)"],
            marker_color=["#3498db", "#e74c3c", "#3498db"],
            text=geo["Churn rate (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        ))
        fig_geo.update_layout(
            title="Churn rate by country", height=340,
            yaxis_title="Churn rate (%)", yaxis_range=[0, 40],
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_geo)

    with col_b:
        gen = pd.DataFrame({
            "Gender": ["Female", "Male"],
            "Churn rate (%)": [25.07, 16.46],
        })
        fig_gen = go.Figure(go.Bar(
            x=gen["Gender"], y=gen["Churn rate (%)"],
            marker_color=["#9b59b6", "#3498db"],
            text=gen["Churn rate (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        ))
        fig_gen.update_layout(
            title="Churn rate by gender", height=340,
            yaxis_title="Churn rate (%)", yaxis_range=[0, 40],
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gen)

    st.subheader("Model comparison (test set, churn class)")
    metrics = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Decision Tree", "SVM", "Random Forest", "XGBoost"],
            "Accuracy": [0.707, 0.770, 0.769, 0.836, 0.850],
            "Precision": [0.377, 0.458, 0.456, 0.595, 0.641],
            "Recall": [0.673, 0.712, 0.682, 0.606, 0.599],
            "F1": [0.483, 0.557, 0.547, 0.600, 0.619],
        }
    )
    st.table(metrics.set_index("Model"))
    st.caption("This app uses the XGBoost model, which had the best accuracy, precision and F1.")

# ---- About tab -------------------------------------------------------------
with tab_about:
    st.subheader("About this app")
    st.markdown(
        """
        **What it does:** estimates the probability that a bank customer will leave,
        using an XGBoost pipeline trained on the public *Churn_Modelling* dataset
        (10,000 customers in France, Germany and Spain).

        **Pipeline:** MinMax scaling and one-hot encoding, SMOTE oversampling on the
        training data only, then an XGBoost classifier.

        **How to read the result**
        - The risk bands (below 30%, 30–60%, above 60%) are simple guides, not calibrated cut-offs.
        - Because the model was trained with SMOTE, its probabilities tend to read higher than
          the real-world churn rate (about 20% in this data). Use them to rank customers rather
          than as exact percentages.
        - At the default threshold the model catches roughly 60% of churners (recall about 0.60),
          so it will miss some.

        **Fairness note:** the model uses gender and country as inputs. Be careful before using
        those factors to make decisions about individual customers.
        """
    )

st.markdown(
    '<div class="footer">Built with Streamlit · XGBoost · scikit-learn</div>',
    unsafe_allow_html=True,
)