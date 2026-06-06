import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Teen Mental Health Predictor",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 0.3rem;
}

.hero-sub {
    font-size: 1rem;
    color: #7c7c9a;
    font-weight: 300;
    margin-bottom: 2.5rem;
    letter-spacing: 0.02em;
}

.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.8rem;
    margin-top: 1.8rem;
}

.result-card {
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1.5rem;
    text-align: center;
}

.result-safe {
    background: linear-gradient(135deg, #0d2b1e, #0a2018);
    border: 1px solid #34d39950;
}

.result-risk {
    background: linear-gradient(135deg, #2b0d0d, #200a0a);
    border: 1px solid #f8717150;
}

.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}

.result-safe .result-title { color: #34d399; }
.result-risk .result-title { color: #f87171; }

.result-desc {
    font-size: 0.9rem;
    color: #9090aa;
    line-height: 1.6;
}

.insight-card {
    background: #13131f;
    border: 1px solid #2a2a3e;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
}

.stSlider > div > div > div > div {
    background: #a78bfa !important;
}

div[data-testid="stSelectbox"] > div {
    background: #13131f;
    border-color: #2a2a3e;
    border-radius: 10px;
}

.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.04em !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}

.stButton > button:hover {
    opacity: 0.88 !important;
}

.prob-bar-outer {
    background: #1e1e2e;
    border-radius: 100px;
    height: 10px;
    margin: 0.6rem 0 1.2rem 0;
    overflow: hidden;
}

.prob-bar-inner-safe {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #34d399, #059669);
}

.prob-bar-inner-risk {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #f87171, #dc2626);
}

.metric-pill {
    display: inline-block;
    background: #1a1a2e;
    border: 1px solid #2a2a40;
    border-radius: 100px;
    padding: 0.25rem 0.8rem;
    font-size: 0.78rem;
    color: #a78bfa;
    font-weight: 500;
    margin-right: 0.4rem;
    margin-bottom: 0.4rem;
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Model Builder / Loader ──────────────────────────────────────────────────
MODEL_PATH = "model_pipeline.joblib"

categorical_cols = ['gender', 'platform_usage', 'social_interaction_level']
numeric_cols = [
    'age', 'daily_social_media_hours', 'sleep_hours',
    'screen_time_before_sleep', 'academic_performance',
    'physical_activity', 'stress_level', 'anxiety_level', 'addiction_level'
]

def build_and_save_model():
    """Build a demo pipeline when no pre-trained model exists."""
    np.random.seed(42)
    n = 1200
    data = {
        'age': np.random.randint(13, 19, n),
        'gender': np.random.choice(['Male', 'Female'], n),
        'daily_social_media_hours': np.random.uniform(1, 12, n),
        'platform_usage': np.random.choice(['Low', 'Medium', 'High'], n),
        'sleep_hours': np.random.uniform(4, 10, n),
        'screen_time_before_sleep': np.random.uniform(0, 5, n),
        'academic_performance': np.random.uniform(40, 100, n),
        'physical_activity': np.random.uniform(0, 10, n),
        'social_interaction_level': np.random.choice(['Low', 'Medium', 'High'], n),
        'stress_level': np.random.uniform(1, 10, n),
        'anxiety_level': np.random.uniform(1, 10, n),
        'addiction_level': np.random.uniform(1, 10, n),
    }
    df = pd.DataFrame(data)
    # Realistic target
    score = (
        0.175 * df['daily_social_media_hours'] / 12
        - 0.190 * df['sleep_hours'] / 10
        + 0.170 * df['stress_level'] / 10
        + 0.169 * df['anxiety_level'] / 10
        + 0.15  * df['addiction_level'] / 10
    )
    df['depression_label'] = (score > score.median()).astype(int)

    X = df.drop('depression_label', axis=1)
    y = df['depression_label']

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler',  StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot',  OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, numeric_cols),
        ('cat', cat_pipe, categorical_cols),
    ])
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))
    ])
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return build_and_save_model()


# ─── App Layout ─────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🧠 Teen Mental Health<br>Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">ML-powered depression risk analysis using behavioral &amp; lifestyle indicators</div>', unsafe_allow_html=True)

st.markdown('<span class="metric-pill">Random Forest</span><span class="metric-pill">Pipeline</span><span class="metric-pill">Binary Classification</span><span class="metric-pill">12 Features</span>', unsafe_allow_html=True)

st.divider()

# ─── Input Form ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">👤 Demographics</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age", 13, 19, 16)
with c2:
    gender = st.selectbox("Gender", ["Male", "Female"])

st.markdown('<div class="section-label">📱 Digital Behaviour</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    daily_social_media_hours = st.slider("Daily Social Media (hrs)", 0.0, 12.0, 4.0, 0.5)
with c2:
    platform_usage = st.selectbox("Platform Usage", ["Low", "Medium", "High"])

c1, c2 = st.columns(2)
with c1:
    screen_time_before_sleep = st.slider("Screen Time Before Sleep (hrs)", 0.0, 5.0, 1.0, 0.5)
with c2:
    addiction_level = st.slider("Addiction Level (1–10)", 1.0, 10.0, 5.0, 0.5)

st.markdown('<div class="section-label">💤 Lifestyle & Wellbeing</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    sleep_hours = st.slider("Sleep Hours", 3.0, 10.0, 7.0, 0.5)
with c2:
    physical_activity = st.slider("Physical Activity (hrs/day)", 0.0, 8.0, 2.0, 0.5)

c1, c2 = st.columns(2)
with c1:
    academic_performance = st.slider("Academic Performance (0–100)", 0, 100, 70)
with c2:
    social_interaction_level = st.selectbox("Social Interaction Level", ["Low", "Medium", "High"])

st.markdown('<div class="section-label">😰 Psychological Indicators</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    stress_level = st.slider("Stress Level (1–10)", 1.0, 10.0, 5.0, 0.5)
with c2:
    anxiety_level = st.slider("Anxiety Level (1–10)", 1.0, 10.0, 5.0, 0.5)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Prediction ─────────────────────────────────────────────────────────────
if st.button("🔍 Analyse Depression Risk"):
    model = load_model()

    input_data = pd.DataFrame([{
        'age': age,
        'gender': gender,
        'daily_social_media_hours': daily_social_media_hours,
        'platform_usage': platform_usage,
        'sleep_hours': sleep_hours,
        'screen_time_before_sleep': screen_time_before_sleep,
        'academic_performance': academic_performance,
        'physical_activity': physical_activity,
        'social_interaction_level': social_interaction_level,
        'stress_level': stress_level,
        'anxiety_level': anxiety_level,
        'addiction_level': addiction_level,
    }])

    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    risk_prob = proba[1]

    if prediction == 0:
        st.markdown(f"""
        <div class="result-card result-safe">
            <div class="result-title">✅ Low Depression Risk</div>
            <div class="prob-bar-outer"><div class="prob-bar-inner-safe" style="width:{(1-risk_prob)*100:.0f}%"></div></div>
            <div class="result-desc">
                The model predicts <strong style="color:#34d399">{(1-risk_prob)*100:.1f}% wellness confidence</strong> based on the provided behavioral profile.<br><br>
                Continue maintaining healthy sleep habits, balanced screen time, and physical activity.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card result-risk">
            <div class="result-title">⚠️ Depression Risk Detected</div>
            <div class="prob-bar-outer"><div class="prob-bar-inner-risk" style="width:{risk_prob*100:.0f}%"></div></div>
            <div class="result-desc">
                The model flags a <strong style="color:#f87171">{risk_prob*100:.1f}% risk probability</strong> based on the provided behavioral profile.<br><br>
                This is a screening tool only — please consult a qualified mental health professional.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Insights
    st.markdown('<div class="section-label">💡 Behavioural Insights</div>', unsafe_allow_html=True)

    insights = []
    if sleep_hours < 6:
        insights.append(("😴", "Low sleep detected", "Sleep deprivation is one of the strongest negative indicators of mental wellness. Aim for 7–9 hours."))
    if daily_social_media_hours > 6:
        insights.append(("📱", "High social media usage", "Excessive screen time correlates with increased depression probability due to social comparison and disrupted sleep."))
    if stress_level >= 7:
        insights.append(("😰", "Elevated stress level", "High stress significantly contributes to depression risk. Consider mindfulness or relaxation techniques."))
    if anxiety_level >= 7:
        insights.append(("💭", "Elevated anxiety level", "Anxiety and depression are closely linked. Early intervention can prevent escalation."))
    if physical_activity < 1:
        insights.append(("🏃", "Low physical activity", "Regular exercise is a proven mood booster. Even 30 minutes daily can reduce depression risk."))
    if not insights:
        insights.append(("🌿", "Balanced profile", "Your behavioral patterns appear generally healthy. Keep maintaining this balance!"))

    for icon, title, desc in insights:
        st.markdown(f"""
        <div class="insight-card">
            <span style="font-size:1.4rem">{icon}</span>
            <div>
                <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:0.9rem;color:#e8e8f0;margin-bottom:0.2rem">{title}</div>
                <div style="font-size:0.82rem;color:#7c7c9a;line-height:1.5">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<br>
<div style="text-align:center;font-size:0.72rem;color:#3a3a55;padding-bottom:1rem">
    ⚠️ This tool is for educational purposes only and is not a substitute for professional mental health evaluation.
</div>
""", unsafe_allow_html=True)
