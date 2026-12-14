from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="Ford Price Studio",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource
def load_assets():
    bundle = joblib.load(ARTIFACTS / "ford_price_pipeline.joblib")
    metadata = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    return bundle, metadata

bundle, meta = load_assets()
pipeline = bundle["pipeline"]
ranges = meta["ranges"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#edf3ff; --muted:#9aabc6; --panel:#111d32; --line:rgba(164,190,230,.15); }
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(30,118,255,.22), transparent 36%),
    radial-gradient(ellipse at 95% 18%, rgba(0,214,180,.12), transparent 28%),
    linear-gradient(135deg,#07111f 0%,#0a1628 52%,#081321 100%);
  color:var(--ink);
  font-family:'DM Sans',sans-serif;
}
.block-container { max-width:1180px; padding-top:2.2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif; color:#f4f7ff; }
.hero {
  padding:30px 34px; border:1px solid var(--line); border-radius:26px;
  background:linear-gradient(115deg,rgba(22,43,72,.96),rgba(13,29,49,.78));
  box-shadow:0 24px 80px rgba(0,0,0,.22); margin-bottom:24px;
}
.eyebrow { color:#71e7d0; letter-spacing:.17em; text-transform:uppercase; font-size:.72rem; font-weight:800; }
.hero-title { font-family:'Manrope',sans-serif; font-size:clamp(2rem,4vw,3.15rem); font-weight:800; line-height:1.08; margin:.55rem 0 .7rem; color:#f6f9ff; }
.hero-copy { color:#afbed4; font-size:1.02rem; max-width:720px; line-height:1.65; }
.tag {
 display:inline-block; border:1px solid rgba(113,231,208,.28); color:#9af2df;
 background:rgba(38,180,157,.09); padding:6px 11px; border-radius:999px;
 font-size:.75rem; font-weight:700; margin:12px 7px 0 0;
}
.panel {
 background:rgba(16,30,51,.82); border:1px solid var(--line); border-radius:22px;
 padding:23px 25px; box-shadow:0 16px 45px rgba(0,0,0,.15); height:100%;
}
.section-kicker { color:#75e6d2; font-size:.72rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
.panel-title { color:#f1f5ff; font-family:'Manrope',sans-serif; font-size:1.25rem; font-weight:800; margin:.3rem 0 1rem; }
div[data-testid="stMetric"] {
 background:rgba(18,38,63,.88); border:1px solid var(--line);
 border-radius:17px; padding:16px 18px;
}
div[data-testid="stMetricLabel"] { color:#a9bad2; }
div[data-testid="stMetricValue"] { color:#f7fbff; font-family:'Manrope',sans-serif; }
.stButton>button, .stFormSubmitButton>button {
 background:linear-gradient(100deg,#22cdb4,#2b8fff); color:#061525; border:0;
 border-radius:13px; padding:.78rem 1.3rem; font-weight:800; width:100%;
 box-shadow:0 10px 26px rgba(34,205,180,.16);
}
.stButton>button:hover, .stFormSubmitButton>button:hover { color:#061525; border:0; filter:brightness(1.08); }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
 background:#0c1a2d; border-color:rgba(164,190,230,.22); border-radius:11px; color:#edf3ff;
}
label, .stNumberInput label, .stSelectbox label, .stSlider label { color:#c7d5e8 !important; font-weight:600 !important; }
div[data-testid="stMarkdownContainer"] p { color:#b5c4d9; }
.result-card {
 border-radius:22px; padding:25px; border:1px solid rgba(91,231,203,.25);
 background:linear-gradient(135deg,rgba(14,89,92,.34),rgba(21,51,83,.78));
}
.price { font-family:'Manrope',sans-serif; font-size:clamp(2.3rem,5vw,3.7rem); font-weight:800; color:#8ff1dc; line-height:1.15; }
.small-muted { color:#9eafc8; font-size:.86rem; line-height:1.55; }
hr { border-color:rgba(164,190,230,.13); }
footer {visibility:hidden;}
#MainMenu {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine learning · Ford used cars</div>
  <div class="hero-title">Find your car's <span style="color:#75e6d2">estimated value.</span></div>
  <div class="hero-copy">A clean, data-driven price estimate built with a Linear Regression model trained on historical Ford listings. Tune the vehicle details and get an instant estimate in GBP.</div>
  <span class="tag">✦ Linear Regression</span>
  <span class="tag">✦ 17.8k cleaned listings</span>
  <span class="tag">✦ Instant prediction</span>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.18, .82], gap="large")

with left:
    st.markdown('<div class="panel"><div class="section-kicker">01 / Vehicle configuration</div><div class="panel-title">Tell us about the car</div>', unsafe_allow_html=True)
    with st.form("car_details"):
        c1, c2 = st.columns(2)
        with c1:
            model_name = st.selectbox("Ford model", meta["models"], index=meta["models"].index("Fiesta") if "Fiesta" in meta["models"] else 0)
            year = st.slider("Registration year", int(ranges["year"][0]), int(ranges["year"][1]), min(2018, int(ranges["year"][1])))
            transmission = st.selectbox("Transmission", meta["transmissions"], index=meta["transmissions"].index("Manual") if "Manual" in meta["transmissions"] else 0)
            fuel_type = st.selectbox("Fuel type", meta["fuel_types"], index=meta["fuel_types"].index("Petrol") if "Petrol" in meta["fuel_types"] else 0)
        with c2:
            mileage = st.number_input("Mileage (miles)", min_value=0, max_value=250000, value=30000, step=1000)
            engine_size = st.number_input("Engine size (L)", min_value=0.5, max_value=6.0, value=1.5, step=0.1, format="%.1f")
            tax = st.number_input("Annual road tax (£)", min_value=0, max_value=1000, value=145, step=5)
            mpg = st.number_input("Fuel economy (MPG)", min_value=10.0, max_value=250.0, value=50.0, step=0.5)
        submitted = st.form_submit_button("✦  Estimate car value", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel"><div class="section-kicker">02 / Your estimate</div><div class="panel-title">Prediction summary</div>', unsafe_allow_html=True)
    if submitted:
        row = pd.DataFrame([{
            "model": model_name,
            "year": year,
            "transmission": transmission,
            "mileage": mileage,
            "fuelType": fuel_type,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engine_size,
        }])[bundle["feature_columns"]]
        estimate = float(pipeline.predict(row)[0])
        st.markdown(f"""
        <div class="result-card">
          <div class="small-muted">Estimated market price</div>
          <div class="price">£{estimate:,.0f}</div>
          <div class="small-muted">Model estimate · GBP</div>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("**Vehicle snapshot**")
        st.write(f"**{year} {model_name}** · {fuel_type} · {transmission}")
        st.caption(f"{mileage:,.0f} miles  |  {engine_size:.1f}L engine  |  {mpg:.1f} MPG  |  £{tax:,.0f} annual tax")
    else:
        st.markdown("""
        <div class="result-card">
          <div class="small-muted">Your estimated price will appear here</div>
          <div class="price">£ —</div>
          <div class="small-muted">Choose the vehicle details and press the estimate button.</div>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("**What the model considers**")
        st.markdown("- Vehicle model and registration year\n- Mileage and engine size\n- Fuel type and transmission\n- MPG and annual road tax")
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")
st.markdown('<div class="section-kicker">03 / Model performance</div><div class="panel-title">A quick look under the hood</div>', unsafe_allow_html=True)
m = meta["holdout_metrics"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Test R²", f'{m["r2"]:.3f}')
m2.metric("Test MAE", f'£{m["mae"]:,.0f}')
m3.metric("Test RMSE", f'£{m["rmse"]:,.0f}')
m4.metric("Training rows", f'{meta["cleaned_rows"]:,}')

st.markdown("""
<div class="small-muted" style="margin-top:12px">
<strong>Important:</strong> This is an educational estimate based on historical Ford listings, not a guaranteed sale or valuation price. Actual value can vary with trim, condition, service history, location, options and market changes. The dataset does not include all of these factors.
</div>
""", unsafe_allow_html=True)



st.markdown("""
<hr>
<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">
 <span class="small-muted">FORD PRICE STUDIO · Built with Python & Streamlit</span>
 <span class="small-muted">Build by Meet</span>
</div>
""", unsafe_allow_html=True)
