
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

import config

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title = "Network Intrusion Detector",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Styling ────────────────────────────────────────────────────
st.markdown("""
<style>
  h1 { color: #1565C0; }
  h2 { color: #1976D2; }
  .pred-box {
    padding: 12px 18px; border-radius: 8px;
    font-size: 1rem; font-family: monospace;
    margin: 6px 0; border-left: 5px solid #ccc;
    background: #f8f9fa;
  }
  .benign   { border-left-color: #4CAF50; background: #F1F8E9; }
  .attack   { border-left-color: #F44336; background: #FBE9E7; }
  .medium   { border-left-color: #FF9800; background: #FFF3E0; }
</style>
""", unsafe_allow_html=True)

# ── Class config ───────────────────────────────────────────────
CLASS_INFO = {
    "BENIGN":              {"emoji": "🟢", "severity": "Normal",   "css": "benign"},
    "Botnet - Attempted":  {"emoji": "🟡", "severity": "Medium",   "css": "medium"},
    "Botnet":              {"emoji": "🟣", "severity": "High",     "css": "attack"},
    "Portscan":            {"emoji": "🟠", "severity": "Medium",   "css": "medium"},
    "DDoS":                {"emoji": "🔴", "severity": "Critical", "css": "attack"},
}


# ── Load model + label encoder ─────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts(model_choice):
    path = config.RF_MODEL_PATH if model_choice == "Random Forest" else config.LR_MODEL_PATH
    if not os.path.exists(path):
        return None, None
    model = joblib.load(path)
    # Rebuild LabelEncoder from cleaned data
    if not os.path.exists(config.CLEANED_DATA_PATH):
        return model, None
    df = pd.read_csv(config.CLEANED_DATA_PATH, usecols=[config.TARGET_COLUMN])
    le = LabelEncoder()
    le.fit(df[config.TARGET_COLUMN])
    return model, le


# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.title(" Settings")
    st.markdown("---")

    model_choice = st.selectbox(
        "🤖 Choose Model",
        ["Random Forest", "Logistic Regression"],
        help="Random Forest is generally more accurate."
    )

    st.markdown("---")
    st.markdown("###  Instructions")
    st.markdown("""
1. Upload a CSV file of network traffic  
2. It must have the same columns as **friday.csv**  
3. Do NOT include the Label column  
4. Click **Predict Attack Types**  
5. See exact class per row  
6. Download results as CSV  
    """)

    st.markdown("---")
    st.markdown("###  Classes")
    for cls, info in CLASS_INFO.items():
        st.markdown(f"{info['emoji']} **{cls}** — {info['severity']}")

    st.markdown("---")
    st.caption("friday.csv | Multi-Class IDS")


# ── Main Page ──────────────────────────────────────────────────
st.title("🛡️ Network Intrusion Detection System")
st.markdown("**Multi-Class Classifier | friday.csv | BENIGN · Botnet · Botnet-Attempted · Portscan · DDoS**")
st.markdown("---")

# Model status
model, label_encoder = load_artifacts(model_choice)

c1, c2, c3 = st.columns(3)
with c1:
    if model is not None:
        st.success(f" {model_choice} ready")
    else:
        st.error(" Model not found — run main.py first")
with c2:
    if label_encoder is not None:
        st.success(f" {len(label_encoder.classes_)} classes loaded")
    else:
        st.warning(" Label encoder missing")
with c3:
    st.info("📡 Ready to predict")

st.markdown("---")

# ── File Upload ────────────────────────────────────────────────
st.markdown("##  Upload Network Traffic CSV")
st.info("Upload a CSV with the same feature columns as friday.csv (without the Label column).")

uploaded = st.file_uploader("Drop your CSV here", type=["csv"])

# Sample data button
use_sample = st.button(" Use Sample Data (from cleaned_data.csv)")

df_to_predict = None

if use_sample:
    if os.path.exists(config.CLEANED_DATA_PATH):
        raw = pd.read_csv(config.CLEANED_DATA_PATH, nrows=15)
        drop = [c for c in [config.TARGET_COLUMN, "Label_Encoded"] if c in raw.columns]
        df_to_predict = raw.drop(columns=drop)
        st.success(" Sample data loaded (15 rows from cleaned_data.csv)")
        st.dataframe(df_to_predict.head(), use_container_width=True)
    else:
        st.warning("cleaned_data.csv not found. Run main.py first.")

if uploaded is not None:
    try:
        df_up = pd.read_csv(uploaded)
        # Remove label columns if accidentally included
        drop = [c for c in [config.TARGET_COLUMN, "Label_Encoded"] if c in df_up.columns]
        if drop:
            st.info(f"Removed label columns from input: {drop}")
            df_up = df_up.drop(columns=drop)
        st.success(f" Uploaded: {uploaded.name} — {len(df_up):,} rows, {df_up.shape[1]} columns")
        with st.expander(" Preview"):
            st.dataframe(df_up.head(10), use_container_width=True)
        df_to_predict = df_up
    except Exception as e:
        st.error(f" Could not read file: {e}")

# ── Prediction ─────────────────────────────────────────────────
st.markdown("---")

if df_to_predict is not None and model is not None and label_encoder is not None:
    if st.button(" Predict Attack Types", type="primary", use_container_width=True):
        with st.spinner("Analysing traffic..."):
            try:
                X = df_to_predict.select_dtypes(include=[np.number])
                X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

                # Handle feature count mismatch
                expected = model.n_features_in_
                current  = X.shape[1]
                if current != expected:
                    st.warning(
                        f"Feature mismatch: model expects {expected}, "
                        f"got {current}. Adjusting automatically."
                    )
                    if current < expected:
                        pad = pd.DataFrame(np.zeros((len(X), expected - current)))
                        X = pd.concat([X.reset_index(drop=True), pad], axis=1)
                    else:
                        X = X.iloc[:, :expected]

                preds_int    = model.predict(X)
                preds_labels = label_encoder.inverse_transform(preds_int)

                # Results table
                results = df_to_predict.copy().reset_index(drop=True)
                results[" Predicted Class"] = preds_labels
                results["Severity"] = [CLASS_INFO.get(p, {}).get("severity", "?")
                                       for p in preds_labels]
                results["Emoji"]    = [CLASS_INFO.get(p, {}).get("emoji", "❓")
                                       for p in preds_labels]

                st.markdown("###  Prediction Results")
                st.dataframe(
                    results[[" Predicted Class", "Severity", "Emoji"]],
                    use_container_width=True, height=350
                )

                # Summary metrics
                st.markdown("### Summary")
                counts = pd.Series(preds_labels).value_counts()
                total  = len(preds_labels)
                cols   = st.columns(min(len(counts), 5))
                for i, (cls, cnt) in enumerate(counts.items()):
                    info = CLASS_INFO.get(cls, {"emoji": "❓", "severity": "?"})
                    with cols[i % len(cols)]:
                        st.metric(
                            label = f"{info['emoji']} {cls}",
                            value = f"{cnt:,}",
                            delta = f"{cnt/total*100:.1f}%"
                        )

                # Per-row preview (first 10)
                st.markdown("###  Row-by-Row (first 10)")
                for i, pred in enumerate(preds_labels[:10]):
                    info = CLASS_INFO.get(pred, {"emoji": "❓", "severity": "?", "css": ""})
                    st.markdown(
                        f'<div class="pred-box {info["css"]}">'
                        f'<b>Row {i+1:>3}</b> &nbsp;|&nbsp; '
                        f'{info["emoji"]} &nbsp;<b>{pred}</b> &nbsp;|&nbsp; '
                        f'Severity: <b>{info["severity"]}</b>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                # Download
                st.markdown("---")
                csv_out = results[["Predicted Class", "Severity"]].to_csv(index=False)
                st.download_button(
                    " Download Predictions CSV",
                    data      = csv_out,
                    file_name = "predictions.csv",
                    mime      = "text/csv",
                    use_container_width = True
                )

                st.success(f" Done! Classified {total:,} rows using {model_choice}.")

            except Exception as e:
                st.error(f" Prediction failed: {e}")
                st.exception(e)

elif df_to_predict is not None:
    st.error(" Model not found. Run `python main.py` first.")

