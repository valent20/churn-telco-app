import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, f1_score, precision_score, accuracy_score

CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
KOLOM_LAYANAN = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]
LAYANAN_6 = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
             "StreamingTV", "StreamingMovies"]
BINER = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"] + KOLOM_LAYANAN
KATEGORI = {
    "InternetService": ["DSL", "Fiber optic", "No"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)",
                      "Electronic check", "Mailed check"],
    "tenure_group": ["0-12", "13-24", "25-48", "49-72"],
}


def preprocess(df):
    """Tahap 3-4 notebook: cleaning, encoding, feature engineering (sama untuk training dan input form)."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df[KOLOM_LAYANAN] = df[KOLOM_LAYANAN].replace(
        {"No internet service": "No", "No phone service": "No"})
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1})
    df[BINER] = df[BINER].apply(lambda c: c.map({"Yes": 1, "No": 0}))
    df["jumlah_layanan"] = df[LAYANAN_6].sum(axis=1)
    df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=KATEGORI["tenure_group"])
    for kol, kat in KATEGORI.items():
        df[kol] = pd.Categorical(df[kol], categories=kat)
    return pd.get_dummies(df, columns=list(KATEGORI), drop_first=True)


@st.cache_resource(show_spinner="Menyiapkan model...")
def siapkan_model():
    raw = pd.read_csv(CSV).drop(columns=["customerID"])
    y = raw["Churn"].map({"Yes": 1, "No": 0})
    X = preprocess(raw.drop(columns="Churn"))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    if os.path.exists("model_rf_churn.joblib") and os.path.exists("kolom_fitur.joblib"):
        try:
            model = joblib.load("model_rf_churn.joblib")
            kolom = joblib.load("kolom_fitur.joblib")
            model.predict(X_test[kolom].head(1))
        except Exception:
            model = None
    else:
        model = None
    if model is None:  # hyperparameter terbaik dari GridSearchCV di notebook
        model = RandomForestClassifier(n_estimators=100, max_depth=8,
                                       class_weight="balanced", random_state=42)
        model.fit(X_train, y_train)
        kolom = list(X_train.columns)
    pred = model.predict(X_test[kolom])
    metrik = dict(Accuracy=accuracy_score(y_test, pred), Precision=precision_score(y_test, pred),
                  Recall=recall_score(y_test, pred), F1=f1_score(y_test, pred))
    return model, kolom, metrik


st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📡", layout="wide")
model, kolom, metrik = siapkan_model()

st.title("📡 Prediksi Churn Pelanggan Telekomunikasi")
st.caption("Random Forest (class_weight balanced) pada dataset Telco Customer Churn. "
           "Project Pembelajaran Mesin, Politeknik Caltex Riau.")

with st.sidebar:
    st.subheader("Performa model (data uji)")
    for k, v in metrik.items():
        st.metric(k, f"{v*100:.2f}%".replace(".", ","))
    st.caption("Model dipakai untuk penapisan awal retensi, bukan dasar keputusan terhadap pelanggan secara individu.")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Profil pelanggan**")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Lansia (SeniorCitizen)", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    partner = st.selectbox("Punya pasangan", ["Yes", "No"])
    dependents = st.selectbox("Punya tanggungan", ["Yes", "No"])
    tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)
with c2:
    st.markdown("**Layanan**")
    phone = st.selectbox("Layanan telepon", ["Yes", "No"])
    multi = st.selectbox("Multiple lines", ["Yes", "No"], disabled=(phone == "No"))
    internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
    tambahan = {}
    for kol in LAYANAN_6:
        tambahan[kol] = st.selectbox(kol, ["Yes", "No"], index=1, disabled=(internet == "No"))
with c3:
    st.markdown("**Kontrak dan tagihan**")
    contract = st.selectbox("Kontrak", KATEGORI["Contract"])
    paperless = st.selectbox("Tagihan tanpa kertas (Paperless)", ["Yes", "No"])
    payment = st.selectbox("Metode pembayaran", KATEGORI["PaymentMethod"])
    monthly = st.number_input("Tagihan bulanan (MonthlyCharges)", 18.0, 120.0, 70.0, step=0.5)
    total = st.number_input("Total tagihan (TotalCharges)", 0.0, 9000.0,
                            float(round(monthly * tenure, 2)), step=10.0)

if st.button("Prediksi", type="primary"):
    baris = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
             "tenure": tenure, "PhoneService": phone,
             "MultipleLines": "No" if phone == "No" else multi,
             "InternetService": internet, **{k: ("No" if internet == "No" else v) for k, v in tambahan.items()},
             "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
             "MonthlyCharges": monthly, "TotalCharges": total}
    X_baru = preprocess(pd.DataFrame([baris])).reindex(columns=kolom, fill_value=0)
    p = float(model.predict_proba(X_baru)[0, 1])
    st.divider()
    st.metric("Peluang churn", f"{p*100:.1f}%".replace(".", ","))
    st.progress(min(max(p, 0.0), 1.0))
    if p >= 0.5:
        st.error("Prediksi: **CHURN**. Pelanggan ini berisiko berhenti berlangganan; pertimbangkan penawaran retensi.")
    else:
        st.success("Prediksi: **TIDAK CHURN**. Pelanggan ini diperkirakan bertahan.")
    st.caption("Threshold klasifikasi 0,50 (sama dengan model final di laporan).")
