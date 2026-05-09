import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="centered")

st.title("💳 Credit Card Fraud Detection")
st.markdown("Detect whether a transaction is **Fraudulent 🚨** or **Legitimate ✅**")

#  LOAD DATA 
df_original = pd.read_csv("creditcard.csv")  # for UI
df = df_original.copy()  # for model

# Drop unwanted column
if "Unnamed: 0" in df.columns:
    df = df.drop("Unnamed: 0", axis=1)

# Drop unnecessary columns
drop_cols = [
    'trans_date_trans_time','cc_num','first','last',
    'street','city','state','zip','dob','trans_num'
]

df = df.drop(drop_cols, axis=1)

# ------------------- ENCODING -------------------
label_encoders = {}

for col in df.select_dtypes(include=['object', 'string']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ------------------- REDUCE SIZE -------------------
df = df.sample(n=50000, random_state=42)

# ------------------- FEATURES -------------------
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# ------------------- TRAIN MODEL -------------------
with st.spinner("Training model... ⏳"):
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X, y)

st.success("Model Ready ✅")

# ------------------- UI INPUT -------------------
st.subheader("📝 Enter Transaction Details")

col1, col2 = st.columns(2)

with col1:
    amt = st.number_input("💰 Transaction Amount", min_value=0.0)
    category = st.selectbox("📂 Category", df_original['category'].unique())

with col2:
    gender = st.selectbox("👤 Gender", df_original['gender'].unique())
    city_pop = st.number_input("🏙 City Population", min_value=0)

# ------------------- PREDICTION -------------------
if st.button("🔍 Predict Transaction"):

    input_data = X.iloc[0:1].copy()

    input_data['amt'] = amt
    input_data['category'] = label_encoders['category'].transform([category])[0]
    input_data['gender'] = label_encoders['gender'].transform([gender])[0]
    input_data['city_pop'] = city_pop

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("🔎 Result")

    if prediction[0] == 1:
        st.error("🚨 Fraud Transaction Detected")
    else:
        st.success("✅ Legitimate Transaction")

    st.write(f"Fraud Probability: {probability:.2f}")

# ------------------- SIDEBAR -------------------
st.sidebar.title("📌 Project Info")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Handles Imbalanced Data")
st.sidebar.write("Built with Streamlit")

# ------------------- FOOTER -------------------
st.markdown("---")
st.caption("Built using Machine Learning + Streamlit 🚀")