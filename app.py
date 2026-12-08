
import streamlit as st
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI HEALTHCARE ASSISTANT",
    page_icon="🏥",
    layout="wide"
)

# =====================================
# DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
.main-title {
    text-align: center;
    color: #55d6be;
    font-size: 36px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #d0d9e5;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.markdown(
    '<div class="main-title">🏥 AI HEALTHCARE ASSISTANT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI + Machine Learning Healthcare Project</div>',
    unsafe_allow_html=True
)

st.write("")
st.warning(
    "Educational demonstration only. This application "
    "does not diagnose diseases or prescribe medicines. "
    "Its sample training data is synthetic and not clinically validated."
)

# =====================================
# SAMPLE ML DATA
# =====================================

training_data = [
    (["cough", "sore throat"], "respiratory-like pattern"),
    (["cough", "sneezing"], "respiratory-like pattern"),
    (["sore throat", "runny nose"], "respiratory-like pattern"),
    (["cough", "runny nose"], "respiratory-like pattern"),

    (["stomach pain", "nausea"], "digestive-like pattern"),
    (["nausea", "vomiting"], "digestive-like pattern"),
    (["stomach pain", "diarrhea"], "digestive-like pattern"),
    (["bloating", "stomach pain"], "digestive-like pattern"),

    (["headache", "tiredness"], "general symptom pattern"),
    (["fever", "tiredness"], "general symptom pattern"),
    (["body pain", "headache"], "general symptom pattern"),
    (["fever", "headache"], "general symptom pattern"),

    (["itching", "skin rash"], "skin-related pattern"),
    (["skin rash", "redness"], "skin-related pattern"),
    (["itching", "redness"], "skin-related pattern"),
    (["skin rash", "itching"], "skin-related pattern")
]

# =====================================
# TRAIN MACHINE LEARNING MODEL
# =====================================

X = [item[0] for item in training_data]
y = [item[1] for item in training_data]

encoder = MultiLabelBinarizer()
X_encoded = encoder.fit_transform(X)

model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_encoded, y)

# =====================================
# SYMPTOM SELECTION
# =====================================

st.subheader("🩺 Symptom Checker")

symptoms = [
    "fever",
    "headache",
    "cough",
    "sore throat",
    "sneezing",
    "runny nose",
    "body pain",
    "tiredness",
    "stomach pain",
    "nausea",
    "vomiting",
    "diarrhea",
    "bloating",
    "itching",
    "skin rash",
    "redness"
]

selected_symptoms = st.multiselect(
    "Select your symptoms:",
    symptoms,
    placeholder="Choose symptoms"
)

# =====================================
# EMERGENCY WARNING SIGNS
# =====================================

st.subheader("🚨 Emergency warning signs")

warning_signs = [
    "Difficulty breathing",
    "Chest pain",
    "Fainting",
    "New confusion",
    "Severe allergic reaction",
    "Severe bleeding"
]

selected_warnings = st.multiselect(
    "Select any warning signs:",
    warning_signs
)

# =====================================
# ANALYSE
# =====================================

if st.button("🔍 ANALYSE SYMPTOMS", use_container_width=True):

    if selected_warnings:

        st.error(
            "Seek emergency medical care now. "
            "Contact local emergency services. "
            "Do not wait for an ML result."
        )

    elif not selected_symptoms:

        st.warning("Please select your symptoms.")

    else:

        input_data = encoder.transform(
            [selected_symptoms]
        )

        prediction = model.predict(input_data)[0]

        st.success("Analysis completed.")

        st.subheader("🧠 ML Demonstration Result")

        st.info(
            "Demonstration category: " + prediction.title()
        )

        st.write("Selected symptoms:")

        for symptom in selected_symptoms:
            st.write("• " + symptom.title())

        st.warning(
            "This category comes from invented sample data. "
            "It is not a disease diagnosis or a clinically "
            "validated prediction."
        )

        st.subheader("💊 Medicine Information")

        st.write(
            "No personal medicine or tablet recommendation "
            "is generated. Ask a qualified doctor or pharmacist "
            "about appropriate treatment."
        )

        st.subheader("👨‍⚕️ Medical Guidance")

        st.write(
            "Consult a qualified healthcare professional "
            "if your symptoms persist, worsen or concern you."
        )

# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown("""
<center>
AI HEALTHCARE ASSISTANT

Created by LANKE PRADEEP

AI & Machine Learning Project

Educational use only
</center>
""", unsafe_allow_html=True)
