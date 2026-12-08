
import streamlit as st
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI HEALTHCARE ASSISTANT",
    page_icon="🏥",
    layout="wide"
)

# ==================================================
# DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #ffffff;
}

.main-title {
    text-align: center;
    color: #55d6be;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #c5d1e0;
    font-size: 17px;
}

div.stButton > button {
    background: #087f8c;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #10a5a5;
    color: white;
}

.reference-card {
    background: #17283d;
    border: 1px solid #31516d;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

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
    "Educational healthcare reference only. "
    "This application cannot diagnose diseases or prescribe medicines. "
    "Its demonstration ML dataset is synthetic and not clinically validated."
)

# ==================================================
# MACHINE LEARNING TRAINING DATA
# ==================================================

training_data = [
    (["cough", "sore throat"], "Respiratory-like pattern"),
    (["cough", "sneezing"], "Respiratory-like pattern"),
    (["sore throat", "runny nose"], "Respiratory-like pattern"),
    (["cough", "runny nose"], "Respiratory-like pattern"),

    (["stomach pain", "nausea"], "Digestive-like pattern"),
    (["nausea", "vomiting"], "Digestive-like pattern"),
    (["stomach pain", "diarrhea"], "Digestive-like pattern"),
    (["bloating", "stomach pain"], "Digestive-like pattern"),

    (["headache", "tiredness"], "General symptom pattern"),
    (["fever", "tiredness"], "General symptom pattern"),
    (["body pain", "headache"], "General symptom pattern"),
    (["fever", "headache"], "General symptom pattern"),

    (["itching", "skin rash"], "Skin-related pattern"),
    (["skin rash", "redness"], "Skin-related pattern"),
    (["itching", "redness"], "Skin-related pattern"),
    (["skin rash", "itching"], "Skin-related pattern")
]

X = [item[0] for item in training_data]
y = [item[1] for item in training_data]

encoder = MultiLabelBinarizer()
X_encoded = encoder.fit_transform(X)

model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_encoded, y)

# ==================================================
# SYMPTOM LIST
# ==================================================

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

# ==================================================
# SYMPTOM SELECTION
# ==================================================

st.divider()

st.subheader("🩺 SYMPTOM CHECKER")

st.write(
    "Select one or more symptoms. "
    "Your selections will remain visible when you close the list."
)

selected_symptoms = st.multiselect(
    "Choose your symptoms:",
    options=symptoms,
    key="selected_symptoms",
    placeholder="Tap here to select multiple symptoms"
)

# Show selected symptoms separately

if selected_symptoms:
    st.success("Your selected symptoms:")

    for symptom in selected_symptoms:
        st.write("✓ " + symptom.title())

# ==================================================
# EMERGENCY WARNING SIGNS
# ==================================================

st.divider()

st.subheader("🚨 EMERGENCY WARNING SIGNS")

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
    options=warning_signs,
    key="selected_warnings",
    placeholder="Select warning signs if present"
)

# ==================================================
# ANALYSIS BUTTON
# ==================================================

st.divider()

if st.button(
    "🔍 ANALYSE SYMPTOMS",
    use_container_width=True
):

    if selected_warnings:

        st.error(
            "URGENT MEDICAL ATTENTION MAY BE NEEDED. "
            "Contact emergency services or seek emergency care now. "
            "Do not wait for an ML result."
        )

    elif not selected_symptoms:

        st.warning("Please select at least one symptom.")

    else:

        input_data = encoder.transform(
            [selected_symptoms]
        )

        prediction = model.predict(input_data)[0]

        st.success("Demonstration analysis completed.")

        st.subheader("🧠 MACHINE LEARNING RESULT")

        st.info(
            "Demonstration category: " + prediction
        )

        st.warning(
            "This is a classification demonstration using invented data. "
            "It does not identify a disease or establish a diagnosis."
        )

        # ==========================================
        # SELECTED SYMPTOMS
        # ==========================================

        st.subheader("📋 YOUR SYMPTOMS")

        for symptom in selected_symptoms:
            st.write("• " + symptom.title())

        # ==========================================
        # MEDICINE REFERENCE
        # ==========================================

        st.divider()

        st.subheader("💊 MEDICINE REFERENCE")

        st.write(
            "The following is general educational information "
            "about medicine categories. It is not a recommendation "
            "to take any particular medicine."
        )

        if any(s in selected_symptoms for s in [
            "fever", "headache", "body pain"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Paracetamol (Acetaminophen)</h4>
            <p>General reference: commonly used in healthcare
            for fever and pain.</p>
            <p><b>Important precautions:</b> Taking too much can
            cause serious liver damage. Some combination medicines
            also contain paracetamol.</p>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "A doctor or pharmacist should check whether "
                "this medicine is appropriate, particularly for "
                "children and teenagers."
            )

        if any(s in selected_symptoms for s in [
            "sneezing", "itching", "runny nose"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Antihistamine medicines</h4>
            <p>General reference: some antihistamines are used
            for allergy-related symptoms.</p>
            <p><b>Important precautions:</b> Some can cause
            drowsiness or interact with other medicines.</p>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "Ask a doctor or pharmacist about the appropriate "
                "option and age-related precautions."
            )

        if any(s in selected_symptoms for s in [
            "cough", "sore throat"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Cough and cold medicine categories</h4>
            <p>Different products are intended for different
            symptoms. There is no single suitable medicine for
            every type of cough.</p>
            <p><b>Important precautions:</b> Ingredients and
            age restrictions vary between products.</p>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "Check with a pharmacist or doctor before choosing "
                "a cough or cold product."
            )

        if any(s in selected_symptoms for s in [
            "vomiting", "diarrhea"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Oral Rehydration Solution (ORS)</h4>
            <p>General reference: ORS helps replace fluids and
            electrolytes lost through diarrhea or vomiting.</p>
            <p><b>Important:</b> Persistent vomiting, inability
            to drink or signs of dehydration need medical assessment.</p>
            </div>
            """, unsafe_allow_html=True)

        if any(s in selected_symptoms for s in [
            "stomach pain", "nausea", "bloating"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Digestive health medicines</h4>
            <p>Different causes of stomach symptoms require
            different approaches.</p>
            <p><b>Important:</b> Do not select a stomach medicine
            based only on symptoms.</p>
            </div>
            """, unsafe_allow_html=True)

        if any(s in selected_symptoms for s in [
            "skin rash", "redness"
        ]):

            st.markdown("""
            <div class="reference-card">
            <h4>Skin treatment information</h4>
            <p>Skin rashes can have different causes, including
            allergies and infections.</p>
            <p><b>Important:</b> A healthcare professional should
            assess the cause before selecting a treatment.</p>
            </div>
            """, unsafe_allow_html=True)

        # ==========================================
        # MEDICAL GUIDANCE
        # ==========================================

        st.divider()

        st.subheader("👨‍⚕️ MEDICAL GUIDANCE")

        st.write(
            "Consult a qualified healthcare professional "
            "if symptoms persist, worsen or concern you."
        )

        st.write(
            "Do not start, stop or combine medicines based "
            "on this application's output."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<center>
<h4>🏥 AI HEALTHCARE ASSISTANT</h4>
<p>Created by LANKE PRADEEP</p>
<p>AI & Machine Learning Project</p>
<p>Educational use only | Not a substitute for medical care</p>
</center>
""", unsafe_allow_html=True)
