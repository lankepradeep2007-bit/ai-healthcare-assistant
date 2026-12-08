
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI HEALTHCARE ASSISTANT",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PREMIUM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at top left, #193b50 0%, transparent 45%),
        linear-gradient(135deg, #081321, #101e30 55%, #081321);
    color: #f4f8fc;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101e30;
    border-right: 1px solid #31566a;
}

.main-title {
    text-align: center;
    color: #75e5d0;
    font-size: clamp(28px, 5vw, 44px);
    font-weight: 900;
    letter-spacing: 2px;
    padding: 18px 4px 4px;
    text-shadow: 0 0 24px rgba(83, 220, 194, 0.25);
}

.subtitle {
    text-align: center;
    color: #c0d1df;
    font-size: 15px;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

.gold-line {
    height: 2px;
    background: linear-gradient(90deg, transparent, #c8a75b, #65d9c4, #c8a75b, transparent);
    margin: 15px 0 25px;
}

.section-heading {
    color: #75e5d0;
    font-size: 23px;
    font-weight: 800;
    margin-top: 15px;
}

.info-card {
    background: linear-gradient(135deg, #19354c, #102338);
    border: 1px solid #427b83;
    border-radius: 17px;
    padding: 20px;
    margin: 12px 0;
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
}

.info-card h3 {
    color: #7be6d2;
}

.info-card p {
    color: #d6e2ec;
    line-height: 1.7;
}

.reference-card {
    background: linear-gradient(135deg, #1b3048, #102237);
    border: 1px solid #b99a52;
    border-radius: 15px;
    padding: 18px;
    margin: 12px 0;
    box-shadow: 0 6px 20px rgba(0,0,0,0.18);
}

.reference-card h4 {
    color: #e3c47b;
    font-size: 18px;
}

.reference-card p {
    color: #d5e1eb;
    line-height: 1.7;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(110deg, #087f8c, #20b5a5);
    color: white;
    border: 1px solid #65ddc7;
    border-radius: 13px;
    padding: 13px;
    font-size: 16px;
    font-weight: 800;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: linear-gradient(110deg, #10a5a5, #36c9b4);
    color: white;
    border-color: #e3c47b;
    transform: translateY(-2px);
}

[data-testid="stMultiSelect"] {
    background: #14263a;
    border-radius: 12px;
}

[data-testid="stMultiSelect"] > div {
    border-radius: 12px;
    border-color: #397c83;
}

[data-testid="stMetric"] {
    background: #142b40;
    border: 1px solid #427b83;
    border-radius: 14px;
    padding: 14px;
}

[data-testid="stMetricValue"] {
    color: #75e5d0;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

h1, h2, h3 {
    color: #e7f7f5;
}

hr {
    border-color: #31516d;
}

.footer {
    text-align: center;
    color: #a8bdcc;
    padding: 25px 5px;
    border-top: 1px solid #31516d;
    margin-top: 35px;
    font-size: 13px;
    line-height: 2;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="main-title">
    🏥 AI HEALTHCARE ASSISTANT
</div>

<div class="subtitle">
    SMART HEALTH EDUCATION • MACHINE LEARNING • HEALTH AWARENESS
</div>

<div class="gold-line"></div>
""", unsafe_allow_html=True)

# =====================================================
# SYMPTOM DATA
# =====================================================

symptoms = [
    "Fever",
    "Headache",
    "Cough",
    "Sore throat",
    "Sneezing",
    "Runny nose",
    "Body pain",
    "Tiredness",
    "Stomach pain",
    "Nausea",
    "Vomiting",
    "Diarrhea",
    "Bloating",
    "Itching",
    "Skin rash",
    "Redness"
]

# =====================================================
# MACHINE LEARNING DEMO DATA
# Synthetic examples for educational demonstration only
# =====================================================

training_symptoms = [
    ["Fever", "Cough", "Sore throat"],
    ["Sneezing", "Runny nose", "Cough"],
    ["Headache", "Fever", "Body pain"],
    ["Stomach pain", "Nausea", "Vomiting"],
    ["Diarrhea", "Stomach pain", "Bloating"],
    ["Nausea", "Bloating", "Stomach pain"],
    ["Itching", "Skin rash", "Redness"],
    ["Itching", "Redness"],
    ["Tiredness", "Headache"],
    ["Fever", "Tiredness", "Body pain"],
    ["Cough", "Runny nose", "Sore throat"],
    ["Skin rash", "Redness", "Itching"]
]

training_labels = [
    "Respiratory-like pattern",
    "Respiratory-like pattern",
    "General symptom pattern",
    "Digestive-like pattern",
    "Digestive-like pattern",
    "Digestive-like pattern",
    "Skin-related pattern",
    "Skin-related pattern",
    "General symptom pattern",
    "General symptom pattern",
    "Respiratory-like pattern",
    "Skin-related pattern"
]

mlb = MultiLabelBinarizer(classes=symptoms)

X_train = mlb.fit_transform(training_symptoms)

model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4
)

model.fit(X_train, training_labels)

# =====================================================
# MAIN INFORMATION
# =====================================================

st.markdown("""
<div class="info-card">
    <h3>Welcome to your AI Healthcare Assistant</h3>
    <p>
        Explore a simple machine-learning demonstration and
        educational health information. Select one or more
        symptoms to see an example of how a machine-learning
        model groups symptom patterns.
    </p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("## 🏥 AI HEALTHCARE")
    st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)

    st.markdown("### Project Information")
    st.write("**Project:** AI HEALTHCARE ASSISTANT")
    st.write("**Technology:** Python + Streamlit")
    st.write("**ML Algorithm:** Decision Tree")
    st.write("**Project Creator:** LANKE PRADEEP")

    st.markdown("---")
    st.markdown("### Navigation")

    page = st.radio(
        "Choose a section",
        [
            "Home",
            "Symptom Checker",
            "Medicine Reference",
            "About Project"
        ]
    )

# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown('<div class="section-heading">✨ Dashboard Overview</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Technology", "AI + ML")

    with col2:
        st.metric("Algorithm", "Decision Tree")

    with col3:
        st.metric("Symptoms", len(symptoms))

    st.markdown("""
    <div class="info-card">
        <h3>🔍 Symptom Checker</h3>
        <p>
            Select one or more symptoms and explore the
            educational machine-learning demonstration.
        </p>
    </div>

    <div class="info-card">
        <h3>💊 Medicine Reference</h3>
        <p>
            Read general educational information about
            common medicine categories and their precautions.
        </p>
    </div>

    <div class="info-card">
        <h3>🤖 Machine Learning</h3>
        <p>
            A Decision Tree model demonstrates how selected
            symptoms can be grouped into broad patterns.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "This project is for educational purposes only. "
        "It does not diagnose diseases or recommend treatment."
    )

# =====================================================
# SYMPTOM CHECKER
# =====================================================

elif page == "Symptom Checker":

    st.markdown('<div class="section-heading">🔍 Symptom Checker</div>',
                unsafe_allow_html=True)

    st.write(
        "Select one symptom or multiple symptoms from the list."
    )

    selected_symptoms = st.multiselect(
        "Choose your symptoms",
        options=symptoms,
        key="selected_symptoms",
        placeholder="Select one or more symptoms..."
    )

    if selected_symptoms:
        st.markdown("### Selected Symptoms")

        cols = st.columns(3)

        for index, symptom in enumerate(selected_symptoms):
            with cols[index % 3]:
                st.success(f"✓ {symptom}")

    if st.button("Analyze Symptom Pattern"):

        if not selected_symptoms:
            st.warning("Please select at least one symptom.")

        else:
            input_data = mlb.transform([selected_symptoms])

            prediction = model.predict(input_data)[0]

            st.markdown('<div class="gold-line"></div>',
                        unsafe_allow_html=True)

            st.markdown("### 🤖 ML Demonstration Result")

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{prediction}</h3>
                    <p>
                        This is a broad pattern generated by a
                        Decision Tree trained on synthetic examples.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("**Selected symptoms:**")

            st.write(", ".join(selected_symptoms))

            st.info(
                "Important: This result is not a medical diagnosis. "
                "The training examples are synthetic and have not "
                "been clinically validated. A real health condition "
                "cannot be identified from this demonstration."
            )

            st.warning(
                "If you are concerned about your health, speak with "
                "a parent or guardian and a qualified healthcare "
                "professional. Do not use this demonstration to "
                "decide which medicine to take."
            )

# =====================================================
# MEDICINE REFERENCE
# =====================================================

elif page == "Medicine Reference":

    st.markdown('<div class="section-heading">💊 Medicine Reference</div>',
                unsafe_allow_html=True)

    st.write(
        "General educational information about medicine categories. "
        "These are not personal treatment recommendations."
    )

    medicine_data = [
        (
            "Paracetamol",
            "A commonly used medicine category for pain and fever.",
            "It can have risks, including liver harm if used incorrectly. "
            "A healthcare professional or pharmacist should check whether "
            "it is appropriate."
        ),
        (
            "Antihistamines",
            "A category of medicines used for some allergy symptoms.",
            "Some can cause drowsiness and may not be suitable for everyone. "
            "Ask a qualified pharmacist or doctor before use."
        ),
        (
            "Cough and Cold Medicines",
            "Different products are designed for different cough or cold symptoms.",
            "Products may contain several ingredients. Check with a pharmacist "
            "or doctor, especially before combining products."
        ),
        (
            "Oral Rehydration Solution (ORS)",
            "A solution used to help replace water and salts lost through "
            "diarrhea or vomiting.",
            "A healthcare professional can explain when it is appropriate "
            "and how to use a suitable product."
        ),
        (
            "Digestive Health Medicines",
            "Different medicine categories are used for different digestive "
            "complaints.",
            "Stomach symptoms can have many causes. A pharmacist or doctor "
            "can help identify appropriate next steps."
        ),
        (
            "Skin Treatment Categories",
            "Some products are designed for particular types of skin irritation.",
            "Rashes and itching can have different causes. Do not assume that "
            "one cream or treatment is suitable for every skin problem."
        )
    ]

    for name, description, precautions in medicine_data:

        st.markdown(
            f"""
            <div class="reference-card">
                <h4>💊 {name}</h4>
                <p><b>General information:</b> {description}</p>
                <p><b>Precautions:</b> {precautions}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.warning(
        "This reference is for learning only. It does not tell you "
        "which medicine to take. Do not start, stop, combine or use "
        "medicines based on this app. Involve a parent or guardian "
        "and consult a qualified doctor or pharmacist."
    )

# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown('<div class="section-heading">ℹ️ About Project</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3>AI HEALTHCARE ASSISTANT</h3>
        <p>
            AI Healthcare Assistant is an educational Artificial
            Intelligence and Machine Learning project developed
            using Python and Streamlit.
        </p>
        <p>
            It demonstrates symptom selection, a basic Decision
            Tree classification model, and general healthcare
            information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🛠️ Technologies Used")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- Pandas")
    st.write("- NumPy")
    st.write("- Scikit-learn")
    st.write("- Machine Learning")

    st.markdown("### 👨‍💻 Developer")

    st.success("LANKE PRADEEP")

    st.write("Artificial Intelligence and Machine Learning Project")

    st.info(
        "The machine-learning examples are synthetic educational "
        "examples, not a clinically validated healthcare system."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="gold-line"></div>

<div class="footer">
    <b>AI HEALTHCARE ASSISTANT</b><br>
    Created by LANKE PRADEEP<br>
    AI & Machine Learning Project<br>
    Educational Use Only
</div>
""", unsafe_allow_html=True)
