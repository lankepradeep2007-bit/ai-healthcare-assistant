
import streamlit as st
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

.reference-card {
    background: #17283d;
    border: 1px solid #31516d;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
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
    "Its sample ML dataset is synthetic and not clinically validated."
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

st.write("You can select just ONE symptom or more than one.")

selected_symptoms = st.multiselect(
    "Select symptom(s):",
    options=symptoms,
    key="selected_symptoms",
    placeholder="Choose a symptom"
)

if selected_symptoms:

    st.success("Your selected symptoms:")

    for symptom in selected_symptoms:
        st.write("✓ " + symptom.title())

# ==================================================
# ANALYSE SYMPTOMS
# ==================================================

st.divider()

if st.button(
    "🔍 ANALYSE SYMPTOMS",
    use_container_width=True
):

    if not selected_symptoms:

        st.warning("Please select at least one symptom.")

    else:

        input_data = encoder.transform(
            [selected_symptoms]
        )

        prediction = model.predict(input_data)[0]

        st.success("Analysis completed.")

        # ==========================================
        # ML RESULT
        # ==========================================

        st.subheader("🧠 MACHINE LEARNING RESULT")

        st.info(
            "Demonstration category: " + prediction
        )

        st.warning(
            "This is a demonstration classification using "
            "invented data. It is not a disease diagnosis "
            "or a clinically validated prediction."
        )

        # ==========================================
        # SELECTED SYMPTOMS
        # ==========================================

        st.subheader("📋 YOUR SELECTED SYMPTOMS")

        for symptom in selected_symptoms:
            st.write("• " + symptom.title())

        # ==========================================
        # MEDICINE REFERENCE
        # ==========================================

        st.divider()

        st.subheader("💊 MEDICINE REFERENCE")

        st.write(
            "General educational medicine information. "
            "These references do not determine which medicine "
            "is appropriate for you."
        )

        # FEVER, HEADACHE, BODY PAIN

        if any(s in selected_symptoms for s in [
            "fever", "headache", "body pain"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Paracetamol (Acetaminophen)</h4>
                <p><b>General use:</b> Commonly used for fever
                and pain.</p>
                <p><b>Precautions:</b> Excessive use can cause
                serious liver damage. Some combination medicines
                also contain paracetamol.</p>
                <p><b>Advice:</b> Ask a doctor or pharmacist
                whether it is suitable, particularly for
                children and teenagers.</p>
            </div>
            """, unsafe_allow_html=True)

        # ALLERGY-RELATED SYMPTOMS

        if any(s in selected_symptoms for s in [
            "sneezing", "itching", "runny nose"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Antihistamine Medicines</h4>
                <p><b>General use:</b> Some antihistamines
                are used for allergy-related symptoms.</p>
                <p><b>Precautions:</b> Some can cause
                drowsiness and interact with other medicines.</p>
                <p><b>Advice:</b> Ask a pharmacist or doctor
                about suitable options.</p>
            </div>
            """, unsafe_allow_html=True)

        # COUGH AND COLD

        if any(s in selected_symptoms for s in [
            "cough", "sore throat"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Cough and Cold Medicine Categories</h4>
                <p><b>General information:</b> Different products
                are designed for different cough symptoms.</p>
                <p><b>Precautions:</b> Ingredients and age
                restrictions vary between products.</p>
                <p><b>Advice:</b> Ask a doctor or pharmacist
                before choosing a product.</p>
            </div>
            """, unsafe_allow_html=True)

        # VOMITING AND DIARRHEA

        if any(s in selected_symptoms for s in [
            "vomiting", "diarrhea"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Oral Rehydration Solution (ORS)</h4>
                <p><b>General use:</b> Helps replace fluids
                and electrolytes lost through diarrhea
                or vomiting.</p>
                <p><b>Precautions:</b> Follow the packet's
                preparation instructions.</p>
                <p><b>Advice:</b> Seek medical assessment
                if vomiting persists or drinking is difficult.</p>
            </div>
            """, unsafe_allow_html=True)

        # STOMACH SYMPTOMS

        if any(s in selected_symptoms for s in [
            "stomach pain", "nausea", "bloating"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Digestive Health Medicine Information</h4>
                <p><b>General information:</b> Different
                digestive symptoms can have different causes.</p>
                <p><b>Precautions:</b> A medicine suitable
                for one cause may not be suitable for another.</p>
                <p><b>Advice:</b> Consult a healthcare
                professional before selecting treatment.</p>
            </div>
            """, unsafe_allow_html=True)

        # SKIN SYMPTOMS

        if any(s in selected_symptoms for s in [
            "skin rash", "redness", "itching"
        ]):

            st.markdown("""
            <div class="reference-card">
                <h4>Skin Treatment Information</h4>
                <p><b>General information:</b> Skin symptoms
                can result from allergies, irritation
                or infections.</p>
                <p><b>Precautions:</b> Different causes
                require different treatments.</p>
                <p><b>Advice:</b> Ask a healthcare professional
                to assess the cause.</p>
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
            "on this application's output. Seek urgent care "
            "for severe or rapidly worsening symptoms."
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
