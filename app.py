
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="IPC Section Predictor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0

# ==========================================
# FILE CHECK
# ==========================================

MODEL_PATH = Path("ipc_model.pkl")
DATA_PATH = Path("data/ipc_dataset.csv")

if not MODEL_PATH.exists():
    st.error("Model not found. Please run train.py first.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Dataset not found. Please check data folder.")
    st.stop()

# ==========================================
# LOAD MODEL AND DATASET
# ==========================================

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

# ==========================================
# IPC SECTION DETAILS
# ==========================================

ipc_details = {
    "379": {
        "name": "Theft",
        "description": "Dishonestly taking movable property.",
        "emoji": "🔐"
    },
    "323": {
        "name": "Voluntarily Causing Hurt",
        "description": "Voluntarily causing physical pain or injury.",
        "emoji": "🩹"
    },
    "506": {
        "name": "Criminal Intimidation",
        "description": "Threatening another person.",
        "emoji": "⚠️"
    },
    "420": {
        "name": "Cheating",
        "description": "Cheating and dishonestly inducing delivery of property.",
        "emoji": "💰"
    }
}

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #10152f, #202b50, #30204b);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #6541c8, #1479b8, #00a99d);
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}

.hero h1 {
    font-size: 38px;
    color: white !important;
}

.hero p {
    font-size: 17px;
    color: white !important;
}

.metric-card {
    background: linear-gradient(135deg, #303d70, #49356e);
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #6675b5;
    min-height: 115px;
}

.metric-card h2 {
    font-size: 32px;
    color: #70e1ff !important;
    margin: 5px;
}

.metric-card p {
    font-size: 14px;
    margin: 0;
}

.result-card {
    background: linear-gradient(120deg, #087f8c, #1265a8);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
}

.result-card h1 {
    font-size: 42px;
    color: white !important;
}

.stButton button {
    background: linear-gradient(90deg, #8b5cf6, #06b6d4);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: linear-gradient(90deg, #06b6d4, #8b5cf6);
    color: white;
}

div[data-testid="stTextArea"] textarea {
    background-color: #f0f4ff;
    color: #172554;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚖️ IPC PREDICTOR")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Home",
        "📊 Dashboard",
        "📜 IPC Sections",
        "🕘 Prediction History",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("🤖 NLP Based Application")
st.sidebar.write("🐍 Python Machine Learning")
st.sidebar.write("📚 Educational Project")

# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>⚖️ IPC SECTION PREDICTOR</h1>
        <p>Artificial Intelligence Based Legal Text Classification</p>
        <p>Enter a case description and explore the model's predicted IPC section.</p>
    </div>
    """, unsafe_allow_html=True)

    # METRICS

    col1, col2, col3 = st.columns(3)

    total_records = len(df)
    total_sections = df["ipc_section"].nunique()
    total_predictions = st.session_state.prediction_count

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p>📚 TOTAL DATASET RECORDS</p>
            <h2>{total_records}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p>⚖️ IPC CATEGORIES</p>
            <h2>{total_sections}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p>🔍 TOTAL PREDICTIONS</p>
            <h2>{total_predictions}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("🔍 CASE DESCRIPTION")

    examples = {
        "Choose an example": "",
        "Theft Case": "A person steals a mobile phone from another person",
        "Physical Injury Case": "A person intentionally causes physical injury",
        "Threat Case": "A person threatens to kill another person",
        "Cheating Case": "A person cheats someone and takes money"
    }

    selected = st.selectbox(
        "Select a sample case",
        list(examples.keys())
    )

    case = st.text_area(
        "Enter your case description",
        value=examples[selected],
        height=150,
        placeholder="Describe the case here..."
    )

    if st.button("🚀 PREDICT IPC SECTION"):

        if case.strip():

            prediction = model.predict([case])[0]
            section = str(prediction)

            details = ipc_details.get(
                section,
                {
                    "name": "Unknown Section",
                    "description": "No description available.",
                    "emoji": "⚖️"
                }
            )

            st.session_state.prediction_count += 1

            st.session_state.history.append({
                "Case Description": case,
                "Predicted Section": section,
                "Section Name": details["name"],
                "Date and Time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )
            })

            st.markdown(f"""
            <div class="result-card">
                <h2>🎯 PREDICTION RESULT</h2>
                <h1>IPC SECTION {section}</h1>
                <h3>{details['emoji']} {details['name']}</h3>
                <p>{details['description']}</p>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("📊 MODEL SCORE DETAILS")

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba([case])[0]
                classes = model.named_steps["classifier"].classes_

                top_indices = sorted(
                    range(len(probabilities)),
                    key=lambda i: probabilities[i],
                    reverse=True
                )[:3]

                for i in top_indices:

                    label = str(classes[i])
                    score = float(probabilities[i])

                    st.write(f"IPC Section {label}")
                    st.progress(score)
                    st.caption(
                        f"Model score: {score * 100:.2f}%"
                    )

            st.warning(
                "Model scores are not verified legal probabilities. "
                "This is an educational demonstration."
            )

        else:
            st.warning("Please enter a case description.")

# ==========================================
# DASHBOARD PAGE
# ==========================================

elif page == "📊 Dashboard":

    st.title("📊 ANALYTICS DASHBOARD")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", len(df))
    col2.metric("IPC Categories", df["ipc_section"].nunique())
    col3.metric(
        "Predictions",
        st.session_state.prediction_count
    )

    st.markdown("---")

    st.subheader("📈 IPC SECTION DISTRIBUTION")

    counts = df["ipc_section"].value_counts()

    st.bar_chart(counts)

    st.subheader("📚 DATASET RECORDS")

    st.dataframe(df, use_container_width=True)

# ==========================================
# IPC SECTIONS PAGE
# ==========================================

elif page == "📜 IPC Sections":

    st.title("📜 IPC SECTION INFORMATION")

    for section, details in ipc_details.items():

        with st.expander(
            f"{details['emoji']} IPC {section} - {details['name']}"
        ):

            st.write(details["description"])

# ==========================================
# PREDICTION HISTORY PAGE
# ==========================================

elif page == "🕘 Prediction History":

    st.title("🕘 PREDICTION HISTORY")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 DOWNLOAD HISTORY",
            data=csv,
            file_name="ipc_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ CLEAR HISTORY"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info("No predictions available yet.")

# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ ABOUT THIS PROJECT")

    st.write("""
    IPC Section Predictor is an educational Machine Learning project
    that demonstrates legal text classification using NLP.

    TECHNOLOGIES USED:

    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorizer
    - Multinomial Naive Bayes
    - Streamlit

    PROJECT FEATURES:

    - Text-based classification demonstration
    - IPC section prediction
    - Interactive dashboard
    - IPC category distribution
    - Prediction history
    - CSV export
    - Model score display
    """)

    st.info(
        "This application is for educational purposes only. "
        "It does not provide legal advice or reliable legal classifications. "
        "IPC was replaced by BNS for offences committed from 1 July 2024."
    )

