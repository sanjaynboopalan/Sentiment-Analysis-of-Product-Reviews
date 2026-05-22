import streamlit as st
import joblib
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocess import clean_text

st.set_page_config(page_title="Sentiment Analysis", page_icon="📝", layout="centered")

st.title("📝 Product Review Sentiment Analyzer")
st.write("Analyze the sentiment of a product review using Machine Learning (SVM, Naive Bayes) or Deep Learning (LSTM).")

# Sidebar for model selection
st.sidebar.header("Model Selection")
model_type = st.sidebar.selectbox(
    "Choose a model:",
    ("Support Vector Machine (SVM)", "Naive Bayes", "Long Short-Term Memory (LSTM)")
)

# Load Models (cached for performance)
@st.cache_resource
def load_ml_models():
    try:
        vec = joblib.load("models/tfidf_vectorizer.pkl")
        svm = joblib.load("models/svm_model.pkl")
        nb = joblib.load("models/naive_bayes_model.pkl")
        return vec, svm, nb
    except Exception as e:
        return None, None, None

@st.cache_resource
def load_dl_model():
    try:
        with open('models/tokenizer.pickle', 'rb') as handle:
            tok = pickle.load(handle)
        lstm = load_model("models/lstm_model.h5")
        return tok, lstm
    except Exception as e:
        return None, None

vec, svm_model, nb_model = load_ml_models()
tok, lstm_model = load_dl_model()

# User Input
user_review = st.text_area("Enter your product review here:", "This product is absolutely amazing! I highly recommend it.")

if st.button("Analyze Sentiment"):
    if not user_review.strip():
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Analyzing..."):
            cleaned = clean_text(user_review)
            
            if model_type == "Support Vector Machine (SVM)":
                if vec is None or svm_model is None:
                    st.error("SVM model not found. Please train models first.")
                else:
                    vec_text = vec.transform([cleaned])
                    pred = svm_model.predict(vec_text)[0]
                    confidence = "N/A"
                    sentiment = "Positive 😃" if pred == 1 else "Negative 😞"
                    st.success(f"**Sentiment:** {sentiment}")
                    
            elif model_type == "Naive Bayes":
                if vec is None or nb_model is None:
                    st.error("Naive Bayes model not found. Please train models first.")
                else:
                    vec_text = vec.transform([cleaned])
                    pred = nb_model.predict(vec_text)[0]
                    confidence = max(nb_model.predict_proba(vec_text)[0])
                    sentiment = "Positive 😃" if pred == 1 else "Negative 😞"
                    st.success(f"**Sentiment:** {sentiment}")
                    st.info(f"**Confidence:** {confidence:.2f}")
                    
            elif model_type == "Long Short-Term Memory (LSTM)":
                if tok is None or lstm_model is None:
                    st.error("LSTM model not found. Please train models first.")
                else:
                    seq = tok.texts_to_sequences([cleaned])
                    pad_seq = pad_sequences(seq, maxlen=150, padding='post', truncating='post')
                    pred_prob = lstm_model.predict(pad_seq)[0][0]
                    pred = 1 if pred_prob > 0.5 else 0
                    confidence = pred_prob if pred == 1 else 1 - pred_prob
                    sentiment = "Positive 😃" if pred == 1 else "Negative 😞"
                    st.success(f"**Sentiment:** {sentiment}")
                    st.info(f"**Confidence:** {confidence:.2f}")

st.markdown("---")
st.markdown("Developed with ❤️ using Streamlit, scikit-learn, and TensorFlow.")
