import os
import joblib
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocess import clean_text

def predict_sentiment(text, model_type="svm"):
    """
    Predicts sentiment using the specified model type ('svm', 'nb', 'lstm').
    """
    cleaned = clean_text(text)
    
    if model_type in ["svm", "nb"]:
        # Load vectorizer
        try:
            vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        except FileNotFoundError:
            print("TF-IDF Vectorizer not found. Please train ML models first.")
            return
        
        vec_text = vectorizer.transform([cleaned])
        
        if model_type == "svm":
            model = joblib.load("models/svm_model.pkl")
        else:
            model = joblib.load("models/naive_bayes_model.pkl")
            
        pred = model.predict(vec_text)[0]
        confidence = "N/A (LinearSVC)" if model_type == "svm" else max(model.predict_proba(vec_text)[0])
        
    elif model_type == "lstm":
        # Load tokenizer and model
        try:
            with open('models/tokenizer.pickle', 'rb') as handle:
                tokenizer = pickle.load(handle)
            model = load_model("models/lstm_model.h5")
        except FileNotFoundError:
            print("LSTM model or tokenizer not found. Please train DL models first.")
            return
            
        seq = tokenizer.texts_to_sequences([cleaned])
        pad_seq = pad_sequences(seq, maxlen=150, padding='post', truncating='post')
        
        pred_prob = model.predict(pad_seq)[0][0]
        pred = 1 if pred_prob > 0.5 else 0
        confidence = pred_prob if pred == 1 else 1 - pred_prob
        
    else:
        print("Invalid model type.")
        return

    sentiment = "Positive" if pred == 1 else "Negative"
    print(f"\n--- Prediction ({model_type.upper()}) ---")
    print(f"Review: '{text}'")
    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence}")

if __name__ == "__main__":
    print("Welcome to Sentiment Analysis Predictor!")
    print("Available models: 'svm', 'nb', 'lstm'")
    
    while True:
        user_input = input("\nEnter a product review (or 'quit' to exit): ")
        if user_input.lower() in ['quit', 'q', 'exit']:
            break
            
        model_choice = input("Choose model (svm/nb/lstm): ").lower()
        if model_choice not in ['svm', 'nb', 'lstm']:
            print("Invalid choice, defaulting to SVM.")
            model_choice = 'svm'
            
        predict_sentiment(user_input, model_type=model_choice)
