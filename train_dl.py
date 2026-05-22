import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from data_loader import load_amazon_reviews
from preprocess import clean_text
from utils import evaluate_model, plot_confusion_matrix

def main():
    print("Loading data...")
    df_train, df_test = load_amazon_reviews(sample_size=20000, test_size=5000)
    
    print("Preprocessing text...")
    X_train_text = df_train['text'].apply(clean_text).values
    y_train = df_train['label'].values
    
    X_test_text = df_test['text'].apply(clean_text).values
    y_test = df_test['label'].values
    
    # Tokenization
    max_words = 10000
    max_len = 150 # sequence length
    
    print("Tokenizing text for Deep Learning...")
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)
    
    X_train_seq = tokenizer.texts_to_sequences(X_train_text)
    X_test_seq = tokenizer.texts_to_sequences(X_test_text)
    
    X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
    X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')
    
    os.makedirs("models", exist_ok=True)
    
    # Save tokenizer
    with open('models/tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    print("\nBuilding LSTM Model...")
    model = Sequential([
        Embedding(input_dim=max_words, output_dim=128, input_length=max_len),
        LSTM(64, return_sequences=False),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid') # Binary classification
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    
    print("\nTraining LSTM Model...")
    history = model.fit(
        X_train_pad, y_train,
        validation_split=0.1,
        epochs=5,
        batch_size=64
    )
    
    print("\nEvaluating LSTM Model...")
    y_pred_prob = model.predict(X_test_pad)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    evaluate_model(y_test, y_pred, "LSTM")
    plot_confusion_matrix(y_test, y_pred, "LSTM", "models")
    
    model.save("models/lstm_model.h5")
    print("LSTM model saved to 'models/lstm_model.h5'")

if __name__ == "__main__":
    main()
