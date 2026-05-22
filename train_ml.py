import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from data_loader import load_amazon_reviews
from preprocess import clean_text
from utils import evaluate_model, plot_confusion_matrix

def main():
    print("Loading data...")
    df_train, df_test = load_amazon_reviews(sample_size=20000, test_size=5000)
    
    print("Preprocessing training text...")
    df_train['cleaned_text'] = df_train['text'].apply(clean_text)
    
    print("Preprocessing testing text...")
    df_test['cleaned_text'] = df_test['text'].apply(clean_text)
    
    X_train = df_train['cleaned_text']
    y_train = df_train['label']
    
    X_test = df_test['cleaned_text']
    y_test = df_test['label']
    
    print("Applying TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    # Save the vectorizer
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    
    # ---------------------------------------------------------
    # Train Naive Bayes
    # ---------------------------------------------------------
    print("\nTraining Naive Bayes Model...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    
    nb_preds = nb_model.predict(X_test_vec)
    evaluate_model(y_test, nb_preds, "Naive Bayes")
    plot_confusion_matrix(y_test, nb_preds, "Naive Bayes", "models")
    
    joblib.dump(nb_model, "models/naive_bayes_model.pkl")
    
    # ---------------------------------------------------------
    # Train SVM
    # ---------------------------------------------------------
    print("\nTraining SVM Model...")
    svm_model = LinearSVC(random_state=42, dual=False)
    svm_model.fit(X_train_vec, y_train)
    
    svm_preds = svm_model.predict(X_test_vec)
    evaluate_model(y_test, svm_preds, "SVM")
    plot_confusion_matrix(y_test, svm_preds, "SVM", "models")
    
    joblib.dump(svm_model, "models/svm_model.pkl")
    
    print("\nTraining complete! Models saved in 'models/' directory.")

if __name__ == "__main__":
    main()
