# Sentiment Analysis of Product Reviews

This project implements a complete sentiment analysis pipeline on product reviews, utilizing both traditional Machine Learning techniques (SVM, Naive Bayes) and Deep Learning models (LSTM).

## Project Structure
- `data_loader.py`: Fetches and prepares the product review dataset.
- `preprocess.py`: Contains text preprocessing pipelines (tokenization, lemmatization, stopword removal).
- `train_ml.py`: Trains ML models (Naive Bayes, SVM) using TF-IDF vectorization.
- `train_dl.py`: Trains a Deep Learning model (LSTM) using an Embedding layer.
- `utils.py`: Evaluation metrics and visualization functions.
- `predict.py`: CLI script to test models on new reviews.
- `app.py`: Streamlit web app for a user-friendly interface.

## Setup Instructions

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. (Optional but recommended) Run the data loader to fetch datasets:
```bash
python data_loader.py
```

3. Train the Machine Learning models (SVM, Naive Bayes):
```bash
python train_ml.py
```

4. Train the Deep Learning model (LSTM):
```bash
python train_dl.py
```

5. Test predictions on new sentences:
```bash
python predict.py
```

6. Launch the Web App:
```bash
streamlit run app.py
```
