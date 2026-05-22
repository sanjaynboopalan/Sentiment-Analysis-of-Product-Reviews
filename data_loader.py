import pandas as pd
from datasets import load_dataset
import os

def load_amazon_reviews(sample_size=10000, test_size=2000):
    """
    Loads a sample of the amazon_polarity dataset.
    Labels: 0 = Negative, 1 = Positive
    """
    print(f"Loading Amazon Polarity dataset (train: {sample_size}, test: {test_size})...")
    
    # We load a specific slice to save time and memory for this demonstration
    # In a full production system, we might load the entire dataset.
    dataset_train = load_dataset("amazon_polarity", split=f"train[:{sample_size}]")
    dataset_test = load_dataset("amazon_polarity", split=f"test[:{test_size}]")

    df_train = dataset_train.to_pandas()
    df_test = dataset_test.to_pandas()
    
    # amazon_polarity has columns 'label', 'title', 'content'
    # We'll combine title and content for better context
    df_train['text'] = df_train['title'] + " " + df_train['content']
    df_test['text'] = df_test['title'] + " " + df_test['content']
    
    # Drop original columns we don't need
    df_train = df_train[['text', 'label']]
    df_test = df_test[['text', 'label']]
    
    return df_train, df_test

if __name__ == "__main__":
    df_train, df_test = load_amazon_reviews(sample_size=5000, test_size=1000)
    print("Train dataset sample:")
    print(df_train.head())
    print("\nLabel distribution in train:")
    print(df_train['label'].value_counts())
