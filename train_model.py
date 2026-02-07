import numpy as np 
import pandas as pd
import re
import pickle
import os 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def load_data ():
    """
    Load the dataset from a CSV file and return it as a pandas DataFrame.
    """
    df = pd.read_csv("data/spam.csv", encoding='latin-1')
    return df

def clean_data(df):
    """
    Clean the dataset by keeping only the necessary columns and renaming them.
    Return the cleaned DataFrame with columns 'label' and 'message'.
    """
    # Keep only necessary columns and create a copy 
    df = df[['v1', 'v2']].copy()
    # Rename the columns to 'label' and 'message'
    df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
    return df

def explore_data(df):
    """
     Explore the dataset by printing its shape, the first few rows, checking for missing values, and analyzing the distribution of labels (spam vs ham).
    """
    # shape of data 
    print(f"\n Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    #print the first 5 rows of the data 
    print('First 5 rows of dataset : ')
    print(df.head())

    #check for missing values 
    print('Missing values : ')
    print(df.isnull().sum())
    # count of each label ('spam' vs 'ham')
    print('Label Distribution : ')
    print(df['label'].value_counts())

    #percentage of spam vs ham 
    total = len(df)
    spam_count = df[df['label']=='spam'].shape[0]
    spam_percentage = (spam_count/total)* 100
    ham_count = df[df['label']=='ham'].shape[0]
    ham_percentage = (ham_count/total)* 100
    print(f'Ham Percentage : {ham_percentage:.2f}%')
    print(f'Spam Percentage : {spam_percentage:.2f}%')

def preprocess_text(text):
    """
    Preprocess the input text by converting it to lowercase, removing punctuation, and removing extra whitespace.
    """
    # Convert text to lowercase
    text = text.lower()
    # Remove special characters (keep only letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace (multiple spaces → single space)
    text = re.sub(r'\s+', ' ', text)   
    # Remove extra whitespace
    text = text.strip()
    # Return cleaned text
    return text

def preprocess_data(df) :
    """
    Preprocess the 'message' column in the DataFrame by applying the preprocess_text function to each message.
    """
     
    # print(" PREPROCESSING TEXT")
    original_message = df['message'].head(3).tolist()
    # Apply preprocess_text to every message 
    df['message'] = df['message'].apply(preprocess_text)
    # Convert labels to numbers (ham: 0, spam: 1)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Now show before/after comparison
    print("Sample Before and after Preprocessing : ")
    for i , original in enumerate(original_message) :
        print(f'Original : {original[:70]}')
        print(f'Cleaned : {df["message"].iloc[i][:70]}')
        print()
    # Show label conversion confirmation
    print("Labels converted : ham -> 0 , spam -> 1")

    # Show new label distribution
    print("New Label Distribution : ")
    print(df['label'].value_counts())

    # Return the preprocessed dataframe
    return df

def split_data(df):
    """
    Split the dataset into training and testing sets using an 80-20 split.
    """
    X = df['message'] # Features (text messages)
    y = df['label']   # Target variable (labels)
    # Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Print the sizes of each set
    print(f'Training set size: {X_train.shape[0]} samples')
    print(f'Testing set size: {X_test.shape[0]} samples')
    # Return X_train, X_test, y_train, y_test
    return X_train, X_test, y_train, y_test

def vectorize_text(X_train, X_test) : 
    """
    Vectorize the text data using CountVectorizer and return the vectorized training and testing features.
    """
    vectorizer = CountVectorizer()
    # Fit and transform training data
    X_train_vec = vectorizer.fit_transform(X_train)
    # Transform testing data (only transform, not fit!)
    X_test_vec = vectorizer.transform(X_test)
    # Print vocabulary size (number of unique words)
    print(f'Vocabulary size: {len(vectorizer.vocabulary_)} unique words')
    # Return X_train_vec, X_test_vec, vectorizer
    return X_train_vec, X_test_vec, vectorizer

def train_model(X_train_vec, y_train) : 
    """ 
    Train a Multinomial Naive Bayes classifier using the vectorized training data and return the trained model.
    """
    # Create Naive Bayes classifier 
    model = MultinomialNB()
    # Train the model
    model.fit(X_train_vec, y_train)
    print("Model training complete")
    # Return the trained model
    return model

def evaluate_model(model, X_test_vec, y_test) : 
    """
    Evaluate the trained model on the testing data and print the accuracy and classification report.
    """
    # Make predictions on test data
    y_pred = model.predict(X_test_vec)
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    # Print accuracy (as percentage)
    print(f'Accuracy: {accuracy*100:.2f}%')
    # Print classification report (precision, recall, f1-score)
    print("Classification Report:")
    print(classification_report(y_test, y_pred,target_names=['Ham', 'Spam']))
    # Return y_pred
    return y_pred

def save_model(model,vectorizer,filepath='models/') :
    # Save the trained model using pickle
    with open(filepath+"naive_bayes_model.pkl",'wb') as f :
        pickle.dump(model,f)
    # Save the vectorizer using pickle
    with open(filepath+"vectorizer.pkl",'wb') as f :
        pickle.dump(vectorizer,f)
    # Print confirmation with file locations
    print(f" Model saved to: {filepath}naive_bayes_model.pkl")
    print(f" Vectorizer saved to: {filepath}vectorizer.pkl")

def load_model(filepath='models/') :
    # Load the model from pickle file
    with open(filepath + 'naive_bayes_model.pkl', 'rb') as f:
       model = pickle.load(f)
    # Load the vectorizer from pickle file
    with open(filepath + 'vectorizer.pkl', 'rb') as f:
       vectorizer = pickle.load(f)
    # Return model, vectorizer
    return model, vectorizer

def predict_message(message, model, vectorizer) :
    # Preprocess the input message
    cleaned_message = preprocess_text(message)
    # Vectorize the message 
    message_vec = vectorizer.transform([cleaned_message])
    # Predict using the model
    prediction = model.predict(message_vec)[0]
    # Get probability scores
    probability = model.predict_proba(message_vec)[0]
    #  Return prediction (0 or 1) and probability
    return prediction , probability

if __name__ == "__main__":
    # Call the load_data function to get the dataset
    df = load_data()
    # Call the clean_data function to clean the dataset
    df = clean_data(df)
    # Call the explore_data function to explore the dataset
    explore_data(df)
    # Call the preprocess_data function to preprocess the dataset
    df = preprocess_data(df)
    # Call the split data function to split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = split_data(df)
    # Call the vectorize_text function to vectorize the text data
    X_train_vec, X_test_vec, vectorizer = vectorize_text(X_train, X_test)
    # Call the train_model function to train the model
    model = train_model(X_train_vec, y_train)
    # Call the evaluate_model function to evaluate the model
    y_pred = evaluate_model(model, X_test_vec, y_test)

    # Call the save_model function to save the trained model and vectorizer
    save_model(model, vectorizer)

    # Test messages
    test_messages = [
        "Congratulations! You won a free iPhone! Click here now!",
        "Hey, are we still meeting tomorrow at 3pm?",
        "URGENT: Your account has been compromised. Click to verify.",
        "Can you send me the project report by end of day?"
    ]

    print("\n TESTING PREDICTIONS")
    for msg in test_messages:
        pred, prob = predict_message(msg, model, vectorizer)
        label = " SPAM" if pred == 1 else " HAM (Not Spam)"
        confidence = prob[pred] * 100
        print(f'\nMessage: "{msg[:50]}..."')
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2f}%")

    print("Step 5 complete ")
