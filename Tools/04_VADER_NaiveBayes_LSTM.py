import pandas as pd
import numpy as np
import tensorflow_datasets as tfds
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load Dataset
dataset, info = tfds.load('imdb_reviews', with_info=True, as_supervised=True)
train_data, test_data = dataset['train'], dataset['test']

train_df = tfds.as_dataframe(train_data, info)
test_df  = tfds.as_dataframe(test_data,  info)

train_df['text'] = train_df['text'].str.decode('utf-8')
test_df['text']  = test_df['text'].str.decode('utf-8')

print(f"Training samples : {len(train_df)}")
print(f"Test samples     : {len(test_df)}")

# Method 1: VADER
vader = SentimentIntensityAnalyzer()
VADER_THRESHOLD = 0.05
vader_preds = [
    1 if vader.polarity_scores(text)['compound'] >= VADER_THRESHOLD else 0
    for text in test_df['text']
]
print(f"VADER Accuracy: {accuracy_score(test_df['label'], vader_preds):.4f}")

# Method 2: Naive Bayes
vectorizer = CountVectorizer(max_features=20000, stop_words='english')
X_train_counts = vectorizer.fit_transform(train_df['text'])
X_test_counts  = vectorizer.transform(test_df['text'])

nb_clf = MultinomialNB()
nb_clf.fit(X_train_counts, train_df['label'])
nb_preds = nb_clf.predict(X_test_counts)
print(f"Naive Bayes Accuracy: {accuracy_score(test_df['label'], nb_preds):.4f}")

# Method 3: LSTM
max_words = 10000
max_len   = 200
vectorize_layer = TextVectorization(max_tokens=max_words, output_mode='int', output_sequence_length=max_len)
vectorize_layer.adapt(train_df['text'].values)

X_train_seq = vectorize_layer(train_df['text'].values).numpy()
X_test_seq  = vectorize_layer(test_df['text'].values).numpy()

X_tr, X_val, y_tr, y_val = train_test_split(X_train_seq, train_df['label'], test_size=0.2, random_state=42)

model = Sequential([
    Embedding(max_words, 128),
    LSTM(64, dropout=0.3),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
model.fit(X_tr, y_tr, epochs=10, batch_size=512, validation_data=(X_val, y_val), callbacks=[early_stop], verbose=1)

test_loss, test_acc = model.evaluate(X_test_seq, test_df['label'], verbose=0)
print(f"LSTM Test Accuracy: {test_acc:.4f}")
