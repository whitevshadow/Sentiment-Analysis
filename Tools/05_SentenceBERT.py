import pandas as pd
import tensorflow_datasets as tfds
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Load IMDB reviews dataset
dataset, info = tfds.load('imdb_reviews', with_info=True, as_supervised=True)
train_data, test_data = dataset['train'], dataset['test']

train_df = tfds.as_dataframe(train_data, info)
test_df = tfds.as_dataframe(test_data, info)

train_df['text'] = train_df['text'].str.decode('utf-8')
test_df['text'] = test_df['text'].str.decode('utf-8')

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath('.')), '.hf_cache')
os.makedirs(CACHE_DIR, exist_ok=True)
sbert_model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder=CACHE_DIR)

TRAIN_SIZE = 5000
TEST_SIZE  = 2000
train_subset = train_df.sample(n=TRAIN_SIZE, random_state=42)
test_subset  = test_df.sample(n=TEST_SIZE,  random_state=42)

print("Encoding training texts...")
train_embeddings = sbert_model.encode(train_subset['text'].tolist(), show_progress_bar=True, batch_size=64)
print("Encoding test texts...")
test_embeddings = sbert_model.encode(test_subset['text'].tolist(), show_progress_bar=True, batch_size=64)

# Classifier
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(train_embeddings, train_subset['label'])
y_pred = clf.predict(test_embeddings)
print(f"Accuracy: {accuracy_score(test_subset['label'], y_pred):.4f}")

# Zero-Shot
positive_ref = "This is a great, wonderful, excellent movie."
negative_ref = "This is a terrible, awful, horrible movie."
ref_embeddings = sbert_model.encode([positive_ref, negative_ref])
pos_sim = cosine_similarity(test_embeddings, ref_embeddings[0:1]).flatten()
neg_sim = cosine_similarity(test_embeddings, ref_embeddings[1:2]).flatten()
zero_shot_preds = (pos_sim > neg_sim).astype(int)
print(f"Zero-Shot Accuracy: {accuracy_score(test_subset['label'], zero_shot_preds):.4f}")
