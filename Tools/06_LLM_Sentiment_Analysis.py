import requests
import time
import os
import pandas as pd
import tensorflow_datasets as tfds
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

# Load API key from .env file
load_dotenv()
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

# Initialize NVIDIA OpenAI-compatible client
client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = NVIDIA_API_KEY
)

DEFAULT_MODEL = "mistralai/devstral-2-123b-instruct-2512"

def query_llm(prompt, model=DEFAULT_MODEL, temperature=0.0, max_tokens=100):
    """
    Send a prompt to an LLM via the NVIDIA API using the OpenAI client.
    """
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=42,
            stream=False
        )
        content = completion.choices[0].message.content
        if not content:
            raise RuntimeError("Model returned empty content.")
        return content.strip()
    except Exception as e:
        raise RuntimeError(f"NVIDIA API error: {e}")

# Load Sample Data
dataset, info = tfds.load('imdb_reviews', with_info=True, as_supervised=True)
test_data = dataset['test']
test_df = tfds.as_dataframe(test_data, info)
test_df['text'] = test_df['text'].str.decode('utf-8')

SAMPLE_SIZE = 50
sample_df = test_df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
sample_df['text_truncated'] = sample_df['text'].str[:500]

def zero_shot_sentiment(text, model=DEFAULT_MODEL):
    prompt = f"Classify the sentiment of the following movie review as either 'positive' or 'negative'.\nRespond with ONLY one word: positive or negative.\n\nReview: {text}\n\nSentiment:"
    response = query_llm(prompt, model=model, max_tokens=10)
    response_lower = response.lower().strip()
    if 'positive' in response_lower: return 1
    elif 'negative' in response_lower: return 0
    else: return -1

print("Running zero-shot classification...")
zero_shot_preds = []
for i, row in sample_df.iterrows():
    pred = zero_shot_sentiment(row['text_truncated'])
    zero_shot_preds.append(pred)
    time.sleep(1)

sample_df['zero_shot_pred'] = zero_shot_preds
valid_mask = sample_df['zero_shot_pred'] != -1
if valid_mask.sum() > 0:
    acc = accuracy_score(sample_df.loc[valid_mask, 'label'], sample_df.loc[valid_mask, 'zero_shot_pred'])
    print(f"\nZero-Shot Accuracy: {acc:.4f}")
