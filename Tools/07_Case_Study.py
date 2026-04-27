import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

A_PATH = '../Data/A.txt'
K_PATH = '../Data/K.txt'

def load_lines(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return [line.strip() for line in lines if len(line.strip()) > 10]
    except FileNotFoundError:
        print(f"Error: File not found at {path}")
        return []

A_lines = load_lines(A_PATH)
K_lines = load_lines(K_PATH)

vader = SentimentIntensityAnalyzer()

def vader_compound(lines):
    return [vader.polarity_scores(line)['compound'] for line in lines]

def textblob_polarity(lines):
    return [TextBlob(line).sentiment.polarity for line in lines]

if A_lines and K_lines:
    A_vader = vader_compound(A_lines)
    K_vader = vader_compound(K_lines)
    A_textblob = textblob_polarity(A_lines)
    K_textblob = textblob_polarity(K_lines)

    print(f"Processed {len(A_lines)} lines for Alice and {len(K_lines)} lines for Metamorphosis.")

    # Example: printing the first 5 scores
    print("Alice VADER (first 5):", A_vader[:5])
    print("Alice TextBlob (first 5):", A_textblob[:5])
else:
    print("Could not load text files for case study.")
