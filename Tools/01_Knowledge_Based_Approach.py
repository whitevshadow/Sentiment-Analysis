# Knowledge-Based Sentiment Analysis

# Define a simple lexicon
positive_words = ['good', 'great', 'fantastic', 'amazing', 'love', 'like', 'wonderful']
negative_words = ['bad', 'terrible', 'awful', 'hate', 'dislike', 'horrible']

# Sample text
text = "The movie was great but the ending was disappointing"

# Preprocess and tokenize the text
words = text.lower().split()

# Initialize counters
positive_count = 0
negative_count = 0

# Count positive and negative words
for word in words:
    if word in positive_words:
        positive_count += 1
    elif word in negative_words:
        negative_count += 1

# Determine overall sentiment
sentiment_score = positive_count - negative_count
if sentiment_score > 0:
    sentiment = 'Positive'
elif sentiment_score < 0:
    sentiment = 'Negative'
else:
    sentiment = 'Neutral'

print(f"Sentiment Score: {sentiment_score}")
print(f"Overall Sentiment: {sentiment}")
