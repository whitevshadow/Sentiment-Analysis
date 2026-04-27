import sys
sys.stdout.reconfigure(encoding='utf-8')

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER's SentimentIntensityAnalyzer
analyzer = SentimentIntensityAnalyzer()

# List of example texts
texts = [
    "I love sunny days in San Francisco. 😊",
    "I HATE rainy days with a passion!",
    "It's raining, but I feel good about our trip.",
    "The service was okay, nothing special. 🤷", "Lol, that was SO funny! 😂",
    "Wow, this is a great deal! 😱", "Well, I guess it could've been worse. :/",
    "Ugh... Monday mornings are the worst. 😒"
]

# Analyze sentiment for each text
for text in texts:
    scores = analyzer.polarity_scores(text)
    print(f"Text: {text}\nPolarity Scores: {scores}\n")
