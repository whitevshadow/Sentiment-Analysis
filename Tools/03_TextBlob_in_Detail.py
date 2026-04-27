from textblob import TextBlob

# List of example texts
texts = [
    "I love sunny days in San Francisco.", "I hate rainy days with a passion!",
    "It's raining, but I feel good about our trip.",
    "The service was okay, nothing special.", "Lol, that was SO funny!",
    "Wow, this is a great deal!", "Well, I guess it could've been worse.",
    "Ugh... Monday mornings are the worst."
]

# Analyze sentiment for each text
for text in texts:
    blob = TextBlob(text)
    print(
        f"Text: {text}\nPolarity: {blob.sentiment.polarity}, Subjectivity: {blob.sentiment.subjectivity}\n"
    )
