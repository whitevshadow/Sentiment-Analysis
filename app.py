from flask import Flask, render_template, request, jsonify
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

app = Flask(__name__)

# Knowledge-based lexicons
POSITIVE_WORDS = {'good', 'great', 'fantastic', 'amazing', 'love', 'like', 'wonderful', 'excellent', 'happy',
                  'beautiful', 'awesome', 'brilliant', 'outstanding', 'perfect', 'delightful', 'superb', 'joy'}
NEGATIVE_WORDS = {'bad', 'terrible', 'awful', 'hate', 'dislike', 'horrible', 'poor', 'worst', 'ugly',
                  'dreadful', 'disgusting', 'boring', 'annoying', 'sad', 'angry', 'disappointing'}

vader_analyzer = SentimentIntensityAnalyzer()


def knowledge_based(text):
    words = text.lower().split()
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    score = pos - neg
    if score > 0:
        return {'label': 'Positive', 'score': score, 'positive': pos, 'negative': neg}
    elif score < 0:
        return {'label': 'Negative', 'score': score, 'positive': pos, 'negative': neg}
    else:
        return {'label': 'Neutral', 'score': 0, 'positive': pos, 'negative': neg}


def vader_analysis(text):
    scores = vader_analyzer.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        label = 'Positive'
    elif compound <= -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
    return {
        'label': label,
        'compound': compound,
        'positive': scores['pos'],
        'negative': scores['neg'],
        'neutral': scores['neu']
    }


def textblob_analysis(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    if polarity > 0:
        label = 'Positive'
    elif polarity < 0:
        label = 'Negative'
    else:
        label = 'Neutral'
    return {
        'label': label,
        'polarity': polarity,
        'subjectivity': subjectivity
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    return jsonify({
        'knowledge_based': knowledge_based(text),
        'vader': vader_analysis(text),
        'textblob': textblob_analysis(text)
    })


@app.route('/analyze/batch', methods=['POST'])
def analyze_batch():
    data = request.get_json()
    texts = data.get('texts', [])
    if not texts or not isinstance(texts, list):
        return jsonify({'error': 'No texts provided'}), 400

    results = []
    for text in texts:
        if text.strip():
            results.append({
                'text': text,
                'knowledge_based': knowledge_based(text),
                'vader': vader_analysis(text),
                'textblob': textblob_analysis(text)
            })
    return jsonify(results)


if __name__ == '__main__':
    app.run(debug=True)