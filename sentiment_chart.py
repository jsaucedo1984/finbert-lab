import sys
from transformers import pipeline
import matplotlib.pyplot as plt

# STEP 1: Check that the user provided a filename
# Save this file in D:\Fun\Claude\finbert-lab\
if len(sys.argv) < 2:
    print("Usage: python sentiment_chart.py <filename.txt>")
    print("Example: python sentiment_chart.py sample_sentiment.txt")
    sys.exit(1)

filename = sys.argv[1]

# STEP 2: Read the text file

try:
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print(f"Error: Could not find '{filename}'")
    print("Make sure the file is in the same folder as this script.")
    sys.exit(1)

print(f"Loaded text from: {filename}")
print(f"Total characters: {len(text)}\n")

# STEP 3: Split the text into sentences
# Simple approach: split on periods, question marks, exclamation marks
import re
sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]

print(f"Found {len(sentences)} sentences to analyze.\n")

# STEP 4: Load FinBERT
from transformers import pipeline

print("Loading FinBERT... (instant if you already downloaded it)")
sentiment = pipeline("sentiment-analysis", model="ProsusAI/finbert")
print("Model loaded!\n")

# STEP 5: Analyze each sentence and track overall scores
print("=" * 70)
print(f"SENTIMENT ANALYSIS: {filename}")
print("=" * 70)

positive_count = 0
negative_count = 0
neutral_count = 0
total_confidence = 0
scores = []

for i, sentence in enumerate(sentences, 1):
    result = sentiment(sentence)[0]
    label = result['label']
    confidence = result['score']
    total_confidence += confidence

    if label == "positive":
        symbol = "🟢"
        positive_count += 1
    elif label == "negative":
        symbol = "🔴"
        negative_count += 1
    else:
        symbol = "⚪"
        neutral_count += 1

    if label == "positive":
        scores.append(confidence)
    elif label == "negative":
        scores.append(-confidence)
    else:
        scores.append(0)

    # Show first 80 characters of sentence to keep output clean
    short_text = sentence[:80] + "..." if len(sentence) > 80 else sentence
    print(f"\n{symbol} [{i}/{len(sentences)}] {label.upper()} ({confidence:.1%})")
    print(f"   {short_text}")

# STEP 6: Print summary
print("\n" + "=" * 70)
print("OVERALL SUMMARY")
print("=" * 70)
print(f"  🟢 Positive:  {positive_count} sentences ({positive_count/len(sentences):.0%})")
print(f"  🔴 Negative:  {negative_count} sentences ({negative_count/len(sentences):.0%})")
print(f"  ⚪ Neutral:   {neutral_count} sentences ({neutral_count/len(sentences):.0%})")
print(f"  📊 Avg Confidence: {total_confidence/len(sentences):.1%}")

# Overall lean
if positive_count > negative_count:
    print(f"\n  📈 OVERALL LEAN: POSITIVE")
elif negative_count > positive_count:
    print(f"\n  📉 OVERALL LEAN: NEGATIVE")
else:
    print(f"\n  ➡️  OVERALL LEAN: MIXED")

print("=" * 70)

# STEP 7: Create sentiment chart
plt.figure(figsize=(14, 5))
plt.plot(scores, color='steelblue', linewidth=0.8)
plt.axhline(y=0, color='gray', linestyle='--')
plt.title(f"Sentiment Across: {filename}")
plt.xlabel("Sentence Number")
plt.ylabel("Sentiment Score")
plt.savefig("sentiment_chart.png")
print(f"\n📊 Chart saved as: sentiment_chart.png")
plt.show()