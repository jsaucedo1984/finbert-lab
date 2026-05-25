
import sys
import feedparser
from transformers import pipeline
import matplotlib.pyplot as plt

# Get Ticker from Command line

if len(sys.argv) < 2:
    print("Usage: python sentiment_radar.py <TICKER>")
    print("Example: python sentiment_radar.py MSFT")
    sys.exit(1)

ticker = sys.argv[1].upper()

# Pull news headlines
print(f"Fetching news for: {ticker}...\n")
url = f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
feed = feedparser.parse(url)
headlines = []
dates = []
for entry in feed.entries[:30]:
    headlines.append(entry.title)
    dates.append(entry.published[:16])

if not headlines:
    print("No headlines found. Check the ticker and try again.")
    sys.exit(1)

print(f"Found {len(headlines)} headlines.\n")

# Load FinBERT
print("Loading FinBERT...")
sentiment = pipeline("sentiment-analysis", model="ProsusAI/finbert")
print("Model loaded!\n")

# Analyze each headline
print("=" * 70)
print(f"SENTIMENT RADAR: {ticker}")
print("=" * 70)

positive_count = 0
negative_count = 0
neutral_count = 0
scores = []

for i, headline in enumerate(headlines, 1):
    result = sentiment(headline)[0]
    label = result['label']
    confidence = result['score']

    if label == "positive":
        symbol = "🟢"
        positive_count += 1
        scores.append(confidence)
    elif label == "negative":
        symbol = "🔴"
        negative_count += 1
        scores.append(-confidence)
    else:
        symbol = "⚪"
        neutral_count += 1
        scores.append(0)

    print(f"\n{symbol} [{i}/{len(headlines)}] {label.upper()} ({confidence:.1%})")
    print(f"   {headline}")

    # Print summary
print("\n" + "=" * 70)
print(f"SENTIMENT SUMMARY: {ticker}")
print("=" * 70)
print(f"  🟢 Positive:  {positive_count} headlines ({positive_count/len(headlines):.0%})")
print(f"  🔴 Negative:  {negative_count} headlines ({negative_count/len(headlines):.0%})")
print(f"  ⚪ Neutral:   {neutral_count} headlines ({neutral_count/len(headlines):.0%})")

if positive_count > negative_count:
    print(f"\n  📈 OVERALL LEAN: POSITIVE")
elif negative_count > positive_count:
    print(f"\n  📉 OVERALL LEAN: NEGATIVE")
else:
    print(f"\n  ➡️  OVERALL LEAN: MIXED")

  # Create sentiment chart
fig, ax = plt.subplots(figsize=(14, 7))
bars = ax.bar(range(len(scores)), scores, color=['green' if s > 0 else 'red' if s < 0 else 'gray' for s in scores])
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.set_title(f"Sentiment Radar: {ticker} ({len(headlines)} Recent Headlines)", fontsize=14)
ax.set_xlabel("Headline")
ax.set_ylabel("Sentiment Score")
ax.set_xticks(range(len(dates)))
ax.set_xticklabels(dates, rotation=45, ha='right', fontsize=7)
plt.tight_layout()
plt.savefig(f"sentiment_radar_{ticker}.png")
print(f"\n📊 Chart saved as: sentiment_radar_{ticker}.png")
plt.show()