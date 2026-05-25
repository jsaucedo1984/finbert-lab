import sys
import feedparser
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from transformers import PegasusTokenizer, PegasusForConditionalGeneration
import matplotlib.pyplot as plt
from collections import Counter

if len(sys.argv) < 2:
    print("Usage: python research_digest.py <TICKER>")
    print("Example: python research_digest.py MSFT")
    sys.exit(1)

ticker = sys.argv[1].upper()
print(f"\n{'=' * 70}")
print(f"  RESEARCH DIGEST: {ticker}")
print(f"{'=' * 70}\n")

# SECTION 1: Fetch news
print("📡 Fetching news headlines...")
url = f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
feed = feedparser.parse(url)
headlines = []
dates = []
for entry in feed.entries[:20]:
    headlines.append(entry.title)
    dates.append(entry.published[:16])
print(f"   Found {len(headlines)} headlines.\n")

# SECTION 2: Sentiment Analysis
print("🔍 Running sentiment analysis...")
sentiment = pipeline("sentiment-analysis", model="ProsusAI/finbert")

positive_count = 0
negative_count = 0
neutral_count = 0
scores = []
sentiment_results = []

for headline in headlines:
    result = sentiment(headline)[0]
    label = result['label']
    confidence = result['score']

    if label == "positive":
        positive_count += 1
        scores.append(confidence)
    elif label == "negative":
        negative_count += 1
        scores.append(-confidence)
    else:
        neutral_count += 1
        scores.append(0)

    sentiment_results.append((headline, label, confidence))

print("   Sentiment analysis complete.\n")

# SECTION 3: Summarization
print("📝 Generating summary...")
sum_tokenizer = PegasusTokenizer.from_pretrained("human-centered-summarization/financial-summarization-pegasus")
sum_model = PegasusForConditionalGeneration.from_pretrained("human-centered-summarization/financial-summarization-pegasus")

all_text = " ".join(headlines)
input_ids = sum_tokenizer(all_text, return_tensors="pt", max_length=512, truncation=True).input_ids
output = sum_model.generate(input_ids, max_length=64, num_beams=5, early_stopping=True)
summary = sum_tokenizer.decode(output[0], skip_special_tokens=True)
print("   Summary complete.\n")

# SECTION 4: Named Entity Recognition
print("🏷️ Extracting entities...")
ner_tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
ner_model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
ner = pipeline("ner", model=ner_model, tokenizer=ner_tokenizer, aggregation_strategy="simple")

all_entities = []
for headline in headlines:
    results = ner(headline)
    for entity in results:
        all_entities.append({"text": entity["word"], "type": entity["entity_group"]})

entity_types = {"PER": [], "ORG": [], "LOC": [], "MISC": []}
for entity in all_entities:
    if entity["type"] in entity_types:
        entity_types[entity["type"]].append(entity["text"])

print("   Entity extraction complete.\n")

# SECTION 5: Print Full Report
print("=" * 70)
print(f"  📊 RESEARCH DIGEST: {ticker}")
print("=" * 70)

# Summary
print(f"\n📝 SUMMARY:")
print(f"   {summary}")

# Sentiment breakdown
print(f"\n🔍 SENTIMENT:")
print(f"   🟢 Positive: {positive_count} ({positive_count/len(headlines):.0%})")
print(f"   🔴 Negative: {negative_count} ({negative_count/len(headlines):.0%})")
print(f"   ⚪ Neutral:  {neutral_count} ({neutral_count/len(headlines):.0%})")
if positive_count > negative_count:
    print(f"   📈 OVERALL LEAN: POSITIVE")
elif negative_count > positive_count:
    print(f"   📉 OVERALL LEAN: NEGATIVE")
else:
    print(f"   ➡️  OVERALL LEAN: MIXED")

# Top headlines by sentiment
print(f"\n📰 TOP HEADLINES:")
for headline, label, confidence in sorted(sentiment_results, key=lambda x: x[2], reverse=True)[:5]:
    symbol = "🟢" if label == "positive" else "🔴" if label == "negative" else "⚪"
    print(f"   {symbol} ({confidence:.1%}) {headline}")

# Entities
labels = {"PER": "👤 PEOPLE", "ORG": "🏢 COMPANIES", "LOC": "📍 LOCATIONS", "MISC": "🔖 OTHER"}
print(f"\n🏷️ KEY ENTITIES:")
for entity_type, entries in entity_types.items():
    if entries:
        counts = Counter(entries)
        top = [f"{name} ({count}x)" for name, count in counts.most_common(5)]
        print(f"   {labels[entity_type]}: {', '.join(top)}")

print(f"\n{'=' * 70}")

# SECTION 6: Create chart
fig, ax = plt.subplots(figsize=(14, 7))
bars = ax.bar(range(len(scores)), scores, color=['green' if s > 0 else 'red' if s < 0 else 'gray' for s in scores])
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.set_title(f"Research Digest: {ticker} — Sentiment by Headline", fontsize=14)
ax.set_xlabel("Headline")
ax.set_ylabel("Sentiment Score")
ax.set_xticks(range(len(dates)))
ax.set_xticklabels(dates, rotation=45, ha='right', fontsize=7)
plt.tight_layout()
plt.savefig(f"research_digest_{ticker}.png")
print(f"\n📊 Chart saved as: research_digest_{ticker}.png")
plt.show()