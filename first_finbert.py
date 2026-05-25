# first_finbert.py
# Your first Hugging Face model — FinBERT for financial sentiment analysis
# Save this file in D:\Fun\Claude\finbert-lab\

# STEP 1: Import the easy-mode shortcut from the transformers library
from transformers import pipeline

# STEP 2: Create your sentiment analyzer
# This line reaches out to the Hugging Face Hub and downloads FinBERT
# First time: takes about 1-2 minutes to download (~400MB)
# After that: loads instantly from your local cache
print("Loading FinBERT... (first time takes a minute, be patient)")
sentiment = pipeline("sentiment-analysis", model="ProsusAI/finbert")
print("Model loaded! Let's analyze some financial text.\n")

# STEP 3: Sample financial sentences to test
# These mimic the kind of language you'd see in earnings calls and SEC filings
sentences = [
    "Revenue increased 15% year over year, exceeding analyst expectations.",
    "The company announced significant layoffs amid declining sales and rising costs.",
    "The board declared a quarterly dividend consistent with prior periods.",
    "We are confident in our long-term growth strategy and expanding market share.",
    "Litigation risks and regulatory uncertainty continue to weigh on the outlook.",
]

# STEP 4: Run each sentence through the model and print results
print("=" * 70)
print("FINBERT SENTIMENT ANALYSIS RESULTS")
print("=" * 70)

for i, sentence in enumerate(sentences, 1):
    result = sentiment(sentence)[0]
    label = result['label']
    confidence = result['score']
    
    # Color-code the output so it's easy to scan
    if label == "positive":
        symbol = "🟢"
    elif label == "negative":
        symbol = "🔴"
    else:
        symbol = "⚪"
    
    print(f"\n{symbol} Sentence {i}:")
    print(f"   TEXT:       {sentence}")
    print(f"   SENTIMENT:  {label}")
    print(f"   CONFIDENCE: {confidence:.1%}")

print("\n" + "=" * 70)
print("Done! You just ran your first Hugging Face model.")
print("=" * 70)
