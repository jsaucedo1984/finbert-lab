# compare_models.py
# Runs TWO financial sentiment models on the same text and compares results
# Usage: python compare_models.py micron_q2_2026.txt
# Save this file in D:\Fun\Claude\finbert-lab\

import sys
import re

# STEP 1: Check that the user provided a filename
if len(sys.argv) < 2:
    print("Usage: python compare_models.py <filename.txt>")
    sys.exit(1)

filename = sys.argv[1]

# STEP 2: Read the text file
try:
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print(f"Error: Could not find '{filename}'")
    sys.exit(1)

# STEP 3: Split into sentences
sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]
print(f"Loaded {len(sentences)} sentences from: {filename}\n")

# STEP 4: Load BOTH models
from transformers import pipeline

print("Loading Model 1: FinBERT...")
model_1 = pipeline("sentiment-analysis", model="ProsusAI/finbert")
print("Loading Model 2: DistilRoBERTa Financial...")
# THIS IS THE ONLY LINE THAT CHANGES - a different model name
model_2 = pipeline("sentiment-analysis", model="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis")
print("Both models loaded!\n")

# STEP 5: Run both models on each sentence and compare
print("=" * 80)
print(f"MODEL COMPARISON: {filename}")
print("=" * 80)

agree_count = 0
disagree_count = 0

for i, sentence in enumerate(sentences, 1):
    result_1 = model_1(sentence)[0]
    result_2 = model_2(sentence)[0]

    label_1 = result_1['label']
    label_2 = result_2['label']
    conf_1 = result_1['score']
    conf_2 = result_2['score']

    # Check if they agree
    if label_1 == label_2:
        agree_count += 1
        match = "AGREE"
    else:
        disagree_count += 1
        match = "<<< DISAGREE >>>"

    short_text = sentence[:70] + "..." if len(sentence) > 70 else sentence

    print(f"\n[{i}/{len(sentences)}] {short_text}")
    print(f"   FinBERT:       {label_1:<10} ({conf_1:.1%})")
    print(f"   DistilRoBERTa: {label_2:<10} ({conf_2:.1%})")
    print(f"   Verdict:       {match}")

# STEP 6: Print comparison summary
print("\n" + "=" * 80)
print("COMPARISON SUMMARY")
print("=" * 80)
print(f"  Total sentences:    {len(sentences)}")
print(f"  Models AGREE:       {agree_count} ({agree_count/len(sentences):.0%})")
print(f"  Models DISAGREE:    {disagree_count} ({disagree_count/len(sentences):.0%})")

if disagree_count == 0:
    print(f"\n  Both models are fully aligned. High confidence in the results.")
elif disagree_count / len(sentences) < 0.2:
    print(f"\n  Strong agreement. The {disagree_count} disagreement(s) are worth investigating.")
else:
    print(f"\n  Significant disagreement. Review the flagged sentences manually.")
print("=" * 80)
