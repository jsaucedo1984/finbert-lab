import sys
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

if len(sys.argv) < 2:
    print("Usage: python entity_extractor.py <filename.txt>")
    sys.exit(1)

filename = sys.argv[1]

try:
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print(f"Error: Could not find '{filename}'")
    sys.exit(1)

print(f"Loaded: {filename}")
print(f"Total characters: {len(text)}\n")

# Load NER model
print("Loading NER model...")
tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
print("Model loaded!\n")

# Run NER on the text (process in chunks to avoid length limits)
import re
sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]

all_entities = []
for sentence in sentences:
    results = ner(sentence)
    for entity in results:
        all_entities.append({
            "text": entity["word"],
            "type": entity["entity_group"],
            "confidence": entity["score"]
        })

        # Organize entities by type
from collections import Counter

entity_types = {"PER": [], "ORG": [], "LOC": [], "MISC": []}
for entity in all_entities:
    if entity["type"] in entity_types:
        entity_types[entity["type"]].append(entity["text"])

# Print results
print("=" * 70)
print(f"ENTITIES FOUND: {filename}")
print("=" * 70)

labels = {"PER": "👤 PEOPLE", "ORG": "🏢 ORGANIZATIONS", "LOC": "📍 LOCATIONS", "MISC": "🔖 MISCELLANEOUS"}

for entity_type, entries in entity_types.items():
    counts = Counter(entries)
    print(f"\n{labels[entity_type]} ({len(counts)} unique):")
    for name, count in counts.most_common(15):
        print(f"   {name} ({count}x)")

print(f"\n📊 Total entities found: {len(all_entities)}")
print("=" * 70)