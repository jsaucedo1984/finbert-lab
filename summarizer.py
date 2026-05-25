import sys
from transformers import PegasusTokenizer, PegasusForConditionalGeneration

# Check for filename
if len(sys.argv) < 2:
    print("Usage: python summarizer.py <filename.txt>")
    print("Example: python summarizer.py micron_q2_2026.txt")
    sys.exit(1)

filename = sys.argv[1]

# Read the file
try:
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print(f"Error: Could not find '{filename}'")
    sys.exit(1)

print(f"Loaded: {filename}")
print(f"Total characters: {len(text)}\n")

# Load the summarization model
print("Loading financial summarization model... (this may take a minute the first time)")
model_name = "human-centered-summarization/financial-summarization-pegasus"
tokenizer = PegasusTokenizer.from_pretrained(model_name)
model = PegasusForConditionalGeneration.from_pretrained(model_name)
print("Model loaded!\n")

# Split text into chunks the model can handle
max_chunk = 400  # words per chunk
words = text.split()
chunks = []
for i in range(0, len(words), max_chunk):
    chunk = " ".join(words[i:i + max_chunk])
    chunks.append(chunk)

print(f"Split into {len(chunks)} chunks for summarization.\n")

# Summarize each chunk
print("=" * 70)
print(f"SUMMARY: {filename}")
print("=" * 70)

for i, chunk in enumerate(chunks, 1):
    input_ids = tokenizer(chunk, return_tensors="pt", max_length=512, truncation=True).input_ids
    output = model.generate(input_ids, max_length=64, num_beams=5, early_stopping=True)
    summary = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n📌 Section {i}/{len(chunks)}:")
    print(f"   {summary}")

print("\n" + "=" * 70)
print("Done!")

