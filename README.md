# Financial NLP Research Toolkit

A Python-based financial analysis pipeline that combines three AI model types — sentiment analysis, document summarization, and named entity recognition — to generate automated research digests from live news data.

Built using [Hugging Face Transformers](https://huggingface.co/) and open-source NLP models.

---

## What It Does

Run a single command with any stock ticker:

```bash
python research_digest.py MSFT
```

The tool will:

- Pull recent news headlines for that ticker from Google News
- Score each headline for sentiment using FinBERT (positive / negative / neutral)
- Generate an AI-powered summary of the news landscape
- Extract key entities — companies, people, locations — from the coverage
- Produce a visual sentiment chart saved as a PNG

---

## Tools Included

| Script | Purpose |
|--------|---------|
| `research_digest.py` | Full integrated pipeline — one command, complete research brief |
| `sentiment_radar.py` | Standalone sentiment analysis on live news for any ticker |
| `sentiment_chart.py` | Sentiment scoring with visual tone-shift chart for any document |
| `analyze_earnings.py` | Run FinBERT sentiment analysis on any text file |
| `compare_models.py` | Compare two sentiment models side-by-side on the same text |
| `summarizer.py` | Summarize long financial documents into key takeaways |
| `entity_extractor.py` | Extract people, companies, and locations from financial text |

---

## Models Used

| Model | Task | Parameters |
|-------|------|------------|
| [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) | Financial Sentiment Analysis | 110M |
| [human-centered-summarization/financial-summarization-pegasus](https://huggingface.co/human-centered-summarization/financial-summarization-pegasus) | Financial Document Summarization | 568M |
| [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER) | Named Entity Recognition | 110M |

---

## Installation

**Requirements:** Python 3.11+

```bash
# Clone the repository
git clone https://github.com/jsaucedo1984/finbert-lab.git
cd finbert-lab

# Install dependencies
pip install transformers torch feedparser matplotlib sentencepiece
```

Models download automatically on first run.

---

## Usage Examples

### Full Research Digest
```bash
python research_digest.py AAPL
python research_digest.py TSLA
python research_digest.py MSFT
```

### Sentiment Analysis on a Document
```bash
python analyze_earnings.py earnings_transcript.txt
```

### Sentiment Chart
```bash
python sentiment_chart.py earnings_transcript.txt
```

### Summarize a Financial Document
```bash
python summarizer.py earnings_transcript.txt
```

### Extract Entities
```bash
python entity_extractor.py earnings_transcript.txt
```

---

## Sample Output

```
======================================================================
  📊 RESEARCH DIGEST: MSFT
======================================================================

📝 SUMMARY:
   Is Microsoft Stock a Buy, a Sell, or Valued?

🔍 SENTIMENT:
   🟢 Positive: 2 (10%)
   🔴 Negative: 3 (15%)
   ⚪ Neutral:  15 (75%)
   📉 OVERALL LEAN: NEGATIVE

📰 TOP HEADLINES:
   🔴 (96.6%) Microsoft Corporation Stock Dips Amid Credit Downgrade Concern
   🔴 (96.1%) Microsoft Stock Slips as Nadella Takes a Hand in Development

🏷️ KEY ENTITIES:
   🏢 COMPANIES: Microsoft (12x), Yahoo Finance (4x), Gates Foundation (1x)
   👤 PEOPLE: Bill Ackman (1x)
   📍 LOCATIONS: India (1x)
======================================================================
```

---

## Project Background

This project was built as a hands-on learning exercise in applied NLP for financial analysis. Each phase added a new capability:

1. **Sentiment Analysis** — Scoring financial text for positive, negative, and neutral tone
2. **Model Comparison** — Evaluating multiple models on the same data to understand tradeoffs
3. **Live Data Integration** — Pulling real-time news and analyzing it automatically
4. **Summarization** — Condensing long financial documents into key takeaways
5. **Named Entity Recognition** — Extracting structured data (companies, people, locations) from unstructured text
6. **Pipeline Integration** — Chaining all three model types into one automated research tool

---

## Technologies

- Python 3.11
- Hugging Face Transformers
- PyTorch
- Matplotlib
- Feedparser

---

## License

MIT
