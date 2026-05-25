import feedparser
import sys

ticker = sys.argv[1] if len(sys.argv) > 1 else "MSFT"

url = f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
feed = feedparser.parse(url)

print(f"Headlines for: {ticker}\n")
for i, entry in enumerate(feed.entries[:10], 1):
    print(f"{i}. {entry.title}")
    print(f"   {entry.published}\n")
