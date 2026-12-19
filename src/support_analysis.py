from pathlib import Path
import re
import json
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
CHART_DIR = REPORT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
tickets = pd.read_csv(DATA_DIR / "tickets.csv")
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

with open(DATA_DIR / "help_center.json", "r") as file:
    help_center = json.load(file)

print("Customer Support Analysis")
print("=" * 45)

# 1. Ticket category analysis
category_counts = tickets["category"].fillna("unknown").value_counts()

print("\n1. Support Tickets by Category")
print(category_counts.to_string())

plt.figure(figsize=(9, 5))
category_counts.plot(kind="bar")
plt.title("Customer Support Tickets by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHART_DIR / "support_ticket_categories.png")
plt.close()

# 2. Customer rating analysis
interactions["rating"] = pd.to_numeric(
    interactions["rating"], errors="coerce"
)

average_rating = interactions["rating"].mean()
rating_counts = interactions["rating"].value_counts().sort_index()

print("\n2. Customer Rating Analysis")
print(f"Average customer rating: {average_rating:.2f}/5")
print("\nRating distribution:")
print(rating_counts.to_string())

plt.figure(figsize=(8, 5))
rating_counts.plot(kind="bar")
plt.title("Customer Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "customer_rating_distribution.png")
plt.close()

# 3. Common complaint keywords
stop_words = {
    "the", "is", "a", "an", "to", "for", "of", "and", "i",
    "my", "this", "it", "in", "on", "was", "with", "do",
    "how", "can", "me", "we", "are", "be", "not", "have",
    "has", "been", "that", "order"
}

all_words = []

for text in tickets["text"].dropna():
    words = re.findall(r"[a-zA-Z]+", str(text).lower())
    all_words.extend(
        word for word in words
        if word not in stop_words and len(word) > 2
    )

top_keywords = Counter(all_words).most_common(15)

print("\n3. Most Common Support Keywords")
for word, count in top_keywords:
    print(f"{word}: {count}")

# 4. Help centre document count
print(f"\n4. Help Centre Documents: {len(help_center)}")

# Save summary
summary = [
    "ZOMATO ORDER INTELLIGENCE - CUSTOMER SUPPORT ANALYSIS",
    "=" * 55,
    f"Total support tickets: {len(tickets)}",
    f"Total customer interactions: {len(interactions)}",
    f"Average customer rating: {average_rating:.2f}/5",
    f"Help centre documents: {len(help_center)}",
    "",
    "Ticket categories:",
    category_counts.to_string(),
    "",
    "Top support keywords:",
]

summary.extend(
    f"{word}: {count}" for word, count in top_keywords
)

summary_path = REPORT_DIR / "support_analysis_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\nAnalysis completed successfully.")
print(f"Summary saved to: {summary_path}")
print(f"Charts saved to: {CHART_DIR}")
