
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
CSV_FILE = BASE_DIR / "results" / "cost_latency.csv"
OUTPUT_DIR = BASE_DIR / "results"

# Read benchmark data
df = pd.read_csv(CSV_FILE)

# Keep only the final models used in the assignment
final_models = [
    "openai/gpt-4.1",
    "anthropic/claude-haiku-5.5",
    "google/gemini-3-flash-preview",
    "cohere/command-a-plus"
]

df = df[df["model"].isin(final_models)].copy()

# Remove exact duplicate measurements
df = df.drop_duplicates()

# Calculate average latency for each model
summary = df.groupby("model")[
    ["latency_ttfb", "latency_full"]
].mean()

# Make model names easier to read
summary.index = summary.index.map({
    "openai/gpt-4.1": "GPT-4.1",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    "cohere/command-a-plus": "Cohere Command A+"
})

# Chart 1: TTFB
summary["latency_ttfb"].plot(
    kind="bar",
    figsize=(9, 5),
    title="Average Time to First Token (TTFB)"
)
plt.ylabel("Time (seconds)")
plt.xlabel("Model")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ttfb_comparison.png", dpi=300)
plt.show()
plt.close()

# Chart 2: Full response latency
summary["latency_full"].plot(
    kind="bar",
    figsize=(9, 5),
    title="Average Full Response Latency"
)
plt.ylabel("Time (seconds)")
plt.xlabel("Model")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "full_latency_comparison.png", dpi=300)
plt.show()
plt.close()

print("Charts generated successfully!")
print(summary.round(3))
