import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CLOUD_CSV = RESULTS_DIR / "cost_latency.csv"
LOCAL_CSV = RESULTS_DIR / "local_model_metrics_scenarios.csv"
EVALUATION_JSON = RESULTS_DIR / "evaluation_results.json"

STRATEGIES = ["zero-shot", "few-shot", "structured"]

# Base names use the underscore form written by automated_eval.py
MODEL_LABELS = {
    "openai_gpt-4.1": "GPT-4.1",
    "anthropic_claude-haiku-5.5": "Claude Haiku 5.5",
    "google_gemini-3-flash-preview": "Gemini 3 Flash",
    "cohere_command-a-plus": "Cohere Command A+",
    "qwen2.5_3b_local": "Qwen 2.5 3B Local",
}

MODEL_LABELS_KEY_LOCAL = "qwen2.5_3b_local"


def pretty_name(raw_name):
    """Turn 'openai_gpt-4.1-few-shot' into 'GPT-4.1 (few-shot)'."""
    for strategy in STRATEGIES:
        suffix = "-" + strategy
        if raw_name.endswith(suffix):
            base = raw_name[: -len(suffix)]
            return f"{MODEL_LABELS.get(base, base)} ({strategy})"
    return MODEL_LABELS.get(raw_name, raw_name)


def save_bar_chart(series, path, title, ylabel, ylim=None, figsize=(11, 6)):
    axis = series.plot(kind="bar", figsize=figsize, title=title)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Model and prompt strategy")
    if ylim is not None:
        axis.set_ylim(*ylim)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def load_latency_summary():
    if not CLOUD_CSV.exists():
        raise FileNotFoundError(f"Benchmark data not found: {CLOUD_CSV.name}")

    df = pd.read_csv(CLOUD_CSV).drop_duplicates()
    required = {"model", "strategy", "latency_ttfb", "latency_full"}
    if not required.issubset(df.columns):
        raise ValueError("Cloud benchmark CSV is missing required columns.")

    df["label"] = [
        pretty_name(f"{model.replace('/', '_')}-{strategy}")
        for model, strategy in zip(df["model"], df["strategy"])
    ]
    summary = df.groupby("label")[["latency_ttfb", "latency_full"]].mean()

    if LOCAL_CSV.exists():
        local_df = pd.read_csv(LOCAL_CSV).drop_duplicates()
        if not local_df.empty and {"strategy", "latency_ttfb", "latency_full"}.issubset(local_df.columns):
            local_df["label"] = [
                pretty_name(f"{MODEL_LABELS_KEY_LOCAL}-{strategy}")
                for strategy in local_df["strategy"]
            ]
            local_summary = local_df.groupby("label")[["latency_ttfb", "latency_full"]].mean()
            summary = pd.concat([summary, local_summary])

    return summary

def main():
    summary = load_latency_summary()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ttfb = summary["latency_ttfb"].dropna().sort_values()
    if not ttfb.empty:
        save_bar_chart(
            ttfb,
            RESULTS_DIR / "ttfb_comparison.png",
            "Average Time to First Token (TTFB) by Model and Prompt Strategy",
            "Time (seconds)",
        )

    full = summary["latency_full"].dropna().sort_values()
    if not full.empty:
        save_bar_chart(
            full,
            RESULTS_DIR / "full_latency_comparison.png",
            "Average Full Response Latency by Model and Prompt Strategy",
            "Time (seconds)",
        )

    if EVALUATION_JSON.exists():
        with EVALUATION_JSON.open("r", encoding="utf-8") as file:
            evaluation_results = json.load(file)
        if not isinstance(evaluation_results, list):
            raise ValueError("Evaluation results must be a JSON list.")

        scores = pd.DataFrame(evaluation_results)
        if not scores.empty and {"model", "overall_average"}.issubset(scores.columns):
            scores["label"] = scores["model"].map(pretty_name)
            scores = scores.sort_values("overall_average", ascending=False)
            scores = scores.set_index("label")
            save_bar_chart(
                scores["overall_average"],
                RESULTS_DIR / "model_score_comparison.png",
                "Average Judge Score by Model and Prompt Strategy",
                "Score (out of 10)",
                ylim=(0, 10),
            )

        rows = []
        for entry in evaluation_results:
            label = pretty_name(entry["model"])
            for scenario in entry.get("scenario_results", []):
                rows.append({
                    "label": label,
                    "scenario": scenario["scenario"],
                    "score": scenario["average_score"],
                })

        if rows:
            pivot = pd.DataFrame(rows).pivot_table(
                index="scenario",
                columns="label",
                values="score",
                aggfunc="mean",
            )
            axis = pivot.plot(
                kind="bar",
                figsize=(14, 7),
                title="Scenario-wise Judge Scores by Model and Prompt Strategy",
            )
            axis.set_ylabel("Score (out of 10)")
            axis.set_xlabel("Customer Support Scenario")
            axis.set_ylim(0, 10)
            plt.xticks(rotation=15)
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / "scenario_performance_comparison.png", dpi=300)
            plt.close()

    print("Charts generated successfully.")
    print(summary.round(3))


if __name__ == "__main__":
    main()