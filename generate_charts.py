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

MODEL_NAMES = {
    "openai/gpt-4.1": "GPT-4.1",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    "cohere/command-a-plus": "Cohere Command A+",
    "qwen2.5:3b": "Qwen 2.5 3B (Local)",
    "qwen2.5_3b_local": "Qwen 2.5 3B (Local)"
}


def _save_bar_chart(
    series,
    path,
    title,
    ylabel,
    xlabel,
    figsize=(9, 5),
    ylim=None
):
    axis = series.plot(kind="bar", figsize=figsize, title=title)
    axis.set_ylabel(ylabel)
    axis.set_xlabel(xlabel)
    if ylim is not None:
        axis.set_ylim(*ylim)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    if not CLOUD_CSV.exists():
        raise FileNotFoundError(f"Benchmark data not found: {CLOUD_CSV.name}")

    cloud_df = pd.read_csv(CLOUD_CSV).drop_duplicates()
    required_columns = {"model", "latency_ttfb", "latency_full"}
    if not required_columns.issubset(cloud_df.columns):
        raise ValueError("Cloud benchmark CSV is missing required columns.")

    cloud_summary = cloud_df.groupby("model")[
        ["latency_ttfb", "latency_full"]
    ].mean()

    if LOCAL_CSV.exists():
        local_df = pd.read_csv(LOCAL_CSV).drop_duplicates()
        if not local_df.empty and {"model", "latency_full"}.issubset(local_df.columns):
            local_summary = local_df.groupby("model").agg(
                latency_full=("latency_full", "mean")
            )
            local_summary["latency_ttfb"] = float("nan")
            cloud_summary = pd.concat([cloud_summary, local_summary], axis=0)

    cloud_summary = cloud_summary.rename(index=MODEL_NAMES)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ttfb_data = cloud_summary["latency_ttfb"].dropna()
    if not ttfb_data.empty:
        _save_bar_chart(
            ttfb_data,
            RESULTS_DIR / "ttfb_comparison.png",
            "Average Time to First Token (TTFB)",
            "Time (seconds)",
            "Model"
        )

    if not cloud_summary["latency_full"].dropna().empty:
        _save_bar_chart(
            cloud_summary["latency_full"].dropna(),
            RESULTS_DIR / "full_latency_comparison.png",
            "Average Full Response Latency",
            "Time (seconds)",
            "Model"
        )

    if EVALUATION_JSON.exists():
        with EVALUATION_JSON.open("r", encoding="utf-8") as file:
            evaluation_results = json.load(file)
        if not isinstance(evaluation_results, list):
            raise ValueError("Evaluation results must be a JSON list.")

        score_data = pd.DataFrame(evaluation_results)
        if not score_data.empty and {"model", "overall_average"}.issubset(score_data.columns):
            score_data = score_data.sort_values("overall_average", ascending=False)
            score_data["model"] = score_data["model"].map(
                lambda name: MODEL_NAMES.get(name, name)
                if isinstance(name, str) else name
            )
            score_data = score_data.set_index("model")
            _save_bar_chart(
                score_data["overall_average"],
                RESULTS_DIR / "model_score_comparison.png",
                "Average Model Evaluation Score",
                "Score (out of 10)",
                "Model",
                ylim=(0, 10)
            )

        scenario_rows = []
        for model in evaluation_results:
            for scenario in model.get("scenario_results", []):
                scenario_rows.append({
                    "model": MODEL_NAMES.get(model["model"], model["model"]),
                    "scenario": scenario["scenario"],
                    "score": scenario["average_score"]
                })

        if scenario_rows:
            scenario_df = pd.DataFrame(scenario_rows)
            scenario_pivot = scenario_df.pivot_table(
                index="scenario",
                columns="model",
                values="score",
                aggfunc="mean"
            )
            axis = scenario_pivot.plot(
                kind="bar",
                figsize=(12, 6),
                title="Scenario-wise Model Performance"
            )
            axis.set_ylabel("Score (out of 10)")
            axis.set_xlabel("Customer Support Scenario")
            axis.set_ylim(0, 10)
            plt.xticks(rotation=15)
            plt.tight_layout()
            plt.savefig(
                RESULTS_DIR / "scenario_performance_comparison.png",
                dpi=300
            )
            plt.close()

    print("Charts generated successfully.")
    print("Average latency summary:")
    print(cloud_summary.round(3))


if __name__ == "__main__":
    main()
