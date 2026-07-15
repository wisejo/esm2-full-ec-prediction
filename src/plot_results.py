import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_RUN = "level4_transformer_head_cap100_s1234"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the level-4 experiment results.")
    parser.add_argument(
        "--results_dir",
        default="results",
    )
    parser.add_argument(
        "--screen_summary",
        default=(
            "results/screen_summary.csv"
        ),
    )
    parser.add_argument("--run_name", default=DEFAULT_RUN)
    parser.add_argument("--assets_dir", default="assets")
    return parser.parse_args()


def plot_learning_curves(training: pd.DataFrame, output_path: Path) -> None:
    epochs = training["epoch"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, training["train_loss"], marker="o", label="Train loss")
    axes[0].plot(epochs, training["valid_loss"], marker="s", label="Validation loss")
    axes[0].axvline(8, color="#555555", linestyle="--", linewidth=1, label="Best epoch")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCEWithLogitsLoss (log scale)")
    axes[0].set_title("Training and Validation Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        epochs,
        training["valid_full_micro_f1"],
        marker="o",
        label="Full-label micro F1",
    )
    axes[1].plot(
        epochs,
        training["valid_full_macro_f1"],
        marker="s",
        label="Full-label macro F1",
    )
    axes[1].plot(
        epochs,
        training["valid_full_exact_match"],
        marker="^",
        label="Exact match",
    )
    axes[1].axvline(8, color="#555555", linestyle="--", linewidth=1, label="Best epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation score")
    axes[1].set_ylim(0.45, 1.0)
    axes[1].set_title("Validation Performance")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_screening(screening: pd.DataFrame, output_path: Path) -> None:
    display_names = {
        "bce": "BCE",
        "pos_weight_cap20": "Weighted BCE\ncap 20",
        "pos_weight_cap100": "Weighted BCE\ncap 100",
    }
    ordered = screening.set_index("candidate").loc[list(display_names)].reset_index()
    x_labels = [display_names[name] for name in ordered["candidate"]]

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    bars = axis.bar(x_labels, ordered["full_micro_f1"], color=["#6C757D", "#4C78A8", "#2A9D8F"])
    axis.set_ylabel("Validation full-label micro F1")
    axis.set_ylim(0.0, 0.6)
    axis.set_title("Level-4 Loss Screening")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, ordered["full_micro_f1"]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_final_metrics(summary: dict, output_path: Path) -> None:
    metrics = summary["test_full_label_metrics"]
    names = ["Micro F1", "Macro F1", "Sample F1", "Exact match"]
    values = [
        metrics["micro_f1"],
        metrics["macro_f1"],
        metrics["sample_f1"],
        metrics["exact_match"],
    ]
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    bars = axis.bar(names, values, color=["#2A9D8F", "#E9C46A", "#4C78A8", "#E76F51"])
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Test score")
    axis.set_title("Full-Label Test Performance")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.018,
            f"{value:.4f}",
            ha="center",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_label_support(support: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    bars = axis.bar(support["support_group"], support["label_count"], color="#4C78A8")
    axis.set_xlabel("Train examples per EC label")
    axis.set_ylabel("Number of EC labels")
    axis.set_title("Train-Label Support Distribution")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, support["label_count"]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 25,
            f"{int(value):,}",
            ha="center",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_common_label_f1(class_metrics: pd.DataFrame, output_path: Path) -> None:
    common = class_metrics.nlargest(15, "support").sort_values("support")
    figure, axis = plt.subplots(figsize=(8.2, 6.2))
    bars = axis.barh(common["class"], common["f1"], color="#2A9D8F")
    axis.set_xlim(0.0, 1.05)
    axis.set_xlabel("Test F1")
    axis.set_ylabel("Full EC label")
    axis.set_title("F1 For The 15 Most Common Test Labels")
    axis.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, common["f1"]):
        axis.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    training_path = results_dir / f"{args.run_name}_training_log.csv"
    learning_curve_path = assets_dir / "learning_curves.png"
    screen_path = Path(args.screen_summary)
    screening_plot_path = assets_dir / "loss_screening.png"
    final_metrics_path = results_dir / "final_metrics_summary.json"
    support_path = results_dir / "train_label_support_summary.csv"
    class_metrics_path = results_dir / f"{args.run_name}_test_class_metrics.csv"

    plot_learning_curves(pd.read_csv(training_path), learning_curve_path)
    plot_screening(pd.read_csv(screen_path), screening_plot_path)
    with final_metrics_path.open("r", encoding="utf-8") as handle:
        plot_final_metrics(json.load(handle), assets_dir / "final_test_metrics.png")
    plot_label_support(pd.read_csv(support_path), assets_dir / "label_support_distribution.png")
    plot_common_label_f1(pd.read_csv(class_metrics_path), assets_dir / "common_label_f1.png")
    print(
        {
            "learning_curves": str(learning_curve_path),
            "loss_screening": str(screening_plot_path),
            "final_metrics": str(assets_dir / "final_test_metrics.png"),
            "label_support": str(assets_dir / "label_support_distribution.png"),
            "common_label_f1": str(assets_dir / "common_label_f1.png"),
        }
    )


if __name__ == "__main__":
    main()
