"""Plot paired WAPE changes for a published training-history comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from plot_image_utils import normalize_image_width

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from validate_benchmark_release import validate_release

from retail_forecast.benchmark_registry import PUBLISHED_DIR

IMAGE_ROOT = ROOT / "images" / "benchmarks" / "comparisons"


def _display_name(value: str) -> str:
    return (
        value.replace("Xgboost", "XGBoost")
        .replace("Lightgbm", "LightGBM")
        .replace("Catboost", "CatBoost")
    )


def plot_comparison(comparison_id: str, release_id: str) -> Path:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "figure.titlesize": 14.5,
            "lines.linewidth": 1.8,
        }
    )
    release_root = (
        PUBLISHED_DIR / "comparisons" / comparison_id / "releases" / release_id
    )
    validate_release(release_root)
    manifest = validate_release(release_root)
    comparison = pd.read_csv(release_root / "training_history_comparison.csv")
    comparison = comparison[comparison.comparison_role.eq("breadth")].copy()
    comparison["model_name"] = comparison["model_name"].map(_display_name)
    comparison["delta_pp"] = comparison["WAPE_delta_fixed_window_minus_expanding"] * 100
    fixed_window_weeks = int(manifest["fixed_window_weeks"])

    scenarios = ["grocery", "wine", "garden", "luxury"]
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(8.0, 12.0),
        sharex=True,
        constrained_layout=True,
    )
    for ax, scenario in zip(axes, scenarios, strict=True):
        frame = comparison[comparison.scenario.eq(scenario)].sort_values("delta_pp")
        colors = ["#2166AC" if value >= 0 else "#B2182B" for value in frame.delta_pp]
        bars = ax.barh(frame.model_name, frame.delta_pp, color=colors, alpha=0.88)
        ax.axvline(0, color="#333333", linewidth=1)
        ax.set_xscale("symlog", linthresh=15, linscale=1)
        title = scenario.capitalize()
        if scenario == "luxury":
            title = "Luxury (WAPE only; consult event recall and F1)"
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x", linestyle=":", alpha=0.55)
        ax.margins(x=0.08)
        for bar, value in zip(bars, frame.delta_pp, strict=True):
            negative = value < 0
            ax.annotate(
                f"{value:+.2f}",
                xy=(value, bar.get_y() + bar.get_height() / 2),
                xytext=(-5 if negative else 5, 0),
                textcoords="offset points",
                va="center",
                ha="right" if negative else "left",
                fontsize=10.5,
                color="#111111",
                clip_on=False,
            )
    axes[-1].set_xlabel(
        f"{fixed_window_weeks}-week minus expanding WAPE (percentage points; symlog)"
    )
    fig.suptitle(f"Training history: {fixed_window_weeks}-week vs expanding")
    output = IMAGE_ROOT / comparison_id / release_id
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "webp"):
        path = output / f"fig-01-training-history-wape-delta.{extension}"
        fig.savefig(path, dpi=200)
        normalize_image_width(path)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    output = plot_comparison(args.comparison, args.release)
    print(f"Rendered training-history comparison figure: {output}")


if __name__ == "__main__":
    main()
