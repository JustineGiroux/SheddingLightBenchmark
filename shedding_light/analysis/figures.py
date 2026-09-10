"""Figure generation for the Shedding Light benchmark — boxenplots and comparisons."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..io_utils import compute_angular_error

log = logging.getLogger(__name__)


def build_comparison_dataframe(models, gt_data, metric="angular_error"):
    """Build a DataFrame comparing model predictions to GT.

    Args:
        models: dict of {model_name: list of result dicts}.
        gt_data: list of GT result dicts.
        metric: which metric to compute ("angular_error").

    Returns:
        DataFrame with columns: model, scene, direction_id, angular_error_deg.
    """
    gt_lookup = {}
    for entry in gt_data:
        key = (entry.get("scene", ""), entry.get("direction_id", -1))
        gt_lookup[key] = np.array([
            entry["direction_lumiere_x"],
            entry["direction_lumiere_y"],
            entry["direction_lumiere_z"],
        ])

    rows = []
    for model_name, results in models.items():
        for entry in results:
            key = (entry.get("scene", ""), entry.get("direction_id", -1))
            if key not in gt_lookup:
                continue

            est = np.array([
                entry["direction_lumiere_x"],
                entry["direction_lumiere_y"],
                entry["direction_lumiere_z"],
            ])
            gt = gt_lookup[key]
            err = float(compute_angular_error(est, gt))

            rows.append({
                "model": model_name,
                "scene": key[0],
                "direction_id": key[1],
                "angular_error_deg": err,
            })

    return pd.DataFrame(rows)


def generate_boxenplot(models, gt_data, output_dir, metric="angular_error"):
    """Generate a boxenplot comparing angular errors across models.

    Args:
        models: dict of {model_name: list of result dicts}.
        gt_data: list of GT result dicts.
        output_dir: directory to save figures.
        metric: which metric to plot.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = build_comparison_dataframe(models, gt_data, metric)
    if df.empty:
        log.warning("No matching (scene, direction_id) pairs between models and GT.")
        return

    model_order = (
        df.groupby("model")["angular_error_deg"]
        .median()
        .sort_values()
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(max(8, len(model_order) * 0.8), 6))
    sns.boxenplot(
        data=df,
        x="model",
        y="angular_error_deg",
        order=model_order,
        ax=ax,
        palette="viridis",
    )
    ax.set_xlabel("")
    ax.set_ylabel("Angular Error (degrees)")
    ax.set_title("Light Direction Estimation — Angular Error")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    fig_path = output_dir / "angular_error_boxenplot.pdf"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    fig.savefig(fig_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    log.info("Boxenplot saved to %s", fig_path)

    summary = df.groupby("model")["angular_error_deg"].agg(
        ["median", "mean", "std", "count"]
    ).reindex(model_order)
    summary_path = output_dir / "angular_error_summary.csv"
    summary.to_csv(summary_path)
    log.info("Summary saved to %s", summary_path)
