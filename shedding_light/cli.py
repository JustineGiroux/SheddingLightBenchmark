#!/usr/bin/env python3
"""Command-line interface for the Shedding Light Benchmark.

Usage:
  shedding-light download [--data-dir <path>]
  shedding-light evaluate --input-dir <path> --output-dir <path> [--full]
  shedding-light figures  --output-dir <path> [--add-model <path>]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

log = logging.getLogger(__name__)


def cmd_download(args):
    """Download benchmark data (GT, precomputed results, masks) from Hugging Face Hub."""
    from .data import download, set_data_dir

    if args.data_dir:
        set_data_dir(args.data_dir)

    subsets = args.subsets if args.subsets else None
    download(subsets=subsets, force=args.force)
    log.info("Download complete.")


def cmd_evaluate(args):
    """Run the evaluation pipeline on inpainted images."""
    from .detect import SAM3Detector, extract_probe
    from .ldo import (
        CookTorrLightDirection, create_sphere_mask, create_sphere_normals,
        compute_sh_light_direction, PROBE_MASK_RADIUS,
    )
    from .io_utils import compute_angular_error, save_json, load_image
    from .multilum import set_datapath, ensure_probes_downloaded
    from .data import ensure_gt, set_data_dir

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.data_dir:
        set_datapath(args.data_dir)

    # --- Step 1: Find inpainted images ---
    image_paths = sorted(input_dir.rglob("dir_*_inpainted.png"))
    if not image_paths:
        image_paths = sorted(input_dir.rglob("dir_*.png"))
    if not image_paths:
        log.error("No inpainted images found in %s", input_dir)
        sys.exit(1)

    log.info("Found %d inpainted images", len(image_paths))

    # --- Step 2: Detection + probe extraction ---
    probe_dir = output_dir / "probes"
    existing_probes = set(p.stem for p in probe_dir.rglob("*_probe.png")) if probe_dir.exists() else set()

    need_detection = [p for p in image_paths
                      if f"dir_{p.stem.split('_')[1]}_probe" not in existing_probes
                      or not (probe_dir / p.parent.name / f"dir_{p.stem.split('_')[1]}_probe.png").exists()]

    if need_detection:
        log.info("Detecting spheres in %d images...", len(need_detection))
        detector = SAM3Detector(device=args.device)
        detector.detect_and_extract_probes(need_detection, output_dir)

    # --- Step 3: LDO (light direction optimisation) ---
    probe_paths = sorted((output_dir / "probes").rglob("*_probe.png"))
    if not probe_paths:
        log.error("No probes extracted — detection may have failed on all images.")
        sys.exit(1)

    log.info("Running light direction optimisation on %d probes...", len(probe_paths))
    ldo_results = []

    batch_size = args.batch_size
    for i in range(0, len(probe_paths), batch_size):
        batch_paths = probe_paths[i:i + batch_size]
        images = np.stack([load_image(p, apply_gamma=True) for p in batch_paths])

        model = CookTorrLightDirection(
            batch_size=len(batch_paths),
            mask_radius=PROBE_MASK_RADIUS,
        )
        light_dirs, _ = model.train_loop(
            images, n_iterations=args.iterations, device=args.device,
        )

        for j, probe_path in enumerate(batch_paths):
            scene = probe_path.parent.name
            dir_id = int(probe_path.stem.split("_")[1])
            ldo_results.append({
                "scene": scene,
                "direction_id": dir_id,
                "direction_lumiere_x": float(light_dirs[j, 0]),
                "direction_lumiere_y": float(light_dirs[j, 1]),
                "direction_lumiere_z": float(light_dirs[j, 2]),
                "renderer": "CookTorrLightDirection",
            })

    ldo_path = output_dir / "light_directions.json"
    save_json(ldo_results, str(ldo_path))
    log.info("Light directions saved to %s", ldo_path)

    # --- Step 4: Compare with GT (auto-download if needed) ---
    gt_path = args.gt_data
    if not gt_path:
        try:
            gt_dir = ensure_gt()
            gt_path = str(gt_dir / "real_probe_light_direction.json")
        except FileNotFoundError:
            log.warning("GT data not available — skipping angular error comparison.")

    if gt_path and Path(gt_path).exists():
        gt_data = json.loads(Path(gt_path).read_text())
        gt_lookup = {}
        for entry in gt_data:
            key = (entry.get("scene", ""), entry.get("direction_id", -1))
            gt_lookup[key] = np.array([
                entry["direction_lumiere_x"],
                entry["direction_lumiere_y"],
                entry["direction_lumiere_z"],
            ])

        errors = []
        for entry in ldo_results:
            key = (entry["scene"], entry["direction_id"])
            if key in gt_lookup:
                est = np.array([
                    entry["direction_lumiere_x"],
                    entry["direction_lumiere_y"],
                    entry["direction_lumiere_z"],
                ])
                err = float(compute_angular_error(est, gt_lookup[key]))
                entry["angular_error_deg"] = err
                errors.append(err)

        if errors:
            errors = np.array(errors)
            log.info(
                "Angular error — Median: %.1f°  Mean: %.1f°  Std: %.1f°  N: %d",
                np.median(errors), np.mean(errors), np.std(errors), len(errors),
            )

        save_json(ldo_results, str(ldo_path))

    # --- Step 5: Full metrics (optional) ---
    if args.full:
        _run_full_metrics(output_dir, probe_paths, args)

    log.info("Results saved to %s/", output_dir)


def _run_full_metrics(output_dir, probe_paths, args):
    """Run colour, SH, brightspots, KL metrics."""
    from .metrics.colour import compute_for_probe_pair as colour_pair
    from .metrics.sh import compute_sh_for_probe
    from .metrics.brightspots import compute_for_probe as brightspot_probe
    from .metrics.kl import compute_for_probe_pair as kl_pair
    from .io_utils import save_json
    from .multilum import set_datapath, ensure_probes_downloaded, probepath

    if args.data_dir:
        set_datapath(args.data_dir)

    scenes = list(set(p.parent.name for p in probe_paths))

    log.info("Running full metrics (colour, SH, brightspots, KL)...")

    log.info("Downloading GT probes if needed...")
    ensure_probes_downloaded(scenes, material="gray", size=256, hdr=False)

    sh_results = []
    brightspot_results = []
    colour_results = []
    kl_results = []

    for probe_path in tqdm(probe_paths, desc="Computing metrics"):
        scene = probe_path.parent.name
        dir_id = int(probe_path.stem.split("_")[1])
        gt_probe = probepath(scene, dir_id, material="gray", size=256, hdr=False)

        sh_result = compute_sh_for_probe(probe_path)
        sh_result.update({"scene": scene, "direction_id": dir_id})
        sh_results.append(sh_result)

        bs_result = brightspot_probe(probe_path)
        bs_result.update({"scene": scene, "direction_id": dir_id})
        brightspot_results.append(bs_result)

        if Path(gt_probe).exists():
            col_result = colour_pair(probe_path, gt_probe)
            col_result.update({"scene": scene, "direction_id": dir_id})
            colour_results.append(col_result)

            kl_result = kl_pair(probe_path, gt_probe)
            kl_result.update({"scene": scene, "direction_id": dir_id})
            kl_results.append(kl_result)

    save_json(sh_results, str(output_dir / "sh_coefficients.json"))
    save_json(brightspot_results, str(output_dir / "brightspots.json"))
    if colour_results:
        save_json(colour_results, str(output_dir / "colour_metrics.json"))
    if kl_results:
        save_json(kl_results, str(output_dir / "kl_metrics.json"))

    log.info(
        "Full metrics — SH: %d  Brightspots: %d  Colour: %d  KL: %d",
        len(sh_results), len(brightspot_results), len(colour_results), len(kl_results),
    )


def cmd_figures(args):
    """Generate comparison figures (boxenplots) from pre-computed results."""
    from .analysis.figures import generate_boxenplot
    from .io_utils import read_json
    from .data import ensure_gt, find_results_file, load_precomputed, set_data_dir
    from .models import display_name

    if args.data_dir:
        set_data_dir(args.data_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kind = args.results
    models = {
        display_name(model_id): data
        for model_id, data in load_precomputed(kind).items()
    }
    log.info("Loaded %s results for %d precomputed models", kind, len(models))

    if args.add_model:
        add_path = Path(args.add_model)
        ldo_file = find_results_file(add_path, kind)
        if ldo_file is None:
            log.error(
                "No light direction results found at %s (expected light_directions.json "
                "or <name>_%s_light_directions.json)", add_path, kind,
            )
            sys.exit(1)
        model_name = args.model_name or (add_path.stem if add_path.is_file() else add_path.name)
        models[model_name] = read_json(str(ldo_file))
        log.info("Added model: %s", model_name)

    if not models:
        log.error("No model data found.")
        sys.exit(1)

    gt_dir = ensure_gt()
    gt_file = gt_dir / "real_probe_light_direction.json"
    if not gt_file.exists():
        log.error("GT light direction file not found: %s", gt_file)
        sys.exit(1)

    gt_data = read_json(str(gt_file))

    log.info("Generating figures for %d models...", len(models))
    generate_boxenplot(models, gt_data, output_dir, metric="angular_error")

    log.info("Figures saved to %s/", output_dir)


def main():
    parser = argparse.ArgumentParser(
        prog="shedding-light",
        description="Shedding Light Benchmark — evaluate lighting understanding in generative image models",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- download ---
    dl_parser = subparsers.add_parser(
        "download", help="Download benchmark data from Hugging Face Hub",
    )
    dl_parser.add_argument(
        "--subsets", nargs="+",
        choices=["gt", "precomputed", "masks", "inpainted_images"],
        help="Which data subsets to download (default: gt, precomputed, masks)",
    )
    dl_parser.add_argument("--data-dir", help="Local directory for benchmark data")
    dl_parser.add_argument("--force", action="store_true", help="Re-download even if present")

    # --- evaluate ---
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate inpainted images")
    eval_parser.add_argument("--input-dir", required=True, help="Directory with inpainted images")
    eval_parser.add_argument("--output-dir", required=True, help="Output directory for results")
    eval_parser.add_argument("--gt-data", help="Path to GT light direction JSON (auto-downloaded if omitted)")
    eval_parser.add_argument("--data-dir", help="Local Multilum cache directory")
    eval_parser.add_argument("--full", action="store_true", help="Run all metrics (colour, SH, KL)")
    eval_parser.add_argument("--device", default="cuda", help="Torch device")
    eval_parser.add_argument("--batch-size", type=int, default=16, help="LDO batch size")
    eval_parser.add_argument("--iterations", type=int, default=1500, help="LDO optimisation steps")

    # --- figures ---
    fig_parser = subparsers.add_parser("figures", help="Generate comparison figures")
    fig_parser.add_argument("--output-dir", required=True, help="Output directory for figures")
    fig_parser.add_argument("--add-model", help="Path to your model's results directory (or JSON file)")
    fig_parser.add_argument("--model-name", help="Display name for your model")
    fig_parser.add_argument(
        "--results", choices=["probe", "chrome_pos_probe"], default="probe",
        help="Which precomputed results to plot: diffuse probe at the matte-probe "
             "position (default) or at the chrome-probe position",
    )
    fig_parser.add_argument("--data-dir", help="Benchmark data directory (default: $SHEDDING_LIGHT_DATA or ./data)")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.command == "download":
        cmd_download(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "figures":
        cmd_figures(args)


if __name__ == "__main__":
    main()
