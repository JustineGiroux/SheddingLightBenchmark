#!/usr/bin/env python3
"""Upload a staged copy of the benchmark data to the Hugging Face Hub.

Small subsets (gt, precomputed, README) are uploaded in one commit each.
The two large subsets (masks, inpainted_images) are uploaded scene-batch by
scene-batch with retries, which is what worked reliably for ~120 GB across a
flaky connection.  Re-running skips batches whose files are already present.

Usage:
    python3 scripts/upload_hf_dataset.py --staging /scratch/$USER/hf_staging/SheddingLightBenchmark
    python3 scripts/upload_hf_dataset.py --subsets gt precomputed readme
"""

import argparse
import os
import sys
import time

from huggingface_hub import HfApi

DEFAULT_REPO = "JueGiroux/SheddingLightBenchmark"
SCENES_PER_BATCH = 100


def upload_with_retry(api, repo, folder_path, path_in_repo, allow_patterns=None, max_retries=4):
    for attempt in range(max_retries):
        try:
            api.upload_folder(
                folder_path=folder_path, path_in_repo=path_in_repo,
                repo_id=repo, repo_type="dataset", allow_patterns=allow_patterns,
            )
            return True
        except Exception as e:  # noqa: BLE001 — network errors of many types
            if "No files have been modified" in str(e):
                return True
            wait = 30 * (2 ** attempt)
            print(f"  retry {attempt + 1}/{max_retries}: {type(e).__name__}: {e} — waiting {wait}s", flush=True)
            time.sleep(wait)
    print("  FAILED after retries", flush=True)
    return False


def upload_scene_batches(api, repo, local_dir, path_in_repo):
    scenes = sorted(d for d in os.listdir(local_dir) if os.path.isdir(os.path.join(local_dir, d)))
    n_batches = (len(scenes) + SCENES_PER_BATCH - 1) // SCENES_PER_BATCH
    ok = True
    for i in range(0, len(scenes), SCENES_PER_BATCH):
        batch = scenes[i:i + SCENES_PER_BATCH]
        print(f"=== {path_in_repo}: batch {i // SCENES_PER_BATCH + 1}/{n_batches} ({len(batch)} scenes)", flush=True)
        patterns = [f"{scene}/*" for scene in batch]
        ok &= upload_with_retry(api, repo, local_dir, path_in_repo, allow_patterns=patterns)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staging", default=f"/scratch/{os.environ.get('USER', '')}/hf_staging/SheddingLightBenchmark")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--subsets", nargs="+", default=["readme", "gt", "precomputed", "masks", "inpainted_images"],
                        choices=["readme", "gt", "precomputed", "masks", "inpainted_images"])
    args = parser.parse_args()

    api = HfApi()
    ok = True
    if "readme" in args.subsets:
        api.upload_file(path_or_fileobj=os.path.join(args.staging, "README.md"), path_in_repo="README.md",
                        repo_id=args.repo, repo_type="dataset")
        print("README.md uploaded", flush=True)
    for subset in ("gt", "precomputed"):
        if subset in args.subsets:
            print(f"=== {subset}", flush=True)
            ok &= upload_with_retry(api, args.repo, os.path.join(args.staging, subset), subset)
    if "masks" in args.subsets:
        ok &= upload_scene_batches(api, args.repo, os.path.join(args.staging, "masks"), "masks")
    if "inpainted_images" in args.subsets:
        root = os.path.join(args.staging, "inpainted_images")
        for model_id in sorted(os.listdir(root)):
            ok &= upload_scene_batches(api, args.repo, os.path.join(root, model_id), f"inpainted_images/{model_id}")

    print("\n=== ALL UPLOADS COMPLETE ===" if ok else "\n=== FINISHED WITH FAILURES ===", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
