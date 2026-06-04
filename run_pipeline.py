"""
RUN_PIPELINE.PY — Master Orchestrator
=======================================
Runs all 9 stages of the pre-training data pipeline.

Usage:
    python run_pipeline.py              # Run all steps
    python run_pipeline.py --step 3     # Run only Step 3
    python run_pipeline.py --from 4     # Run Step 4 onwards
    python run_pipeline.py --list       # List all steps
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

STEPS = {
    1   : ("Download Common Crawl WET files",        "src.s01_downloader",            "download_all"),
    2   : ("Extract text from WET files",            "src.s02_extractor",             "extract_all"),
    3   : ("Quality filtering (C4/RefinedWeb)",      "src.s03_quality_filter",        "filter_all"),
    "3b": ("Multilingual routing (10 languages)",    "src.s03b_multilingual_filter",  "multilingual_filter_all"),
    4   : ("MinHash LSH deduplication",              "src.s04_deduplication",         "deduplicate_all"),
    "4b": ("FAISS semantic deduplication",           "src.s04b_faiss_semantic_dedup", "semantic_dedup_all"),
    5   : ("Export to Parquet shards",               "src.s05_export",                "export_all"),
    6   : ("Benchmark contamination detection",      "src.s06_contamination_detection","detect_all"),
    7   : ("Synthetic data curation",                "src.s07_synthetic_data",        "generate_all_synthetic"),
    8   : ("Annotation & QA workflow",               "src.s08_annotation_qa",         "annotate_all"),
    9   : ("Provenance tracking & versioning",       "src.s09_provenance_versioning", "track_provenance"),
}

FULL_SEQUENCE = [1, 2, 3, "3b", 4, "4b", 5, 6, 7, 8, 9]


def list_steps():
    print("\nAvailable pipeline steps:")
    print("-" * 55)
    for key in FULL_SEQUENCE:
        name, _, _ = STEPS[key]
        print(f"  Step {str(key):<4}: {name}")
    print()


def run_step(step_key):
    name, module_path, fn_name = STEPS[step_key]
    print(f"\n{'='*60}")
    print(f"  STEP {step_key}: {name}")
    print(f"{'='*60}")
    start = time.time()
    try:
        import importlib
        module = importlib.import_module(module_path)
        fn = getattr(module, fn_name)
        fn()
        elapsed = time.time() - start
        print(f"\n  [OK] Step {step_key} completed in {elapsed:.1f}s")
    except Exception as e:
        print(f"\n  [FAIL] Step {step_key} failed: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Common Crawl Pre-Training Data Pipeline")
    parser.add_argument("--step", type=str, default=None, help="Run a specific step (e.g. 3, 3b, 4b)")
    parser.add_argument("--from", type=str, default=None, dest="from_step", help="Run from this step onwards")
    parser.add_argument("--list", action="store_true", help="List all steps and exit")
    args = parser.parse_args()

    if args.list:
        list_steps()
        return

    print("=" * 60)
    print("  Common Crawl Pre-Training Data Pipeline")
    print("  Author : Rhythm | Bennett University, 2026")
    print("  Target : Soket AI - AI Data Curator Role")
    print("  Scale  : Designed for 100TB+ | Demo on CC sample")
    print("=" * 60)

    total_start = time.time()

    if args.step:
        key = int(args.step) if args.step.isdigit() else args.step
        if key not in STEPS:
            print(f"Unknown step: {args.step}. Use --list.")
            sys.exit(1)
        run_step(key)

    elif args.from_step:
        key = int(args.from_step) if args.from_step.isdigit() else args.from_step
        if key not in FULL_SEQUENCE:
            print(f"Unknown step: {args.from_step}. Use --list.")
            sys.exit(1)
        start_idx = FULL_SEQUENCE.index(key)
        for step_key in FULL_SEQUENCE[start_idx:]:
            run_step(step_key)

    else:
        for step_key in FULL_SEQUENCE:
            run_step(step_key)

    total = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {total:.1f}s ({total/60:.1f} min)")
    print(f"  Final output : outputs/final_dataset/")
    print(f"  Provenance   : outputs/provenance/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
