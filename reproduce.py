"""Regenerate paper outputs from archived logs, or train and verify all models."""
import argparse
import json
import sys
from pathlib import Path

from src.prepare_dataset import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Prepare data and rerun all model fits.")
    parser.add_argument("--archives-dir", type=Path, help="Read archives locally with --train.")
    args = parser.parse_args()
    if args.archives_dir is not None and not args.train:
        parser.error("--archives-dir requires --train")

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

    from collect_task3 import collect
    from process_data import ROOT, load_data, summarize
    from visualize import plots
    import pandas as pd

    reference = ROOT / "reference"
    destination = ROOT / "data/processed"
    destination.mkdir(parents=True, exist_ok=True)
    raw_log = reference / "test_run.jsonl"
    if args.train:
        prepare(args.archives_dir)
        collect(ROOT / "configs/research.json")
        raw_log = ROOT / "data/raw/test_run.jsonl"
        fresh = json.loads((destination / "run_manifest.json").read_text(encoding="utf-8"))
        original = json.loads((reference / "run_manifest.json").read_text(encoding="utf-8"))
        for key in ("data_sha256", "train_ids", "test_ids"):
            if fresh[key] != original[key]:
                raise ValueError(f"Study manifest mismatch: {key}")
        predictions = ROOT / "results/research/benchmark/predictions.csv"
        pd.testing.assert_frame_equal(
            pd.read_csv(predictions), pd.read_csv(reference / "predictions.csv")
        )

    raw, frame = load_data(raw_log)
    if len(raw) != 54 or len(frame) != 45 or not frame["mode"].eq("research").all():
        raise ValueError("Expected 45 study runs and 9 excluded warm-ups.")
    summary = summarize(frame)
    expected = pd.read_csv(reference / "metrics_summary.csv")
    columns = [c for c in expected if not args.train or "_ms_" not in c]
    pd.testing.assert_frame_equal(summary[columns], expected[columns], check_exact=False, atol=1e-10, rtol=0)
    summary.to_csv(destination / "metrics_summary.csv", index=False)
    plots(frame, summary)
    checked = "all per-email predictions and quality metrics" if args.train else "all archived metrics, including recorded timings"
    print(f"Verified {checked} for the 45 measured runs.")
    print(summary[["model", "train_fraction", "f1_mean", "false_positive_rate_mean",
                   "classification_error_rate_mean", "fit_ms_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
