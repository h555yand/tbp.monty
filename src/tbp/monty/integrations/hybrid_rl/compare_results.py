import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def load_eval_stats(results_dir: Path) -> list[dict]:
    """Load eval_stats.csv from a results directory.

    Searches for eval_stats.csv in the directory and its subdirectories.
    """
    # Direct path
    csv_path = results_dir / "eval_stats.csv"
    if csv_path.exists():
        return _read_csv(csv_path)

    # Search subdirectories (e.g. rl_de5/eval_stats.csv)
    for child in sorted(results_dir.iterdir()):
        csv_path = child / "eval_stats.csv"
        if csv_path.exists():
            return _read_csv(csv_path)

    raise FileNotFoundError(
        f"No eval_stats.csv found in {results_dir} or its subdirectories"
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        reader = csv.DictReader(f)
        return list(reader)


def summarize(rows: list[dict], label: str) -> dict:
    total = len(rows)
    correct = sum(1 for r in rows if r.get("primary_performance") == "correct")

    def safe_int(val, default=0):
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    def safe_float(val, default=0.0):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    matching_steps = [safe_int(r.get("monty_matching_steps")) for r in rows]
    monty_steps = [safe_int(r.get("monty_steps")) for r in rows]
    goals = [safe_int(r.get("goal_states_attempted")) for r in rows]
    evidence = [safe_float(r.get("highest_evidence")) for r in rows]

    return {
        "label": label,
        "total": total,
        "correct": correct,
        "accuracy": f"{correct}/{total}",
        "matching_steps_mean": np.mean(matching_steps) if matching_steps else 0,
        "matching_steps_std": np.std(matching_steps) if matching_steps else 0,
        "monty_steps_mean": np.mean(monty_steps) if monty_steps else 0,
        "monty_steps_std": np.std(monty_steps) if monty_steps else 0,
        "goals_mean": np.mean(goals) if goals else 0,
        "evidence_mean": np.mean(evidence) if evidence else 0,
    }


def print_comparison(summaries: list[dict]) -> None:
    """Print comparison table."""
    print()
    print("=" * 90)
    print("COMPARISON SUMMARY")
    print("=" * 90)

    header = (
        f"{'Mode':<25} {'Acc':>6} {'MatchSteps':>14} "
        f"{'MontySteps':>14} {'Goals':>7} {'Evidence':>9}"
    )
    print(header)
    print("-" * 90)

    for s in summaries:
        ms = f"{s['matching_steps_mean']:.1f}±{s['matching_steps_std']:.1f}"
        es = f"{s['monty_steps_mean']:.1f}±{s['monty_steps_std']:.1f}"
        ga = f"{s['goals_mean']:.1f}"
        ev = f"{s['evidence_mean']:.1f}"
        print(
            f"{s['label']:<25} {s['accuracy']:>6} {ms:>14} "
            f"{es:>14} {ga:>7} {ev:>9}"
        )

    print("=" * 90)

    # Delta
    if len(summaries) == 2:
        b, r = summaries[0], summaries[1]
        print()
        print("DELTA (RL - Baseline):")
        print(f"  Accuracy:       {r['correct'] - b['correct']:+d} episodes")
        print(
            f"  Matching steps: {r['matching_steps_mean'] - b['matching_steps_mean']:+.1f}"
        )
        print(
            f"  Monty steps:    {r['monty_steps_mean'] - b['monty_steps_mean']:+.1f}"
        )
        print(f"  Goals:          {r['goals_mean'] - b['goals_mean']:+.1f}")
        print(f"  Evidence:       {r['evidence_mean'] - b['evidence_mean']:+.1f}")
        print()


def save_comparison_csv(
    summaries: list[dict],
    all_rows: list[dict],
    output_path: Path,
) -> None:
    """Save combined results and summary to CSV."""
    # Combined rows
    combined_path = output_path / "comparison.csv"
    if all_rows:
        fieldnames = all_rows[0].keys()
        with combined_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Combined results saved to: {combined_path}")

    # Summary
    summary_path = output_path / "comparison_summary.csv"
    if summaries:
        fieldnames = summaries[0].keys()
        with summary_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline vs RL navigation results"
    )
    parser.add_argument(
        "--baseline",
        type=str,
        required=True,
        help="Path to baseline results directory",
    )
    parser.add_argument(
        "--rl",
        type=str,
        required=True,
        help="Path to RL results directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for comparison CSV (default: RL results dir)",
    )
    args = parser.parse_args()

    baseline_dir = Path(args.baseline).expanduser()
    rl_dir = Path(args.rl).expanduser()
    output_dir = Path(args.output).expanduser() if args.output else rl_dir

    # Load results
    try:
        baseline_rows = load_eval_stats(baseline_dir)
        print(f"Loaded {len(baseline_rows)} baseline episodes from {baseline_dir}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    try:
        rl_rows = load_eval_stats(rl_dir)
        print(f"Loaded {len(rl_rows)} RL episodes from {rl_dir}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    # Tag rows
    for r in baseline_rows:
        r["mode"] = "baseline"
    for r in rl_rows:
        r["mode"] = "rl"

    # Summarize
    summaries = [
        summarize(baseline_rows, "Baseline (JumpToGoal)"),
        summarize(rl_rows, "RL Navigation"),
    ]

    # Print
    print_comparison(summaries)

    # Save
    all_rows = baseline_rows + rl_rows
    output_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_csv(summaries, all_rows, output_dir)


if __name__ == "__main__":
    main()
