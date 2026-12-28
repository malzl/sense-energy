"""Monitor the local grid and summarise only after every requested fold is present."""

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/experiments/icml_comparison/recall/update_grid"
PAPER = ROOT / "results/papers/icml_forecast_audit/replication"


def status(msg):
    s = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    p = OUT / "progress.tmp"
    p.write_text(f"# Evaluation of forecast updates\n\n{s} — {msg}\n")
    p.replace(OUT / "PROGRESS.md")
    print(s, msg, flush=True)


def show(data):
    model = data["model"]
    return f"| {model} | {data['src']} | {data['decay']} | {data['train']:.2f} | {data['held']:.2f} | {data['later']:.2f} | {data['gap']:.2f} [{data['gap_lo']:.2f}, {data['gap_hi']:.2f}] |"


def report(folder, complete=True):
    import pandas as pd

    selected = pd.read_csv(folder / "grid_selected.csv")
    fits = pd.read_csv(folder / "grid_folds.csv")
    full = pd.read_csv(folder / "grid_fixed.csv")
    if complete:
        assert len(selected) == 280 and len(fits) == 1400 and len(full) == 5880
        assert len(pd.read_csv(folder / "grid_choices.csv")) == 70
        assert len(pd.read_csv(folder / "grid_optima.csv")) == 14
        assert len(pd.read_csv(folder / "grid_contrasts.csv")) == 168
    x = selected.query("schedule=='early'")
    note = [
        "# Backtests of Time Series Foundation Models Can Underestimate the Value of New Observations",
        "",
        "Complete results"
        if complete
        else "Interim results. Only comparisons with five completed folds appear below.",
        "",
        f"{len(fits) * 4:,} fitted models. There were {fits.n_invalid.sum()} nonfinite checkpoints. These comparisons use the same records and are dependent.",
        "",
        "## Training at 16:30",
        "",
        "Positive reductions in CRPS favour the midnight update. The gap is the estimate on the same records held out minus the training estimate. Brackets give conditional 95% intervals. The initial learning rate and epoch were chosen on separate validation records within each fold.",
        "",
        "| Model | Dataset | Rate | Training (%) | Held out (%) | Later (%) | Gap (points) |",
        "|---|---|---|---:|---:|---:|---:|",
        *[show(row) for row in x.to_dict("records")],
        "",
        "The clinical records are labelled sense. The Portuguese records are labelled uci. Each row represents five fits selected independently of the later data. The period after training was evaluated only on those fits. TinyTimeMixer produces a point forecast. The linear model and the PatchTST variant were trained from scratch.",
        "",
        "[Explore the comparisons](forecast_updates.html) · [Selected estimates](grid_selected.csv) · [All learning rates and epochs](grid_fixed.csv) · [Schedule contrasts](grid_contrasts.csv)",
    ]
    (folder / "SUMMARY.md").write_text("\n".join(note) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(PAPER / "grid_view.py"),
            "--tables",
            str(folder),
            "--output",
            str(folder / "forecast_updates.html"),
        ],
        check=True,
    )
    if complete:
        sys.path.insert(0, str(PAPER))
        from grid_table import make

        (folder / "rates.tex").write_text(make(folder) + "\n")
        import test_grid_tables as t

        t.ROOT = OUT
        for test in (
            t.test_all_comparisons,
            t.test_reported_ratios,
            t.test_joint_selection,
            t.test_matched_schedule_contrasts,
        ):
            test()


def main():
    os.umask(0o077)
    if "--interim" in sys.argv:
        report(OUT / "interim", False)
        return
    prev = -1
    last = time.monotonic()
    while True:
        n = len(list((OUT / "folds").glob("*.npz")))
        if n != prev:
            status(
                f"{4 * n:,} of 5,600 fits saved. {n:,} of 1,400 fold files complete. The summary will be generated after the last fit."
            )
            last = time.monotonic()
            prev = n
        if n == 1400:
            break
        if time.monotonic() - last > 1200:
            status(
                f"No new files for 20 minutes. {n:,} of 1,400 fold files complete. Check the worker logs. The monitor will continue to wait."
            )
            last = time.monotonic()
        time.sleep(60)
    # The two workers approach the final file from opposite directions.
    time.sleep(105)
    status("All 5,600 fits saved. Checking scores and validation choices.")
    subprocess.run([sys.executable, "-B", str(HERE / "grid_summary.py")], check=True)
    report(OUT / "tables")
    status(
        "All 5,600 fits saved. Validation and score checks passed. [Summary](tables/SUMMARY.md) · [Interactive results](tables/forecast_updates.html)"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        status(
            "Summary incomplete. See summary.log for the error. All completed folds remain on disk."
        )
        raise
