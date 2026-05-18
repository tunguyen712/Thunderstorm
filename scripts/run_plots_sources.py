"""
Runner script for plots_sources.py
Reproduces figures from:
  "Multi-source seamless lightning nowcasting with recurrent deep learning"
  https://arxiv.org/abs/2203.10114

Usage:
    python run_plots_sources.py [--task TASK] [--prefix PREFIX] [--data_dir DIR]

Tasks:
    all                  - Run all plots (default)
    exclusion            - Exclusion/Shapley heatmap for one hazard
    exclusion_all        - Exclusion/Shapley heatmaps for all hazards
    shapley_leadtime     - Shapley values by lead time for one hazard
    shapley_leadtime_all - Shapley values by lead time (lightning + hail)
    examples             - Sample forecast vs observation plots
    metrics_leadtime     - Skill metrics vs lead time curves
    metrics_leadtime_all - All skill metrics vs lead time
    rain_metrics         - Rain metrics table (printed to stdout)
"""

import argparse
import os
import sys

# ── Make sure the scripts/ directory is on the path ──────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")           # headless / non-interactive backend
from matplotlib import pyplot as plt

# ── Local imports (must be run from repo root or scripts/) ────────────────────
try:
    import plots_sources          # scripts/plots_sources.py
    import training               # scripts/training.py  (multi-hazard version)
except ImportError as e:
    sys.exit(
        f"[ERROR] Could not import project modules: {e}\n"
        "Make sure you run this script from the 'scripts/' directory, "
        "and that the c4dlmulti package is installed."
    )

from c4dlmulti.analysis import calibration
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Individual plot runners
# ─────────────────────────────────────────────────────────────────────────────

def run_exclusion(prefix: str = "lightning", out_dir: str = "../figures"):
    """Shapley exclusion heat-map for a single hazard."""
    ensure_dir(out_dir)
    out_file = os.path.join(out_dir, f"exclusion-{prefix}.pdf")
    print(f"[exclusion] prefix={prefix}  →  {out_file}")
    plots_sources.exclusion_plot(prefix=prefix, out_file=out_file)
    print("[exclusion] done.")


def run_exclusion_all(out_dir: str = "../figures"):
    """Shapley exclusion heat-maps for lightning, hail, and rain."""
    ensure_dir(out_dir)
    out_file = os.path.join(out_dir, "exclusion-all.pdf")
    print(f"[exclusion_all]  →  {out_file}")
    plots_sources.exclusion_plot_all(out_file=out_file)
    print("[exclusion_all] done.")


def run_shapley_leadtime(prefix: str = "lightning", out_dir: str = "../figures"):
    """Normalised Shapley values vs lead time for a single hazard."""
    ensure_dir(out_dir)
    out_file = os.path.join(out_dir, f"shapley-leadtime-{prefix}.pdf")
    print(f"[shapley_leadtime] prefix={prefix}  →  {out_file}")
    plots_sources.shapley_leadtime_plot(prefix=prefix, out_file=out_file)
    print("[shapley_leadtime] done.")


def run_shapley_leadtime_all(out_dir: str = "../figures"):
    """Combined Shapley-by-lead-time plot (lightning + hail, 2 panels)."""
    ensure_dir(out_dir)
    out_file = os.path.join(out_dir, "shapley-leadtime-all.pdf")
    print(f"[shapley_leadtime_all]  →  {out_file}")
    plots_sources.shapley_leadtime_plots(out_file=out_file)
    print("[shapley_leadtime_all] done.")


def run_examples(
    sources_str: str = "rlsnd",
    target: str = "occurrence-8-10",
    prefix: str = "lightning",
    out_dir: str = "../figures",
    calibrate: bool = True,
):
    """
    Load the trained model and batch generator, then plot
    sample forecast panels (inputs + forecast + observations).
    """
    ensure_dir(out_dir)
    print(f"[examples] Loading batch_gen and model for prefix={prefix} ...")
    (_, batch_gen, model, _) = training.model_sources(sources_str, target=target)

    weight_fn = f"../models/{prefix}/{prefix}-{sources_str}.h5"
    if not os.path.isfile(weight_fn):
        print(f"[examples] WARNING: weight file not found: {weight_fn}")
        print("[examples] Skipping examples plot.")
        return

    model.load_weights(weight_fn)

    if calibrate:
        calib_fn = f"../results/{prefix}/test/calibration-{prefix}-{sources_str}.npy"
        if os.path.isfile(calib_fn):
            p = np.linspace(0, 1, 101)
            occurrence = np.load(calib_fn)
            model = calibration.calibrated_model(model, p, occurrence)
            print("[examples] Calibration applied.")
        else:
            print(f"[examples] Calibration file not found ({calib_fn}), "
                  "using raw model.")

    out_file = os.path.join(out_dir, f"sample-{prefix}.pdf")
    print(f"[examples]  →  {out_file}")
    plots_sources.plot_all_examples()   # uses hard-coded paths internally
    print("[examples] done.")


def run_metrics_leadtime(
    prefix: str = "lightning",
    sources_str: str = "rlsnd",
    out_dir: str = "../figures",
):
    """CSI vs lead-time curve for a single hazard."""
    ensure_dir(out_dir)
    from c4dlmulti.analysis import evaluation

    metric_name = "CSI"
    out_file = os.path.join(out_dir, f"CSI-leadtime-{prefix}.pdf")
    print(f"[metrics_leadtime] prefix={prefix}  →  {out_file}")
    plots_sources.plot_metrics_leadtime(
        metric=evaluation.intersection_over_union,
        prefixes=(prefix,),
        metric_name=metric_name,
        sources_str=sources_str,
        out_fn=out_file,
    )
    print("[metrics_leadtime] done.")


def run_metrics_leadtime_all(out_dir: str = "../figures"):
    """All skill-score metrics vs lead-time (one PDF per metric)."""
    ensure_dir(out_dir)
    print("[metrics_leadtime_all] generating all metric curves ...")
    plots_sources.plot_metrics_leadtime_all()
    print("[metrics_leadtime_all] done.")


def run_rain_metrics_table():
    """Print rain skill-score table to stdout."""
    print("[rain_metrics_table]")
    plots_sources.rain_metrics_table()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

TASKS = {
    "exclusion":            run_exclusion,
    "exclusion_all":        run_exclusion_all,
    "shapley_leadtime":     run_shapley_leadtime,
    "shapley_leadtime_all": run_shapley_leadtime_all,
    "examples":             run_examples,
    "metrics_leadtime":     run_metrics_leadtime,
    "metrics_leadtime_all": run_metrics_leadtime_all,
    "rain_metrics":         run_rain_metrics_table,
}


def main():
    parser = argparse.ArgumentParser(
        description="Runner for plots_sources.py figures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--task", default="all",
        choices=list(TASKS.keys()) + ["all"],
        help="Which plot to generate (default: all)",
    )
    parser.add_argument(
        "--prefix", default="lightning",
        choices=["lightning", "hail", "rain"],
        help="Hazard prefix for single-hazard tasks (default: lightning)",
    )
    parser.add_argument(
        "--sources", default="rlsnd",
        help="Source combination string, e.g. 'rlsnd' (default: rlsnd)",
    )
    parser.add_argument(
        "--out_dir", default="../figures",
        help="Output directory for saved figures (default: ../figures)",
    )
    parser.add_argument(
        "--no_calibrate", action="store_true",
        help="Skip calibration when plotting examples",
    )
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    if args.task == "all":
        tasks_to_run = list(TASKS.keys())
    else:
        tasks_to_run = [args.task]

    for task in tasks_to_run:
        print(f"\n{'='*60}")
        print(f"  Running task: {task}")
        print(f"{'='*60}")

        fn = TASKS[task]

        # Pass relevant kwargs depending on function signature
        import inspect
        sig = inspect.signature(fn)
        kwargs = {}
        if "prefix"      in sig.parameters: kwargs["prefix"]      = args.prefix
        if "sources_str" in sig.parameters: kwargs["sources_str"] = args.sources
        if "out_dir"     in sig.parameters: kwargs["out_dir"]      = args.out_dir
        if "calibrate"   in sig.parameters: kwargs["calibrate"]    = not args.no_calibrate

        try:
            fn(**kwargs)
        except FileNotFoundError as e:
            print(f"[WARNING] Skipping '{task}': required file not found — {e}")
        except Exception as e:
            print(f"[ERROR] Task '{task}' failed: {e}")
            raise

    print("\nAll requested tasks completed.")


if __name__ == "__main__":
    main()
