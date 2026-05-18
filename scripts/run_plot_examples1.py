"""
run_plot_examples.py
--------------------
Run this file from the `scripts/` directory:
    cd scripts
    python run_plot_examples.py

It will generate example prediction plots from plots_sources.py
for lightning, hail, and rain models.
"""

import os
import sys
import argparse

# Make sure we can import from scripts/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import training
import plots_sources


def run_lightning_example():
    """Plot lightning prediction examples."""
    print("=" * 50)
    print("Loading lightning model...")
    print("=" * 50)

    (sources_str, batch_gen, model, strategy) = training.model_sources(
        "rlsnd", target="occurrence-8-10"
    )
    model.load_weights("../models/lightning/lightning-rlsnd.h5")

    import numpy as np

    # Check output shape before plotting
    (X, Y) = batch_gen.batch(32)
    test_pred = model.predict([x[11:12] for x in X])
    print(f"Model output shape: {test_pred.shape}")
    print(f"Prediction range:   {test_pred.min():.4f} to {test_pred.max():.4f}")
    print(f"Observed range:     {Y[0][11].min():.4f} to {Y[0][11].max():.4f}")

    os.makedirs("../figures", exist_ok=True)
    out_file = "../figures/sample-lightning.pdf"

    print(f"Plotting lightning example -> {out_file}")
    plots_sources.plot_examples(
        batch_gen,
        model,          # use raw model — skipping calibration avoids Keras 3 shape bug
        batch_number=32,
        batch_member=11,
        shown_inputs=("RZC", "occurrence-8-10", "HRV"),
        input_names=("Rain rate [mm h$^{-1}$]", "Lightning", "HRV [K]"),
        plot_kwargs={
            "input_timesteps":  (-3, -1),         # show -15min and 0min
            "output_timesteps": (0, 2, 5, 11),    # show +5, +15, +30, +60min
            "min_p": 0.025,
        },
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def run_hail_example():
    """Plot hail prediction examples."""
    print("=" * 50)
    print("Loading hail model...")
    print("=" * 50)

    (sources_str, batch_gen, model, strategy) = training.model_sources(
        "rlsnd", target="BZC"
    )
    model.load_weights("../models/hail/hail-rlsnd.h5")

    os.makedirs("../figures", exist_ok=True)
    out_file = "../figures/sample-hail.pdf"

    print(f"Plotting hail example -> {out_file}")
    plots_sources.plot_examples(
        batch_gen,
        model,
        batch_number=67,
        batch_member=45,
        shown_inputs=("RZC", "BZC", "HRV"),
        input_names=("Rain rate [mm h$^{-1}$]", "POH", "HRV [K]"),
        plot_kwargs={"min_p": 5e-5},
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def run_rain_example():
    """Plot rain prediction examples."""
    print("=" * 50)
    print("Loading rain model...")
    print("=" * 50)

    (sources_str, batch_gen, model, strategy) = training.model_sources(
        "rlsnd", target="CPCH"
    )
    model.load_weights("../models/rain/rain-rlsnd.h5")

    os.makedirs("../figures", exist_ok=True)
    out_file = "../figures/sample-rain.pdf"

    print(f"Plotting rain example -> {out_file}")
    plots_sources.plot_examples(
        batch_gen,
        model,
        batch_number=50,
        batch_member=28,
        shown_inputs=("HRV", "RZC"),
        input_names=("HRV [K]", "Rain rate [mm h$^{-1}$]"),
        plot_kwargs={"min_p": 5e-4, "output_timesteps": [0]},
        preprocess_rain=True,
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate example prediction plots from plots_sources.py"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="all",
        choices=["all", "lightning", "hail", "rain"],
        help="Which model to plot. Default: all",
    )
    args = parser.parse_args()

    # Check that required directories exist
    for d in ["../models", "../results", "../data"]:
        if not os.path.isdir(d):
            print(f"ERROR: Required directory '{d}' not found.")
            print("Make sure you are running this from the scripts/ directory")
            print("and that models/results/data directories are populated.")
            sys.exit(1)

    if args.target in ("all", "lightning"):
        run_lightning_example()

    if args.target in ("all", "hail"):
        run_hail_example()

    if args.target in ("all", "rain"):
        run_rain_example()

    print("Done! Figures saved to ../figures/")


if __name__ == "__main__":
    main()
