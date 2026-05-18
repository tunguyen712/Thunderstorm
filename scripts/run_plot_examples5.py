"""
run_plot_examples.py
--------------------
Run this file from the `scripts/` directory:
    cd scripts
    python run_plot_examples.py                  # all three models
    python run_plot_examples.py --target lightning
    python run_plot_examples.py --target hail
    python run_plot_examples.py --target rain
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import training
import plots_sources


class CalibratedModel:
    """
    Wraps a Keras model and applies probability calibration in numpy
    after prediction — bypasses Keras 3 shape issues entirely.
    Preserves all timesteps. Works as a drop-in replacement for model.
    """
    def __init__(self, model, p, occurrence_rate):
        self.model           = model
        self.p               = np.array(p,               dtype=np.float32)
        self.occurrence_rate = np.array(occurrence_rate, dtype=np.float32)
        self.inputs          = model.inputs
        self.outputs         = model.outputs

    def predict(self, X, **kwargs):
        raw        = self.model.predict(X, **kwargs)
        calibrated = np.interp(raw.ravel(), self.p, self.occurrence_rate)
        return np.clip(calibrated, 0.0, 1.0).reshape(raw.shape)

    def __call__(self, X, **kwargs):
        return self.model(X, **kwargs)

    def __getattr__(self, name):
        return getattr(self.model, name)


def run_lightning_example():
    print("=" * 50)
    print("Loading lightning model...")
    print("=" * 50)

    (sources_str, batch_gen, model, strategy) = training.model_sources(
        "rlsnd", target="occurrence-8-10"
    )
    model.load_weights("../models/lightning/lightning-rlsnd.h5")

    occurrence = np.load(
        "../results/lightning/test/calibration-lightning-rlsnd.npy"
    )
    nbins = len(occurrence)
    p     = np.linspace(0, 1, nbins + 1)
    p     = 0.5 * (p[:-1] + p[1:])
    calib_model = CalibratedModel(model, p, occurrence)

    os.makedirs("../figures", exist_ok=True)
    out_file = "../figures/sample-lightning.pdf"

    print(f"Plotting lightning example -> {out_file}")
    plots_sources.plot_examples(
        batch_gen,
        calib_model,
        batch_number=32,
        batch_member=11,
        shown_inputs=("RZC", "occurrence-8-10", "HRV"),
        input_names=("Rain rate [mm h$^{-1}$]", "Lightning", "HRV [K]"),
        plot_kwargs={
            "input_timesteps":  (-3, -1),
            "output_timesteps": (0, 2, 5, 11),
            "min_p": 0.025,
        },
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def run_hail_example():
    print("=" * 50)
    print("Loading hail model...")
    print("=" * 50)

    (sources_str, batch_gen, model, strategy) = training.model_sources(
        "rlsnd", target="BZC"
    )
    model.load_weights("../models/hail/hail-rlsnd.h5")

    # Hail uses BZC (POH) as target — no calibration file needed,
    # but we wrap it in CalibratedModel if a calibration file exists,
    # otherwise use the raw model directly.
    calib_path = "../results/hail/test/calibration-hail-rlsnd.npy"
    if os.path.exists(calib_path):
        occurrence = np.load(calib_path)
        nbins = len(occurrence)
        p     = np.linspace(0, 1, nbins + 1)
        p     = 0.5 * (p[:-1] + p[1:])
        plot_model = CalibratedModel(model, p, occurrence)
        print("Calibration applied to hail model.")
    else:
        plot_model = model
        print("No calibration file found for hail — using raw model.")

    os.makedirs("../figures", exist_ok=True)
    out_file = "../figures/sample-hail.pdf"

    print(f"Plotting hail example -> {out_file}")
    plots_sources.plot_examples(
        batch_gen,
        plot_model,
        batch_number=67,
        batch_member=45,
        shown_inputs=("RZC", "BZC", "HRV"),
        input_names=("Rain rate [mm h$^{-1}$]", "POH", "HRV [K]"),
        plot_kwargs={
            "input_timesteps":  (-3, -1),
            "output_timesteps": (0, 2, 5, 11),
            "min_p": 5e-5,
        },
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def run_rain_example():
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
        plot_kwargs={
            "input_timesteps":  (-3, -1),
            "output_timesteps": (0,),
            "min_p": 5e-4,
        },
        preprocess_rain=True,
        out_file=out_file,
    )
    print(f"Saved: {out_file}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate example prediction plots"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="all",
        choices=["all", "lightning", "hail", "rain"],
        help="Which model to plot (default: all)",
    )
    args = parser.parse_args()

    for d in ["../models", "../results", "../data"]:
        if not os.path.isdir(d):
            print(f"ERROR: Required directory '{d}' not found.")
            print("Make sure you are running from the scripts/ directory.")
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
