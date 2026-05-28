import argparse
import itertools
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from birdnetlib.analyzer import Analyzer

from main import main


def to_json_serializable(obj):
    """Convert numpy/Python objects returned by main() into JSON-friendly objects."""
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_serializable(v) for v in obj]
    try:
        return str(obj)
    except Exception:
        return None


# -----------------------------------------------------------------------------
# Global defaults
# -----------------------------------------------------------------------------
# These are the parameters that stay fixed unless a sweep overrides them.
# Keep this close to main.py defaults so there is only one obvious place to edit
# when running experiments.
DEFAULTS = dict(
    # Simulation
    nMics=2,
    environmentSize=30.0,
    nSources=4,
    noisePower=40.0,
    sourcePower=80.0,
    seed=0,
    moving_sources=0,
    fs=48000,
    sim_duration=3.2,
    min_travel=20.0,

    # Filtering
    denoise=0,
    lowfreq=None,
    highfreq=12000,

    # Association
    cosine_thresh=0.9,
    min_tdoas_per_source=2,
    tol_factor=2.0,

    # Analysis STFT / sub-bands / history
    frameSize=2048,
    Omega_size=800,
    historyTime=3.2,
    historyOverlap=0.0,

    # TDOA histogram + matching pursuit
    Qn=120,
    Qw=None,
    hist_sigma=15.0,
    hist_subtract_median=1,

    # Source-map smoothing / soft-mask construction
    freq_sigma=1.0,
    time_sigma=1.0,
    core_gain=0.8,
    context_gain=0.2,
    background_floor=0.0,
    mask_power=0.8,
    unsupported_mask_mode="zero",

    # Output folders / global plotting behavior
    fig_dir="Figures",
    clean_figures=1,
    make_plots=1,
    show_plots=1,

    # Plot appearance / visualization STFT
    base_font=24,
    tick_step=15,
    mic_ref=1,
    nperseg_vis=1024,
    overlay_alpha=0.3,
    spectrogram_cmap="gray_r",

    # Individual diagnostic plots
    plot_reference_spectrogram=0,
    plot_valid_mask=0,
    save_pair_histograms=0,
    plot_pair_bands=0,
    plot_projected_clusters=1,
    plot_all_hyperbolas=0,
    plot_final_overlay=0,

    # BirdNET diagnostics
    run_birdnet=1,
)

# Only keep the parameters that matter for Monte Carlo comparisons.
PARAMS_TO_SAVE = [
    "sourcePower",
    "denoise",
    "lowfreq",
    "highfreq",
    "cosine_thresh",
    "Qn",
    "hist_sigma",
    "hist_subtract_median",
]

# Monte Carlo repetitions.
# Run index r uses seed = BASE_SEED + r.
# The same seeds are reused for every parameter configuration, so run_000 of
# configuration A is comparable with run_000 of configuration B.
BASE_SEED = 0
N_RUNS = 10

# -----------------------------------------------------------------------------
# Sweep definition
# -----------------------------------------------------------------------------
# Edit this dictionary for your experiments.
# Each key must correspond to an argument used by main.py.
# Parameters not included here use DEFAULTS.
SWEEP = dict(
    frameSize=[2048],
    Omega_size=[800],
    Qn=[150],
    hist_sigma=[20.0],
    mask_power=[0.5],
    environmentSize=[100.0],
    nSources=[1, 4],
    noisePower=[50.0],
    cosine_thresh=[0.9],
    tol_factor=[2.0],
)


def iter_parameter_configs(sweep):
    """Yield one dictionary for every combination in SWEEP."""
    keys = list(sweep.keys())
    values = [sweep[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def make_run_name(config):
    """Create a readable folder name from the parameters that changed."""
    parts = []
    for key, value in config.items():
        text = str(value).replace(".", "p")
        parts.append(f"{key}_{text}")
    return "__".join(parts)


def extract_relevant_params(params):
    """Keep only the parameters relevant for Monte Carlo result analysis."""
    return {
        k: params[k]
        for k in PARAMS_TO_SAVE
        if k in params
    }


def run_single(config, run_idx, seed, config_dir, analyzer=None):
    """Run one Monte Carlo repetition for one parameter configuration."""
    run_config = dict(DEFAULTS)
    run_config.update(config)
    run_config["seed"] = int(seed)

    run_name = f"run_{run_idx:03d}"

    # Compatibility only: main() expects fig_dir to exist as an arg, but
    # make_plots=0 in DEFAULTS means this path is not created or used here.
    run_config["fig_dir"] = str(Path(config_dir) / "Figures")

    args = SimpleNamespace(**run_config)

    print(f"  {run_name}: seed={seed}")

    start = time.time()
    try:
        result = main(args, analyzer=analyzer)
        status = "success"
        error = None
    except Exception as exc:
        result = {"sep_detections": None, "original_detections": None}
        status = "failed"
        error = str(exc)
        print(f"  ERROR in {run_name}: {error}")

    elapsed = time.time() - start

    return dict(
        run_idx=int(run_idx),
        seed=int(seed),
        status=status,
        error=error,
        elapsed_time=elapsed,
        sep_detections=to_json_serializable(result.get("sep_detections")),
        original_detections=to_json_serializable(result.get("original_detections")),
        source_names=to_json_serializable(result.get("source_names")),
    )


def run_config(config, output_root, n_runs=N_RUNS, base_seed=BASE_SEED, analyzer=None, config_index=None, n_configs=None):
    """Run all Monte Carlo repetitions for one parameter configuration."""
    config_name = make_run_name(config)
    config_dir = Path(output_root) / config_name
    config_dir.mkdir(parents=True, exist_ok=True)

    config_json = config_dir / "config_results.json"

    # Resume behavior for adding new values to existing sweep parameters:
    # if this exact configuration was already completed, load it instead of rerunning.
    if config_json.exists():
        print(f"\nSkipping existing configuration: {config_name}")
        with open(config_json, "r") as f:
            return json.load(f)

    prefix = ""
    if config_index is not None and n_configs is not None:
        prefix = f"[{config_index}/{n_configs}] "

    seeds = [int(base_seed) + run_idx for run_idx in range(int(n_runs))]

    print(f"\n{prefix}Configuration: {config_name}")
    print(f"Runs: {int(n_runs)} | base_seed: {int(base_seed)} | seeds: {seeds}")

    full_config = dict(DEFAULTS)
    full_config.update(config)
    saved_full_config = extract_relevant_params(full_config)

    run_records = []
    config_start = time.time()
    for run_idx, seed in enumerate(seeds):
        run_records.append(
            run_single(
                config=config,
                run_idx=run_idx,
                seed=seed,
                config_dir=config_dir,
                analyzer=analyzer,
            )
        )

    record = dict(
        config_name=config_name,
        config_dir=str(config_dir),
        changed_params=to_json_serializable(config),
        full_params=to_json_serializable(saved_full_config),
        base_seed=int(base_seed),
        n_runs=int(n_runs),
        seeds=seeds,
        elapsed_time=time.time() - config_start,
        runs=run_records,
    )

    with open(config_json, "w") as f:
        json.dump(record, f, indent=2)

    print(f"Saved configuration results: {config_json}")
    return record


def run_sweep(output_root="Results/sweep", n_runs=N_RUNS, base_seed=BASE_SEED, sweep=None):
    """
    Run all parameter combinations.

    Run index r always uses seed = base_seed + r for every configuration.
    This keeps run_000, run_001, ... comparable across configurations.
    """
    sweep = SWEEP if sweep is None else sweep
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    seeds = [int(base_seed) + run_idx for run_idx in range(int(n_runs))]
    configs = list(iter_parameter_configs(sweep))
    total_runs = len(configs) * int(n_runs)

    # Load BirdNET only once for the whole sweep.
    analyzer = Analyzer() if DEFAULTS["run_birdnet"] else None

    print(f"Parameter combinations: {len(configs)}")
    print(f"Runs per configuration: {int(n_runs)}")
    print(f"Base seed: {int(base_seed)}")
    print(f"Shared seeds: {seeds}")
    print(f"Total runs: {total_runs}")

    records = []
    for idx, config in enumerate(configs, start=1):
        records.append(
            run_config(
                config=config,
                output_root=output_root,
                n_runs=n_runs,
                base_seed=base_seed,
                analyzer=analyzer,
                config_index=idx,
                n_configs=len(configs),
            )
        )

    summary = dict(
        defaults=to_json_serializable(DEFAULTS),
        sweep=to_json_serializable(sweep),
        base_seed=int(base_seed),
        n_runs=int(n_runs),
        seeds=seeds,
        records=records,
    )

    aggregated_path = output_root / "all_results.json"
    with open(aggregated_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Saved aggregated results to: {aggregated_path}")
    return records


def parse_args():
    parser = argparse.ArgumentParser(description="Simple parameter sweep for main.py")
    parser.add_argument("--output_root", type=str, default="Results/sweep14")
    parser.add_argument("--n_runs", type=int, default=N_RUNS)
    parser.add_argument("--base_seed", type=int, default=BASE_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_sweep(
        output_root=cli_args.output_root,
        n_runs=cli_args.n_runs,
        base_seed=cli_args.base_seed,
    )
