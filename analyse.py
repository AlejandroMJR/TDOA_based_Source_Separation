import json
from pathlib import Path

import matplotlib.pyplot as plt


# =============================================================================
# Helpers
# =============================================================================

def extract_true_species(source_names):
    """
    Extract scientific species names from filenames.

    Example:
    'XC786652 - Eurasian Nuthatch - Sitta europaea.wav'
        -> 'Sitta europaea'
    """
    species = []

    for name in source_names:
        stem = Path(name).stem
        parts = stem.split(" - ")

        if len(parts) >= 2:
            species.append(parts[-1].strip())

    return species


def get_topk_species(detections, k=None, confidence_threshold=0.0):
    """
    detections:
        list of BirdNET detections for one signal

    Returns:
        ordered list of scientific names
    """
    if detections is None:
        return []

    detections = sorted(
        detections,
        key=lambda d: d.get("confidence", 0.0),
        reverse=True,
    )

    out = []

    for det in detections:
        if det.get("confidence", 0.0) < confidence_threshold:
            continue

        species = det.get("scientific_name", None)

        if species is None:
            continue

        if species not in out:
            out.append(species)

        if k is not None and len(out) >= k:
            break

    return out


def summarize_run_predictions(run_data,
                              top_k_sep=1,
                              top_k_original=None,
                              confidence_threshold=0.1):
    """
    Return a compact debug summary for one run.

    Useful to check that source_names, separated detections, and original
    mixture detections are being compared in the expected way.
    """
    true_species = extract_true_species(run_data["source_names"])

    sep_top = []
    for idx, sep_dets in enumerate(run_data.get("sep_detections", [])):
        preds = get_topk_species(
            sep_dets,
            k=top_k_sep,
            confidence_threshold=confidence_threshold,
        )
        sep_top.append({
            "sep_idx": idx,
            "pred_species": preds,
            "top1": preds[0] if preds else None,
            "top1_correct": bool(preds and preds[0] in true_species),
        })

    mix_top = []
    for mic_idx, mic_dets in enumerate(run_data.get("original_detections", [])):
        preds = get_topk_species(
            mic_dets,
            k=top_k_original,
            confidence_threshold=confidence_threshold,
        )
        mix_top.append({
            "mic_idx": mic_idx,
            "pred_species": preds,
            "n_true_detected": len(set(preds).intersection(true_species)),
        })

    return {
        "run_idx": run_data.get("run_idx"),
        "seed": run_data.get("seed"),
        "true_species": true_species,
        "sep_top": sep_top,
        "mix_top": mix_top,
    }


def print_run_debug(run_data,
                    top_k_sep=1,
                    top_k_original=None,
                    confidence_threshold=0.1):
    """Print one run in a human-readable format."""
    summary = summarize_run_predictions(
        run_data,
        top_k_sep=top_k_sep,
        top_k_original=top_k_original,
        confidence_threshold=confidence_threshold,
    )

    print(f"\nRun {summary['run_idx']} | seed={summary['seed']}")
    print("True species:")
    for sp in summary["true_species"]:
        print(f"  - {sp}")

    print("\nSeparated outputs:")
    for item in summary["sep_top"]:
        mark = "OK" if item["top1_correct"] else "MISS"
        print(f"  sep {item['sep_idx']}: {item['top1']} [{mark}]")

    print("\nOriginal mixture detections per mic:")
    for item in summary["mix_top"]:
        preds = ", ".join(item["pred_species"])
        print(f"  mic {item['mic_idx']}: {preds}")


# =============================================================================
# Separated evaluation
# =============================================================================

def evaluate_separated(run_data,
                       top_k_sep=1,
                       confidence_threshold=0.0):
    """
    Evaluate separated signals.

    Each separated signal should ideally contain one species.
    """

    true_species = extract_true_species(run_data["source_names"])
    true_species_set = set(true_species)

    matched_true = set()
    n_predictions = 0

    for sep_signal_dets in run_data["sep_detections"]:

        pred_species = get_topk_species(
            sep_signal_dets,
            k=top_k_sep,
            confidence_threshold=confidence_threshold,
        )

        if len(pred_species) == 0:
            continue

        n_predictions += 1

        # Greedy one-to-one matching
        for sp in pred_species:
            if sp in true_species_set and sp not in matched_true:
                matched_true.add(sp)
                break

    n_true = len(true_species_set)
    n_correct = len(matched_true)

    recall = n_correct / n_true if n_true > 0 else 0.0
    precision = n_correct / n_predictions if n_predictions > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "n_true": n_true,
        "n_predictions": n_predictions,
        "n_correct": n_correct,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =============================================================================
# Original mixture evaluation
# =============================================================================

def evaluate_original(run_data,
                      top_k_original=None,
                      confidence_threshold=0.0):
    """
    Evaluate detections directly on mixture microphones.

    If top_k_original is None, all detections above confidence_threshold are
    used. This corresponds to the realistic case where the number of active
    sources is unknown.
    """

    true_species = extract_true_species(run_data["source_names"])
    true_species_set = set(true_species)

    predicted_species = set()

    for mic_dets in run_data["original_detections"]:

        preds = get_topk_species(
            mic_dets,
            k=top_k_original,
            confidence_threshold=confidence_threshold,
        )

        predicted_species.update(preds)

    n_true = len(true_species_set)
    n_pred = len(predicted_species)

    n_correct = len(predicted_species.intersection(true_species_set))

    recall = n_correct / n_true if n_true > 0 else 0.0
    precision = n_correct / n_pred if n_pred > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "n_true": n_true,
        "n_predictions": n_pred,
        "n_correct": n_correct,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =============================================================================
# Main evaluation
# =============================================================================

def evaluate_results(json_path,
                     top_k_sep=1,
                     top_k_original=None,
                     confidence_threshold=0.1):

    with open(json_path, "r") as f:
        data = json.load(f)

    all_results = []

    for record in data["records"]:

        config_name = record["config_name"]

        sep_f1s = []
        mix_f1s = []

        sep_recalls = []
        mix_recalls = []

        sep_precisions = []
        mix_precisions = []

        for run in record["runs"]:

            sep_metrics = evaluate_separated(
                run,
                top_k_sep=top_k_sep,
                confidence_threshold=confidence_threshold,
            )

            mix_metrics = evaluate_original(
                run,
                top_k_original=top_k_original,
                confidence_threshold=confidence_threshold,
            )

            sep_f1s.append(sep_metrics["f1"])
            mix_f1s.append(mix_metrics["f1"])

            sep_recalls.append(sep_metrics["recall"])
            mix_recalls.append(mix_metrics["recall"])

            sep_precisions.append(sep_metrics["precision"])
            mix_precisions.append(mix_metrics["precision"])

        result = {
            "config_name": config_name,
            "sep_precision_mean": float(sum(sep_precisions) / len(sep_precisions)),
            "mix_precision_mean": float(sum(mix_precisions) / len(mix_precisions)),
            "sep_recall_mean": float(sum(sep_recalls) / len(sep_recalls)),
            "mix_recall_mean": float(sum(mix_recalls) / len(mix_recalls)),
            "sep_f1_mean": float(sum(sep_f1s) / len(sep_f1s)),
            "mix_f1_mean": float(sum(mix_f1s) / len(mix_f1s)),
        }

        all_results.append(result)

    return all_results


def plot_metric_bars(results, metric_sep="sep_recall_mean", metric_mix="mix_recall_mean"):
    """Bar plot comparing separated vs original mixture metrics per configuration."""
    labels = [f"{i}" for i in range(len(results))]
    sep_vals = [r[metric_sep] for r in results]
    mix_vals = [r[metric_mix] for r in results]

    x = list(range(len(results)))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar([i - width / 2 for i in x], sep_vals, width, label="Separated")
    plt.bar([i + width / 2 for i in x], mix_vals, width, label="Original mixture")
    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(f"{metric_sep} vs {metric_mix}")
    # plt.legend()
    plt.tight_layout()
    plt.show()


# =============================================================================
# Multi-threshold evaluation and plotting
# =============================================================================

def evaluate_results_for_thresholds(json_path,
                                    thresholds,
                                    top_k_sep=1,
                                    top_k_original=None):
    """
    Evaluate all configurations for several confidence thresholds.

    Returns:
        dict where keys are thresholds and values are the corresponding
        evaluate_results(...) output list.
    """
    return {
        thr: evaluate_results(
            json_path,
            top_k_sep=top_k_sep,
            top_k_original=top_k_original,
            confidence_threshold=thr,
        )
        for thr in thresholds
    }


def plot_metric_bars_multi_threshold(results_by_threshold,
                                     metric_sep="sep_f1_mean",
                                     metric_mix="mix_f1_mean"):
    """
    Plot one metric for several confidence thresholds.

    results_by_threshold should already contain the selected configurations.
    For example, you can pass only your int_results for each threshold.
    """
    thresholds = list(results_by_threshold.keys())
    first_results = results_by_threshold[thresholds[0]]

    n_configs = len(first_results)
    labels = [f"{i}" for i in range(n_configs)]
    x = list(range(n_configs))

    n_thresholds = len(thresholds)
    width = 0.8 / (2 * n_thresholds)

    plt.figure(figsize=(max(10, 0.6 * n_configs), 5))

    for t_idx, thr in enumerate(thresholds):
        results_thr = results_by_threshold[thr]
        sep_vals = [r[metric_sep] for r in results_thr]
        mix_vals = [r[metric_mix] for r in results_thr]

        sep_offset = -0.4 + width / 2 + 2 * t_idx * width
        mix_offset = sep_offset + width

        # Use only two colors (one per method) and distinguish thresholds
        # using hatch patterns instead of many colors.
        hatches = ["", "//", "xx", "..", "\\"]
        hatch = hatches[t_idx % len(hatches)]

        plt.bar(
            [i + sep_offset for i in x],
            sep_vals,
            width,
            label=f"Sep {thr}",
            color="tab:blue",
            hatch=hatch,
            edgecolor="black",
        )
        plt.bar(
            [i + mix_offset for i in x],
            mix_vals,
            width,
            label=f"Mix {thr}",
            color="tab:orange",
            hatch=hatch,
            edgecolor="black",
        )

    plt.xticks(x, labels, rotation=90 if n_configs > 12 else 0)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(f"{metric_sep} / {metric_mix} across thresholds")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()


def plot_config_run_scores(record,
                           top_k_sep=1,
                           top_k_original=None,
                           confidence_threshold=0.1):
    """Plot per-run separated and mixture recall for one configuration."""
    run_ids = []

    sep_recalls = []
    mix_recalls = []

    sep_precisions = []
    mix_precisions = []

    for run in record["runs"]:
        sep_metrics = evaluate_separated(
            run,
            top_k_sep=top_k_sep,
            confidence_threshold=confidence_threshold,
        )
        mix_metrics = evaluate_original(
            run,
            top_k_original=top_k_original,
            confidence_threshold=confidence_threshold,
        )
        run_ids.append(run["run_idx"])
        sep_recalls.append(sep_metrics["recall"])
        mix_recalls.append(mix_metrics["recall"])

        sep_precisions.append(sep_metrics["precision"])
        mix_precisions.append(mix_metrics["precision"])

    plt.figure(figsize=(10, 5))

    plt.plot(run_ids, sep_recalls, marker="o", label="Separated recall")
    plt.plot(run_ids, mix_recalls, marker="o", label="Mixture recall")

    plt.plot(run_ids, sep_precisions, marker="s", linestyle="--", label="Separated precision")
    plt.plot(run_ids, mix_precisions, marker="s", linestyle="--", label="Mixture precision")

    plt.ylim(0, 1.05)
    plt.xlabel("Run index")
    plt.ylabel("Score")
    plt.title(record["config_name"])
    plt.legend()
    plt.tight_layout()
    plt.show()


def load_results(json_path):
    """Load all_results.json."""
    with open(json_path, "r") as f:
        return json.load(f)


# =============================================================================
# Example
# =============================================================================

if __name__ == "__main__":

    json_path = "Results/sweep13/all_results.json"
    data = load_results(json_path)

    # confidence_thresholds = [0.1, 0.5, 0.9]

    # top_k_original=None means: use all mixture detections above threshold.
    # This matches the realistic case where the number of sources is unknown.
    results = evaluate_results(
        json_path,
        top_k_sep=1,
        top_k_original=None,
        confidence_threshold=0.1,
    )
    #
    print("\nEvaluation results:\n")
    for idx, r in enumerate(results):
        print(f"cfg {idx}: {r}")

    # # Debug the first run of the first configuration.
    # print("\nDebug example: first configuration, first run")
    # print_run_debug(
    #     data["records"][86]["runs"][0],
    #     top_k_sep=1,
    #     top_k_original=None,
    #     confidence_threshold=0.1,
    # )

    # Visual summaries across all configurations.
    # Interesting configs
    # index = [96, 97, 98, 99, 100, 101, 120, 121, 122, 123, 132, 133, 134, 135] # from sweep8
    # index = [-4, -8, -12, -16]
    # index = [-20, -24, -28, -32]
    # index = [76, 72, 68, 64]
    # index = [-1, -2, -3, -4]
    # index = [-5, -6, -7, -8]
    # int_results = [results[i] for i in index]

    # results_by_threshold = evaluate_results_for_thresholds(
    #     json_path,
    #     confidence_thresholds,
    #     top_k_sep=1,
    #     top_k_original=None,
    # )
    # int_results_by_threshold = {
    #     thr: [res[i] for i in index]
    #     for thr, res in results_by_threshold.items()
    # }

    plot_metric_bars(results, metric_sep="sep_precision_mean", metric_mix="mix_precision_mean")
    plot_metric_bars(results, metric_sep="sep_recall_mean", metric_mix="mix_recall_mean")
    plot_metric_bars(results, metric_sep="sep_f1_mean", metric_mix="mix_f1_mean")
    # plot_metric_bars(int_results, metric_sep="sep_precision_mean", metric_mix="mix_precision_mean")
    # plot_metric_bars(int_results, metric_sep="sep_recall_mean", metric_mix="mix_recall_mean")
    # plot_metric_bars(int_results, metric_sep="sep_f1_mean", metric_mix="mix_f1_mean")

    # plot_metric_bars_multi_threshold(
    #     int_results_by_threshold,
    #     metric_sep="sep_precision_mean",
    #     metric_mix="mix_precision_mean",
    # )
    # plot_metric_bars_multi_threshold(
    #     int_results_by_threshold,
    #     metric_sep="sep_recall_mean",
    #     metric_mix="mix_recall_mean",
    # )
    # plot_metric_bars_multi_threshold(
    #     int_results_by_threshold,
    #     metric_sep="sep_f1_mean",
    #     metric_mix="mix_f1_mean",
    # )

    # Per-run details for one configuration.
    plot_config_run_scores(data["records"][-1])

    print("\nDone.")