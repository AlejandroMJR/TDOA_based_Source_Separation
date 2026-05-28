import json
from pathlib import Path


JSON_PATH = "Results/sweep13/all_results.json"

# Select one config either by index or by substring.
CONFIG_INDEX = 0
CONFIG_NAME_CONTAINS = None  # example: "frameSize_2048__Omega_size_800__mask_power_0p5"

TOP_K_SEP = 1
# Mixture evaluation now uses all detections above CONF_THRESH,
# since in the real case the number of sources is unknown.
TOP_K_ORIGINAL = None
CONF_THRESH = 0.1


def extract_true_species(source_names):
    out = []
    for name in source_names:
        parts = Path(name).stem.split(" - ")
        if len(parts) >= 2:
            out.append(parts[-1].strip())
    return out


def topk(detections, k=None, conf_thresh=0.1):
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda d: d.get("confidence", 0.0),
        reverse=True,
    )

    out = []
    for d in detections:
        if d.get("confidence", 0.0) < conf_thresh:
            continue
        sp = d.get("scientific_name")
        conf = d.get("confidence", 0.0)
        if sp is not None:
            out.append((sp, conf))
        if k is not None and len(out) >= k:
            break

    return out


def precision_recall_f1(n_correct, n_pred, n_true):
    precision = n_correct / n_pred if n_pred > 0 else 0.0
    recall = n_correct / n_true if n_true > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def select_config(data):
    records = data["records"]

    if CONFIG_NAME_CONTAINS is not None:
        for i, rec in enumerate(records):
            if CONFIG_NAME_CONTAINS in rec["config_name"]:
                return i, rec
        raise ValueError(f"No config contains: {CONFIG_NAME_CONTAINS}")

    return CONFIG_INDEX, records[CONFIG_INDEX]


def evaluate_run(run):
    true_species = extract_true_species(run["source_names"])
    true_set = set(true_species)

    sep_preds = []
    sep_pred_species = []

    for i, dets in enumerate(run["sep_detections"]):
        pred = topk(dets, k=TOP_K_SEP, conf_thresh=CONF_THRESH)
        top1 = pred[0][0] if pred else None
        conf = pred[0][1] if pred else None
        ok = top1 in true_set if top1 else False

        if top1 is not None:
            sep_pred_species.append(top1)

        sep_preds.append((i, top1, conf, ok))

    # Species-level correctness, but prediction-level precision.
    # Repeated detections of the same true species should not increase recall,
    # but duplicated separated outputs should still reduce precision/F1.
    sep_unique_pred = set(sep_pred_species)
    sep_correct_species = sep_unique_pred.intersection(true_set)
    n_sep_predictions = len(sep_pred_species)

    mix_species = set()
    mix_preds = []

    for mic_idx, dets in enumerate(run["original_detections"]):
        # Unknown-number-of-sources evaluation:
        # keep all detections above threshold.
        preds = topk(dets, k=None, conf_thresh=CONF_THRESH)
        mix_preds.append((mic_idx, preds))
        mix_species.update(sp for sp, _ in preds)

    mix_hits = len(mix_species.intersection(true_set))

    sep_precision, sep_recall, sep_f1 = precision_recall_f1(
        n_correct=len(sep_correct_species),
        n_pred=n_sep_predictions,
        n_true=len(true_set),
    )
    mix_precision, mix_recall, mix_f1 = precision_recall_f1(
        n_correct=mix_hits,
        n_pred=len(mix_species),
        n_true=len(true_set),
    )

    return {
        "true_species": true_species,
        "sep_preds": sep_preds,
        "mix_preds": mix_preds,
        "n_sep_predictions": n_sep_predictions,
        "n_sep_correct": len(sep_correct_species),
        "n_true_species": len(true_set),
        "sep_precision": sep_precision,
        "sep_recall": sep_recall,
        "sep_f1": sep_f1,
        "mix_precision": mix_precision,
        "mix_recall": mix_recall,
        "mix_f1": mix_f1,
    }


def main():
    with open(JSON_PATH, "r") as f:
        data = json.load(f)

    cfg_idx, cfg = select_config(data)

    print(f"\nCONFIG {cfg_idx}")
    print(cfg["config_name"])
    print("\nChanged params:")
    print(f"\nCONF_THRESH = {CONF_THRESH}")
    for k, v in cfg["changed_params"].items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 80)

    all_sep_precision = []
    all_sep_recall = []
    all_sep_f1 = []

    all_mix_precision = []
    all_mix_recall = []
    all_mix_f1 = []

    for run in cfg["runs"]:
        res = evaluate_run(run)

        all_sep_precision.append(res["sep_precision"])
        all_sep_recall.append(res["sep_recall"])
        all_sep_f1.append(res["sep_f1"])

        all_mix_precision.append(res["mix_precision"])
        all_mix_recall.append(res["mix_recall"])
        all_mix_f1.append(res["mix_f1"])

        print(f"\nRUN {run['run_idx']} | seed={run['seed']}")
        print("-" * 80)

        print("True species:")
        for sp in res["true_species"]:
            print(f"  - {sp}")

        print("\nSeparated top-1:")
        for sep_idx, sp, conf, ok in res["sep_preds"]:
            mark = "OK" if ok else "MISS"
            conf_txt = f"{conf:.3f}" if conf is not None else "None"
            print(f"  sep {sep_idx}: {sp} | conf={conf_txt} | {mark}")

        print("\nOriginal mixture top-k per mic:")
        for mic_idx, preds in res["mix_preds"]:
            pred_txt = ", ".join([f"{sp} ({conf:.2f})" for sp, conf in preds])
            print(f"  mic {mic_idx}: {pred_txt}")

        print(
            f"\nSeparated: precision={res['sep_precision']:.3f}, "
            f"recall={res['sep_recall']:.3f}, f1={res['sep_f1']:.3f}"
        )
        print(
            f"  separated counts: correct={res['n_sep_correct']}, "
            f"predictions={res['n_sep_predictions']}, true={res['n_true_species']}"
        )
        print(
            f"Mixture:   precision={res['mix_precision']:.3f}, "
            f"recall={res['mix_recall']:.3f}, f1={res['mix_f1']:.3f}"
        )

    print("\n" + "=" * 80)
    print("FINAL AVERAGE METRICS")
    print("-" * 80)

    print(
        f"Separated: precision={sum(all_sep_precision)/len(all_sep_precision):.3f}, "
        f"recall={sum(all_sep_recall)/len(all_sep_recall):.3f}, "
        f"f1={sum(all_sep_f1)/len(all_sep_f1):.3f}"
    )

    print(
        f"Mixture:   precision={sum(all_mix_precision)/len(all_mix_precision):.3f}, "
        f"recall={sum(all_mix_recall)/len(all_mix_recall):.3f}, "
        f"f1={sum(all_mix_f1)/len(all_mix_f1):.3f}"
    )


if __name__ == "__main__":
    main()
    print("\nDone.")