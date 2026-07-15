import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


THRESHOLD_CANDIDATES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(np.asarray(denominator), dtype=np.float64),
        where=np.asarray(denominator) != 0,
    )


def _threshold_array(threshold, num_labels: int) -> np.ndarray:
    values = np.asarray(threshold, dtype=np.float32)
    if values.ndim == 0:
        return np.full(num_labels, float(values), dtype=np.float32)
    if values.shape != (num_labels,):
        raise ValueError(f"threshold shape must be {(num_labels,)}, got {values.shape}")
    return values


def binary_predictions(probabilities: np.ndarray, threshold, top1_fallback: bool = True):
    thresholds = _threshold_array(threshold, probabilities.shape[1])
    predictions = probabilities >= thresholds
    empty_before_fallback = int((predictions.sum(axis=1) == 0).sum())
    if top1_fallback and len(predictions):
        empty_rows = np.flatnonzero(predictions.sum(axis=1) == 0)
        if len(empty_rows):
            predictions[empty_rows, np.argmax(probabilities[empty_rows], axis=1)] = True
    return predictions, empty_before_fallback


def known_vocabulary_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold,
    top1_fallback: bool = True,
) -> dict:
    predictions, empty_before_fallback = binary_predictions(
        probabilities, threshold, top1_fallback=top1_fallback
    )
    truth = y_true.astype(bool)
    tp_by_label = np.logical_and(truth, predictions).sum(axis=0)
    fp_by_label = np.logical_and(~truth, predictions).sum(axis=0)
    fn_by_label = np.logical_and(truth, ~predictions).sum(axis=0)
    tp = int(tp_by_label.sum())
    fp = int(fp_by_label.sum())
    fn = int(fn_by_label.sum())
    support = truth.sum(axis=0)
    label_f1 = _f1(tp_by_label, fp_by_label, fn_by_label)
    supported = support > 0

    tp_by_sample = np.logical_and(truth, predictions).sum(axis=1)
    fp_by_sample = np.logical_and(~truth, predictions).sum(axis=1)
    fn_by_sample = np.logical_and(truth, ~predictions).sum(axis=1)
    sample_f1 = _f1(tp_by_sample, fp_by_sample, fn_by_sample)
    total_decisions = truth.size
    errors = int(np.logical_xor(truth, predictions).sum())

    thresholds = _threshold_array(threshold, probabilities.shape[1])
    return {
        "micro_f1": float(_f1(tp, fp, fn)),
        "macro_f1_supported_labels": float(label_f1[supported].mean()) if supported.any() else 0.0,
        "macro_f1_all_train_vocabulary": float(label_f1.mean()),
        "sample_f1": float(sample_f1.mean()),
        "subset_accuracy_known_vocabulary": float(np.all(truth == predictions, axis=1).mean()),
        "hamming_loss_known_vocabulary": float(errors / total_decisions),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "supported_labels": int(supported.sum()),
        "predicted_positive_annotations": int(predictions.sum()),
        "avg_predicted_labels_per_sample": float(predictions.sum(axis=1).mean()),
        "empty_before_top1_fallback": empty_before_fallback,
        "top1_fallback": top1_fallback,
        "threshold_min": float(thresholds.min()),
        "threshold_max": float(thresholds.max()),
    }


def full_label_metrics(
    true_label_lists: list[list[str]],
    probabilities: np.ndarray,
    threshold,
    vocabulary: list[str],
    top1_fallback: bool = True,
) -> dict:
    predictions, empty_before_fallback = binary_predictions(
        probabilities, threshold, top1_fallback=top1_fallback
    )
    tp = fp = fn = exact = 0
    sample_f1_sum = 0.0
    true_support = Counter()
    predicted_support = Counter()
    true_positive_support = Counter()

    for row_index, true_labels in enumerate(true_label_lists):
        true_set = set(true_labels)
        predicted_set = {vocabulary[index] for index in np.flatnonzero(predictions[row_index])}
        intersection = true_set & predicted_set
        row_tp = len(intersection)
        row_fp = len(predicted_set - true_set)
        row_fn = len(true_set - predicted_set)
        tp += row_tp
        fp += row_fp
        fn += row_fn
        exact += int(true_set == predicted_set)
        denominator = 2 * row_tp + row_fp + row_fn
        sample_f1_sum += (2 * row_tp / denominator) if denominator else 1.0
        true_support.update(true_set)
        predicted_support.update(predicted_set)
        true_positive_support.update(intersection)

    per_label_f1 = []
    for label, support in true_support.items():
        label_tp = true_positive_support[label]
        label_fp = predicted_support[label] - label_tp
        label_fn = support - label_tp
        denominator = 2 * label_tp + label_fp + label_fn
        per_label_f1.append(2 * label_tp / denominator if denominator else 0.0)

    return {
        "micro_f1": float(_f1(tp, fp, fn)),
        "macro_f1_truth_labels": float(np.mean(per_label_f1)) if per_label_f1 else 0.0,
        "sample_f1": float(sample_f1_sum / len(true_label_lists)),
        "exact_match": float(exact / len(true_label_lists)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "truth_labels": len(true_support),
        "predicted_positive_annotations": int(predictions.sum()),
        "avg_predicted_labels_per_sample": float(predictions.sum(axis=1).mean()),
        "empty_before_top1_fallback": empty_before_fallback,
        "top1_fallback": top1_fallback,
    }


def tune_threshold_policy(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    vocabulary: list[str],
    min_validation_positives: int = 10,
) -> dict:
    global_history = []
    best_global_threshold = THRESHOLD_CANDIDATES[0]
    best_global_metrics = None
    for threshold in THRESHOLD_CANDIDATES:
        metrics = known_vocabulary_metrics(y_true, probabilities, threshold)
        global_history.append({"threshold": threshold, **metrics})
        if best_global_metrics is None or metrics["micro_f1"] > best_global_metrics["micro_f1"]:
            best_global_threshold = threshold
            best_global_metrics = metrics

    thresholds = np.full(len(vocabulary), best_global_threshold, dtype=np.float32)
    validation_support = y_true.sum(axis=0).astype(np.int64)
    tuned_rows = []
    for index in np.flatnonzero(validation_support >= min_validation_positives):
        truth = y_true[:, index].astype(bool)
        best_threshold = best_global_threshold
        best_f1 = -1.0
        for threshold in THRESHOLD_CANDIDATES:
            predicted = probabilities[:, index] >= threshold
            tp = int(np.logical_and(truth, predicted).sum())
            fp = int(np.logical_and(~truth, predicted).sum())
            fn = int(np.logical_and(truth, ~predicted).sum())
            score = float(_f1(tp, fp, fn))
            if score > best_f1:
                best_f1 = score
                best_threshold = threshold
        thresholds[index] = best_threshold
        tuned_rows.append(
            {
                "label": vocabulary[index],
                "validation_support": int(validation_support[index]),
                "threshold": float(best_threshold),
                "validation_f1": best_f1,
            }
        )

    per_label_metrics = known_vocabulary_metrics(y_true, probabilities, thresholds)
    use_per_label = per_label_metrics["micro_f1"] > best_global_metrics["micro_f1"]
    selected_thresholds = thresholds if use_per_label else float(best_global_threshold)
    selected_metrics = per_label_metrics if use_per_label else best_global_metrics
    return {
        "policy": "per_label_with_global_fallback" if use_per_label else "global",
        "thresholds": selected_thresholds,
        "metrics": selected_metrics,
        "global_threshold": float(best_global_threshold),
        "global_metrics": best_global_metrics,
        "per_label_metrics": per_label_metrics,
        "min_validation_positives": int(min_validation_positives),
        "tuned_label_count": len(tuned_rows),
        "tuned_labels": tuned_rows,
        "global_history": global_history,
    }


def class_metric_rows(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold,
    vocabulary: list[str],
) -> list[dict]:
    predictions, _ = binary_predictions(probabilities, threshold)
    truth = y_true.astype(bool)
    thresholds = _threshold_array(threshold, len(vocabulary))
    rows = []
    for index, label in enumerate(vocabulary):
        true_column = truth[:, index]
        pred_column = predictions[:, index]
        tp = int(np.logical_and(true_column, pred_column).sum())
        fp = int(np.logical_and(~true_column, pred_column).sum())
        fn = int(np.logical_and(true_column, ~pred_column).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append(
            {
                "class": label,
                "threshold": float(thresholds[index]),
                "precision": precision,
                "recall": recall,
                "f1": float(_f1(tp, fp, fn)),
                "support": int(true_column.sum()),
                "predicted_positive": int(pred_column.sum()),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    path: Path,
    ids: list[str],
    true_label_lists: list[list[str]],
    probabilities: np.ndarray,
    threshold,
    vocabulary: list[str],
    top_k: int = 20,
) -> None:
    predictions, _ = binary_predictions(probabilities, threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["id", "true_labels", "pred_labels", "top_probabilities"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, seq_id in enumerate(ids):
            predicted_labels = [vocabulary[index] for index in np.flatnonzero(predictions[row_index])]
            top_indices = np.argsort(probabilities[row_index])[-top_k:][::-1]
            top_probabilities = {
                vocabulary[index]: round(float(probabilities[row_index, index]), 6)
                for index in top_indices
            }
            writer.writerow(
                {
                    "id": seq_id,
                    "true_labels": ";".join(true_label_lists[row_index]),
                    "pred_labels": ";".join(predicted_labels),
                    "top_probabilities": json.dumps(top_probabilities),
                }
            )
