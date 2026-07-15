import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from dataset import (
    Level4BatchCollator,
    SparseLevel4Dataset,
    count_known_labels,
    load_label_vocabulary,
    load_split,
)
from metrics import (
    class_metric_rows,
    full_label_metrics,
    known_vocabulary_metrics,
    tune_threshold_policy,
    write_csv,
    write_predictions,
)


from model import ESM2TransformerHeadClassifier


DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
DEFAULT_SPLIT_DIR = "data/processed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the frozen ESM-2 Transformer head on complete four-part EC labels."
    )
    parser.add_argument("--train_csv", default=f"{DEFAULT_SPLIT_DIR}/level4_train.csv")
    parser.add_argument("--valid_csv", default=f"{DEFAULT_SPLIT_DIR}/level4_valid.csv")
    parser.add_argument("--test_csv", default=f"{DEFAULT_SPLIT_DIR}/level4_test.csv")
    parser.add_argument(
        "--vocabulary", default=f"{DEFAULT_SPLIT_DIR}/train_label_vocabulary.txt"
    )
    parser.add_argument("--output_dir", default="outputs/full_run")
    parser.add_argument("--run_name", default="level4_transformer_head")
    parser.add_argument("--esm_model", default=DEFAULT_ESM_MODEL)
    parser.add_argument("--cache_dir")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--min_epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1026)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--transformer_dim", type=int, default=256)
    parser.add_argument("--transformer_layers", type=int, default=1)
    parser.add_argument("--transformer_heads", type=int, default=8)
    parser.add_argument("--transformer_ff_dim", type=int, default=512)
    parser.add_argument("--pooling", choices=["mean", "max", "attention"], default="mean")
    parser.add_argument("--loss_mode", choices=["bce", "pos_weight"], default="pos_weight")
    parser.add_argument(
        "--pos_weight_cap",
        type=float,
        default=100.0,
        help="Maximum train-derived pos_weight; set 0 for no cap.",
    )
    parser.add_argument("--threshold_min_validation_positives", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_valid_samples", type=int, default=0)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--validation_only", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--log_interval", type=int, default=500)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def maybe_subset(frame, maximum: int, seed: int):
    if maximum <= 0 or maximum >= len(frame):
        return frame.reset_index(drop=True)
    return frame.sample(maximum, random_state=seed).sort_values("id").reset_index(drop=True)


def validate_frame(frame, name: str) -> dict:
    lengths = frame["seq"].str.len()
    audit = {
        "samples": int(len(frame)),
        "duplicate_ids": int(frame["id"].duplicated().sum()),
        "duplicate_sequences": int(frame["seq"].duplicated().sum()),
        "minimum_sequence_length": int(lengths.min()),
        "maximum_sequence_length": int(lengths.max()),
        "truth_labels": len({label for labels in frame["label_list"] for label in labels}),
        "mean_labels_per_sample": float(frame["label_list"].map(len).mean()),
    }
    if audit["duplicate_ids"] or audit["duplicate_sequences"]:
        raise ValueError(f"duplicate IDs or sequences in {name}: {audit}")
    if audit["minimum_sequence_length"] < 50 or audit["maximum_sequence_length"] > 1024:
        raise ValueError(f"sequence length outside 50..1024 in {name}: {audit}")
    return audit


def make_loader(frame, tokenizer, vocabulary, max_length, batch_size, shuffle, num_workers):
    label_to_index = {label: index for index, label in enumerate(vocabulary)}
    dataset = SparseLevel4Dataset(frame, label_to_index)
    collator = Level4BatchCollator(tokenizer, max_length, len(vocabulary))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
    )


def build_criterion(args, train_frame, label_to_index, device):
    if args.loss_mode == "bce":
        return nn.BCEWithLogitsLoss(), None
    positives = count_known_labels(train_frame, label_to_index)
    negatives = len(train_frame) - positives
    pos_weight = torch.ones_like(positives)
    observed = positives > 0
    pos_weight[observed] = negatives[observed] / positives[observed]
    uncapped_maximum = float(pos_weight.max())
    if args.pos_weight_cap > 0:
        pos_weight.clamp_(max=args.pos_weight_cap)
    summary = {
        "source": "current train split only",
        "minimum": float(pos_weight.min()),
        "median": float(pos_weight.median()),
        "maximum": float(pos_weight.max()),
        "uncapped_maximum": uncapped_maximum,
        "cap": args.pos_weight_cap,
    }
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device)), summary


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, epoch, log_interval):
    model.train()
    model.esm.eval()
    total_loss = 0.0
    total_examples = 0
    started = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        labels = batch["labels"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        special_tokens_mask = batch["special_tokens_mask"]
        if special_tokens_mask is not None:
            special_tokens_mask = special_tokens_mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, attention_mask, special_tokens_mask)
            loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        if log_interval and batch_index % log_interval == 0:
            print(
                {
                    "epoch": epoch,
                    "batch": batch_index,
                    "batches": len(loader),
                    "mean_loss": total_loss / total_examples,
                    "elapsed_sec": round(time.time() - started, 2),
                },
                flush=True,
            )
    return total_loss / total_examples


@torch.no_grad()
def predict(model, loader, criterion, device, use_amp):
    model.eval()
    ids = []
    truth_lists = []
    targets = []
    probabilities = []
    total_loss = 0.0
    total_examples = 0
    for batch in loader:
        labels = batch["labels"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        special_tokens_mask = batch["special_tokens_mask"]
        if special_tokens_mask is not None:
            special_tokens_mask = special_tokens_mask.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, attention_mask, special_tokens_mask)
            loss = criterion(logits.float(), labels)
        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        ids.extend(batch["ids"])
        truth_lists.extend(batch["true_labels"])
        targets.append(labels.cpu().numpy().astype(np.uint8))
        probabilities.append(torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32))
    return (
        ids,
        truth_lists,
        np.concatenate(targets),
        np.concatenate(probabilities),
        total_loss / total_examples,
    )


def save_checkpoint(path, model, optimizer, config, epoch, threshold_policy, valid_metrics):
    torch.save(
        {
            "checkpoint_type": "head_only",
            "head_state_dict": model.head_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "epoch": epoch,
            "threshold_policy": json_ready(threshold_policy),
            "valid_metrics": valid_metrics,
        },
        path,
    )


def write_training_log(path: Path, rows: list[dict]):
    write_csv(path, rows)


def threshold_rows(policy: dict, vocabulary: list[str], validation_y: np.ndarray):
    thresholds = policy["thresholds"]
    if np.asarray(thresholds).ndim == 0:
        thresholds = np.full(len(vocabulary), float(thresholds))
    tuned = {row["label"]: row for row in policy["tuned_labels"]}
    support = validation_y.sum(axis=0).astype(int)
    return [
        {
            "class": label,
            "threshold": float(thresholds[index]),
            "validation_support": int(support[index]),
            "individually_tuned": label in tuned and policy["policy"].startswith("per_label"),
            "validation_f1_when_tuned": tuned.get(label, {}).get("validation_f1", ""),
        }
        for index, label in enumerate(vocabulary)
    ]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    result_dir = output_dir / "results"
    checkpoint_dir = output_dir / "checkpoints"
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    vocabulary = load_label_vocabulary(args.vocabulary)
    label_to_index = {label: index for index, label in enumerate(vocabulary)}
    full_train_frame = load_split(args.train_csv)
    train_frame = maybe_subset(full_train_frame, args.max_train_samples, args.seed)
    valid_frame = maybe_subset(load_split(args.valid_csv), args.max_valid_samples, args.seed)
    split_audit = {
        "train": validate_frame(train_frame, "train"),
        "valid": validate_frame(valid_frame, "valid"),
    }

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Missing dependency: transformers") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.esm_model, cache_dir=args.cache_dir)
    train_loader = make_loader(
        train_frame,
        tokenizer,
        vocabulary,
        args.max_length,
        args.batch_size,
        True,
        args.num_workers,
    )
    valid_loader = make_loader(
        valid_frame,
        tokenizer,
        vocabulary,
        args.max_length,
        args.eval_batch_size,
        False,
        args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    model = ESM2TransformerHeadClassifier(
        esm_model_name=args.esm_model,
        num_labels=len(vocabulary),
        dropout=args.dropout,
        freeze_esm=True,
        cache_dir=args.cache_dir,
        transformer_dim=args.transformer_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        transformer_ff_dim=args.transformer_ff_dim,
        pooling=args.pooling,
    ).to(device)
    criterion, pos_weight_summary = build_criterion(
        args, full_train_frame, label_to_index, device
    )
    del full_train_frame
    gc.collect()
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    config = {
        **vars(args),
        "device": str(device),
        "use_amp": use_amp,
        "freeze_esm": True,
        "num_labels": len(vocabulary),
        "vocabulary_source": "train split only",
        "test_used_for_selection": False,
        "pos_weight_summary": pos_weight_summary,
    }
    write_json(result_dir / f"{args.run_name}_config.json", config)
    write_json(result_dir / f"{args.run_name}_split_audit.json", split_audit)

    checkpoint_path = checkpoint_dir / f"{args.run_name}_best.pt"
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    training_rows = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            epoch,
            args.log_interval,
        )
        _, valid_truth_lists, valid_y, valid_probabilities, valid_loss = predict(
            model, valid_loader, criterion, device, use_amp
        )
        threshold_policy = tune_threshold_policy(
            valid_y,
            valid_probabilities,
            vocabulary,
            min_validation_positives=args.threshold_min_validation_positives,
        )
        known_metrics = threshold_policy["metrics"]
        full_metrics = full_label_metrics(
            valid_truth_lists,
            valid_probabilities,
            threshold_policy["thresholds"],
            vocabulary,
        )
        training_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "threshold_policy": threshold_policy["policy"],
            "global_threshold": threshold_policy["global_threshold"],
            "tuned_labels": threshold_policy["tuned_label_count"],
            "valid_known_micro_f1": known_metrics["micro_f1"],
            "valid_known_macro_f1": known_metrics["macro_f1_supported_labels"],
            "valid_full_micro_f1": full_metrics["micro_f1"],
            "valid_full_macro_f1": full_metrics["macro_f1_truth_labels"],
            "valid_full_exact_match": full_metrics["exact_match"],
            "elapsed_sec": time.time() - started,
        }
        training_rows.append(training_row)
        write_training_log(result_dir / f"{args.run_name}_training_log.csv", training_rows)
        write_json(
            result_dir / f"{args.run_name}_threshold_policy_epoch_{epoch}.json",
            json_ready(threshold_policy),
        )
        print(training_row, flush=True)

        score = known_metrics["micro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                config,
                epoch,
                threshold_policy,
                {"known_vocabulary": known_metrics, "full_labels": full_metrics},
            )
        else:
            epochs_without_improvement += 1
        del valid_y, valid_probabilities
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            print({"early_stopping_epoch": epoch, "best_epoch": best_epoch}, flush=True)
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_head_state_dict(checkpoint["head_state_dict"])
    selected_policy = checkpoint["threshold_policy"]
    selected_thresholds = selected_policy["thresholds"]

    valid_ids, valid_truth_lists, valid_y, valid_probabilities, valid_loss = predict(
        model, valid_loader, criterion, device, use_amp
    )
    valid_payload = {
        "loss": valid_loss,
        "known_vocabulary": known_vocabulary_metrics(
            valid_y, valid_probabilities, selected_thresholds
        ),
        "full_labels": full_label_metrics(
            valid_truth_lists, valid_probabilities, selected_thresholds, vocabulary
        ),
    }
    write_csv(
        result_dir / f"{args.run_name}_selected_thresholds.csv",
        threshold_rows(selected_policy, vocabulary, valid_y),
    )
    write_csv(
        result_dir / f"{args.run_name}_valid_class_metrics.csv",
        class_metric_rows(valid_y, valid_probabilities, selected_thresholds, vocabulary),
    )

    test_payload = None
    if not args.validation_only:
        test_frame = maybe_subset(load_split(args.test_csv), args.max_test_samples, args.seed)
        split_audit["test"] = validate_frame(test_frame, "test")
        test_loader = make_loader(
            test_frame,
            tokenizer,
            vocabulary,
            args.max_length,
            args.eval_batch_size,
            False,
            args.num_workers,
        )
        test_ids, test_truth_lists, test_y, test_probabilities, test_loss = predict(
            model, test_loader, criterion, device, use_amp
        )
        test_payload = {
            "loss": test_loss,
            "known_vocabulary": known_vocabulary_metrics(
                test_y, test_probabilities, selected_thresholds
            ),
            "full_labels": full_label_metrics(
                test_truth_lists, test_probabilities, selected_thresholds, vocabulary
            ),
        }
        write_csv(
            result_dir / f"{args.run_name}_test_class_metrics.csv",
            class_metric_rows(test_y, test_probabilities, selected_thresholds, vocabulary),
        )
        write_predictions(
            result_dir / f"{args.run_name}_test_predictions.csv",
            test_ids,
            test_truth_lists,
            test_probabilities,
            selected_thresholds,
            vocabulary,
        )

    final_payload = {
        "run_name": args.run_name,
        "best_epoch": best_epoch,
        "best_checkpoint": str(checkpoint_path),
        "config": config,
        "selected_threshold_policy": selected_policy,
        "validation": valid_payload,
        "test": test_payload,
        "split_audit": split_audit,
    }
    write_json(result_dir / f"{args.run_name}_final_metrics.json", final_payload)
    print(
        {
            "status": "complete",
            "run_name": args.run_name,
            "best_epoch": best_epoch,
            "validation_known_micro_f1": valid_payload["known_vocabulary"]["micro_f1"],
            "validation_full_micro_f1": valid_payload["full_labels"]["micro_f1"],
            "test_full_micro_f1": (
                test_payload["full_labels"]["micro_f1"] if test_payload is not None else None
            ),
            "metrics": str(result_dir / f"{args.run_name}_final_metrics.json"),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
