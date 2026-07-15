import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


FULL_EC_RE = re.compile(r"^\s*([1-7]\.\d+\.\d+\.\d+)(?=\s|\{|$)")
DEFAULT_RAW = "data/raw/full_ec_annotations.csv"
DEFAULT_SPLIT_DIR = "data/locked_splits"
DEFAULT_OUTPUT_DIR = "data/processed"
LEVEL1_SPLIT_NAMES = {
    "train": "cached_full_t33_lr3e4_posweight_train.csv",
    "valid": "cached_full_t33_lr3e4_posweight_valid.csv",
    "test": "cached_full_t33_lr3e4_posweight_test.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover complete four-part EC labels on the locked level-1 split IDs."
    )
    parser.add_argument("--raw", default=DEFAULT_RAW)
    parser.add_argument("--source_split_dir", default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def ec_sort_key(label: str):
    return tuple(int(part) for part in label.split("."))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def label_summary(label_lists) -> dict:
    counts = Counter(label for labels in label_lists for label in labels)
    cardinalities = [len(labels) for labels in label_lists]
    return {
        "unique_labels": len(counts),
        "label_annotations": int(sum(counts.values())),
        "mean_labels_per_sample": float(sum(cardinalities) / len(cardinalities)),
        "max_labels_per_sample": int(max(cardinalities)),
        "support_1_labels": int(sum(count == 1 for count in counts.values())),
        "support_lt_5_labels": int(sum(count < 5 for count in counts.values())),
        "support_ge_5_labels": int(sum(count >= 5 for count in counts.values())),
        "support_ge_10_labels": int(sum(count >= 10 for count in counts.values())),
        "top_labels": [
            {"label": label, "count": int(count)} for label, count in counts.most_common(25)
        ],
    }


def overlap_summary(frames: dict) -> dict:
    result = {}
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    for left, right in pairs:
        left_ids = set(frames[left]["id"])
        right_ids = set(frames[right]["id"])
        left_sequences = set(frames[left]["seq"])
        right_sequences = set(frames[right]["seq"])
        result[f"{left}_{right}"] = {
            "id_overlap": len(left_ids & right_ids),
            "exact_sequence_overlap": len(left_sequences & right_sequences),
        }
    return result


def main() -> None:
    args = parse_args()
    raw_path = Path(args.raw)
    source_split_dir = Path(args.source_split_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    required = {"id", "ec_number", "seq"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"raw input is missing required columns: {missing}")

    labels_by_id = defaultdict(set)
    normalized_rows = 0
    rejected_examples = []
    for row in raw.itertuples(index=False):
        match = FULL_EC_RE.match(row.ec_number)
        if match:
            labels_by_id[row.id.strip()].add(match.group(1))
            normalized_rows += 1
        elif len(rejected_examples) < 25:
            rejected_examples.append(row.ec_number)

    frames = {}
    label_lists = {}
    split_paths = {}
    for split_name, filename in LEVEL1_SPLIT_NAMES.items():
        source_path = source_split_dir / filename
        frame = pd.read_csv(source_path, dtype=str, keep_default_na=False)
        labels = frame["id"].map(
            lambda seq_id: sorted(labels_by_id.get(seq_id.strip(), set()), key=ec_sort_key)
        )
        missing_ids = frame.loc[~labels.map(bool), "id"].tolist()
        if missing_ids:
            raise ValueError(
                f"{split_name} contains {len(missing_ids)} IDs without a complete numeric EC; "
                f"examples: {missing_ids[:10]}"
            )
        output = frame[["id", "seq"]].copy()
        output.insert(1, "ec_number", labels.map(";".join))
        output_path = output_dir / f"level4_{split_name}.csv"
        output.to_csv(output_path, index=False)
        frames[split_name] = output
        label_lists[split_name] = labels.tolist()
        split_paths[split_name] = str(output_path)

    train_counts = Counter(label for labels in label_lists["train"] for label in labels)
    train_labels = sorted(train_counts, key=ec_sort_key)
    vocabulary_path = output_dir / "train_label_vocabulary.txt"
    vocabulary_path.write_text("\n".join(train_labels) + "\n", encoding="utf-8")
    write_json(
        output_dir / "train_label_vocabulary.json",
        {
            "source": "train split only",
            "size": len(train_labels),
            "labels": train_labels,
            "support": {label: int(train_counts[label]) for label in train_labels},
        },
    )

    all_output = pd.concat(
        [frames["train"], frames["valid"], frames["test"]], ignore_index=True
    ).sort_values("id")
    all_output_path = output_dir / "level4_all.csv"
    all_output.to_csv(all_output_path, index=False)

    train_label_set = set(train_labels)
    unseen = {}
    for split_name in ("valid", "test"):
        split_label_set = {label for labels in label_lists[split_name] for label in labels}
        unseen_labels = sorted(split_label_set - train_label_set, key=ec_sort_key)
        rows_with_unseen = sum(
            any(label not in train_label_set for label in labels)
            for labels in label_lists[split_name]
        )
        unseen_annotations = sum(
            sum(label not in train_label_set for label in labels)
            for labels in label_lists[split_name]
        )
        unseen[split_name] = {
            "unseen_labels": len(unseen_labels),
            "rows_with_unseen": int(rows_with_unseen),
            "unseen_annotations": int(unseen_annotations),
            "labels": unseen_labels,
        }

    duplicate_audit = {
        split_name: {
            "duplicate_ids": int(frame["id"].duplicated().sum()),
            "duplicate_sequences": int(frame["seq"].duplicated().sum()),
            "min_sequence_length": int(frame["seq"].str.len().min()),
            "max_sequence_length": int(frame["seq"].str.len().max()),
        }
        for split_name, frame in frames.items()
    }
    audit = {
        "raw": {
            "path": str(raw_path),
            "sha256": sha256_file(raw_path),
            "rows": int(len(raw)),
            "unique_ids": int(raw["id"].nunique()),
            "normalized_complete_ec_rows": int(normalized_rows),
            "rejected_provisional_or_invalid_rows": int(len(raw) - normalized_rows),
            "rejected_examples": rejected_examples,
        },
        "protocol": {
            "full_ec_regex": FULL_EC_RE.pattern,
            "sequence_policy": "reuse locked level-1 split sequences and truncation exactly",
            "label_vocabulary_source": "train split only",
            "test_used_for_selection": False,
        },
        "paths": {
            **split_paths,
            "all": str(all_output_path),
            "train_vocabulary": str(vocabulary_path),
        },
        "splits": {
            split_name: {
                "samples": int(len(frames[split_name])),
                **label_summary(label_lists[split_name]),
            }
            for split_name in ("train", "valid", "test")
        },
        "unseen_vs_train": unseen,
        "duplicates_and_lengths": duplicate_audit,
        "overlap": overlap_summary(frames),
    }
    audit_path = output_dir / "level4_data_audit.json"
    write_json(audit_path, audit)
    print(
        {
            "status": "complete",
            "train_samples": len(frames["train"]),
            "valid_samples": len(frames["valid"]),
            "test_samples": len(frames["test"]),
            "train_vocabulary": len(train_labels),
            "valid_unseen": unseen["valid"]["unseen_labels"],
            "test_unseen": unseen["test"]["unseen_labels"],
            "audit": str(audit_path),
        }
    )


if __name__ == "__main__":
    main()
