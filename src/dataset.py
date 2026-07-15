from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


REQUIRED_COLUMNS = ["id", "ec_number", "seq"]


def ec_sort_key(label: str):
    return tuple(int(part) for part in label.split("."))


def parse_label_string(value: str) -> list[str]:
    labels = [part.strip() for part in str(value).split(";") if part.strip()]
    if not labels:
        raise ValueError("empty EC label string")
    if len(labels) != len(set(labels)):
        raise ValueError(f"duplicate EC labels: {value}")
    for label in labels:
        parts = label.split(".")
        if len(parts) != 4 or parts[0] not in {str(index) for index in range(1, 8)}:
            raise ValueError(f"invalid four-part EC label: {label}")
        if not all(part.isdigit() for part in parts):
            raise ValueError(f"non-numeric four-part EC label: {label}")
    return sorted(labels, key=ec_sort_key)


def load_label_vocabulary(path: str) -> list[str]:
    labels = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    labels = [label for label in labels if label]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError(f"invalid or duplicate labels in vocabulary: {path}")
    return labels


def load_split(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns in {path}: {missing}")
    frame = frame[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].str.strip()
    frame["label_list"] = frame["ec_number"].map(parse_label_string)
    return frame


class SparseLevel4Dataset(Dataset):
    def __init__(self, frame: pd.DataFrame, label_to_index: dict[str, int]):
        self.ids = frame["id"].tolist()
        self.sequences = frame["seq"].tolist()
        self.true_labels = frame["label_list"].tolist()
        self.label_indices = [
            [label_to_index[label] for label in labels if label in label_to_index]
            for labels in self.true_labels
        ]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        return {
            "id": self.ids[index],
            "seq": self.sequences[index],
            "true_labels": self.true_labels[index],
            "label_indices": self.label_indices[index],
        }


class Level4BatchCollator:
    def __init__(self, tokenizer, max_length: int, num_labels: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_labels = num_labels

    def __call__(self, examples):
        encoded = self.tokenizer(
            [example["seq"] for example in examples],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        targets = torch.zeros((len(examples), self.num_labels), dtype=torch.float32)
        for row_index, example in enumerate(examples):
            if example["label_indices"]:
                targets[row_index, example["label_indices"]] = 1.0
        return {
            "ids": [example["id"] for example in examples],
            "true_labels": [example["true_labels"] for example in examples],
            "labels": targets,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "special_tokens_mask": encoded.get("special_tokens_mask"),
        }


def count_known_labels(frame: pd.DataFrame, label_to_index: dict[str, int]) -> torch.Tensor:
    counts = torch.zeros(len(label_to_index), dtype=torch.float32)
    for labels in frame["label_list"]:
        for label in labels:
            index = label_to_index.get(label)
            if index is not None:
                counts[index] += 1
    return counts
