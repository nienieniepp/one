import json
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from config import LABEL2ID, RANDOM_SEED


@dataclass
class SplitData:
    train_texts: list
    val_texts: list
    test_texts: list
    train_labels: list
    val_labels: list
    test_labels: list


def preprocess_csv(csv_path):
    """读取 CSV，清洗并映射标签。"""
    df = pd.read_csv(csv_path).dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[df["label"].isin(LABEL2ID)]
    df["label_id"] = df["label"].map(LABEL2ID)
    return df[["text", "label_id"]]


def split_dataset(df, test_size=0.2, val_size=0.2):
    """先划分测试集，再从训练集中划分验证集。"""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=RANDOM_SEED,
        stratify=df["label_id"],
    )
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_size,
        random_state=RANDOM_SEED,
        stratify=train_df["label_id"],
    )

    return SplitData(
        train_texts=train_df["text"].tolist(),
        val_texts=val_df["text"].tolist(),
        test_texts=test_df["text"].tolist(),
        train_labels=train_df["label_id"].tolist(),
        val_labels=val_df["label_id"].tolist(),
        test_labels=test_df["label_id"].tolist(),
    )


def save_splits(split_data, save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "train": {"texts": split_data.train_texts, "labels": split_data.train_labels},
        "val": {"texts": split_data.val_texts, "labels": split_data.val_labels},
        "test": {"texts": split_data.test_texts, "labels": split_data.test_labels},
    }
    with open(save_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item
