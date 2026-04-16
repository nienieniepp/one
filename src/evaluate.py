import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from config import DATA_PROCESSED, FIGURE_DIR, ID2LABEL, MAX_LENGTH, OUTPUT_DIR
from data_utils import SentimentDataset


def main():
    with open(DATA_PROCESSED / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR / "best_model")
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR / "best_model")

    test_dataset = SentimentDataset(
        splits["test"]["texts"],
        splits["test"]["labels"],
        tokenizer,
        max_length=MAX_LENGTH,
    )

    trainer = Trainer(model=model, tokenizer=tokenizer)
    predictions = trainer.predict(test_dataset)

    y_true = np.array(splits["test"]["labels"])
    y_pred = predictions.predictions.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        target_names=[ID2LABEL[i] for i in range(len(ID2LABEL))],
        digits=4,
    )
    print("\n测试集分类报告:\n")
    print(report)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "test_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[ID2LABEL[i] for i in range(len(ID2LABEL))],
        yticklabels=[ID2LABEL[i] for i in range(len(ID2LABEL))],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=150)
    print(f"混淆矩阵已保存: {FIGURE_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
