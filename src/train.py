import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from config import (
    DATA_PROCESSED,
    DATA_RAW,
    ID2LABEL,
    LABEL2ID,
    MAX_LENGTH,
    MODEL_NAME,
    OUTPUT_DIR,
)
from data_utils import SentimentDataset, preprocess_csv, save_splits, split_dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] 数据预处理...")
    df = preprocess_csv(DATA_RAW)
    split_data = split_dataset(df)
    save_splits(split_data, DATA_PROCESSED)

    print("[2/4] 加载 tokenizer 与模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = SentimentDataset(
        split_data.train_texts,
        split_data.train_labels,
        tokenizer,
        max_length=MAX_LENGTH,
    )
    val_dataset = SentimentDataset(
        split_data.val_texts,
        split_data.val_labels,
        tokenizer,
        max_length=MAX_LENGTH,
    )

    print("[3/4] 开始训练...")
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        num_train_epochs=4,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("[4/4] 保存模型与训练历史...")
    model_save_dir = OUTPUT_DIR / "best_model"
    trainer.save_model(str(model_save_dir))
    tokenizer.save_pretrained(str(model_save_dir))

    with open(OUTPUT_DIR / "train_log_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=2)

    metrics = trainer.evaluate()
    with open(OUTPUT_DIR / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("训练完成，验证集指标：", metrics)


if __name__ == "__main__":
    main()
