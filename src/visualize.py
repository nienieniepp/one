import json

import matplotlib.pyplot as plt

from config import FIGURE_DIR, OUTPUT_DIR


def main():
    with open(OUTPUT_DIR / "train_log_history.json", "r", encoding="utf-8") as f:
        logs = json.load(f)

    train_loss = []
    eval_loss = []
    eval_acc = []
    eval_f1 = []
    epochs = []

    for row in logs:
        if "loss" in row and "epoch" in row:
            train_loss.append(row["loss"])
        if "eval_loss" in row and "epoch" in row:
            epochs.append(row["epoch"])
            eval_loss.append(row["eval_loss"])
            eval_acc.append(row.get("eval_accuracy"))
            eval_f1.append(row.get("eval_f1_macro"))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    if train_loss:
        plt.plot(range(1, len(train_loss) + 1), train_loss, marker="o", label="train_loss")
    if eval_loss:
        plt.plot(epochs, eval_loss, marker="s", label="eval_loss")
    plt.title("Training / Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "loss_curve.png", dpi=150)

    plt.figure(figsize=(8, 5))
    if eval_acc:
        plt.plot(epochs, eval_acc, marker="o", label="eval_accuracy")
    if eval_f1:
        plt.plot(epochs, eval_f1, marker="s", label="eval_f1_macro")
    plt.title("Validation Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "metrics_curve.png", dpi=150)

    print(f"图表已保存到: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
