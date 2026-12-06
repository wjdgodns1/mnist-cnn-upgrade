"""학습 곡선 그래프 저장.

  python plot_curves.py      # results/*_history.json 을 모두 모아 비교 그래프 저장
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR

# 그래프 글자는 영어로 둠 (matplotlib 기본 폰트에 한글이 없어 깨지는 문제 방지)


def plot_single(history, out_path):
    ep = [e["epoch"] for e in history["epochs"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ep, [e["train_loss"] for e in history["epochs"]], "o-", label="train")
    ax1.plot(ep, [e["val_loss"] for e in history["epochs"]], "s-", label="val")
    ax1.set(title=f"{history['name']} - Loss", xlabel="epoch", ylabel="loss")
    ax2.plot(ep, [e["train_acc"] for e in history["epochs"]], "o-", label="train")
    ax2.plot(ep, [e["val_acc"] for e in history["epochs"]], "s-", label="val")
    ax2.set(title=f"{history['name']} - Accuracy (%)", xlabel="epoch", ylabel="accuracy")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_comparison(results_dir=RESULTS_DIR, out_path=None):
    results_dir = Path(results_dir)
    out_path = Path(out_path or results_dir / "curves_compare.png")
    histories = [json.loads(p.read_text()) for p in sorted(results_dir.glob("*_history.json"))]
    if not histories:
        raise FileNotFoundError("results/ 에 *_history.json 이 없습니다. train.py 를 먼저 실행하세요.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for h in histories:
        ep = [e["epoch"] for e in h["epochs"]]
        label = f"{h['name']} (test {h.get('test_acc', float('nan')):.2f}%)"
        ax1.plot(ep, [e["val_loss"] for e in h["epochs"]], "o-", label=label)
        ax2.plot(ep, [e["val_acc"] for e in h["epochs"]], "o-", label=label)
    ax1.set(title="Validation loss", xlabel="epoch", ylabel="loss")
    ax2.set(title="Validation accuracy (%)", xlabel="epoch", ylabel="accuracy")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print("saved:", save_comparison())
