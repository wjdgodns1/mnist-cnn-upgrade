"""자체 손글씨 테스트셋으로 A~D 실험 비교.

  python evaluate_custom.py

출력 (results/)
  custom_eval.csv           : 실험별 전체 정확도 + 숫자별 정확도
  custom_eval.md            : 보고서에 붙일 표 (Markdown)
  confusion_<실험>.png      : 혼동 행렬
  errors_<실험>.png         : 틀린 샘플 모음 (원본 / 전처리 결과 / 예측)
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import CKPT_DIR, EXPERIMENTS, MY_DIGITS_DIR, RESULTS_DIR
from models import load_model
from preprocess import prepare


def load_testset():
    items = []
    for d in range(10):
        for p in sorted((MY_DIGITS_DIR / str(d)).glob("*.png")):
            items.append((p, d))
    return items


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def mnist_test_acc(ckpt_name):
    h = RESULTS_DIR / ckpt_name.replace(".pth", "_history.json")
    return json.loads(h.read_text()).get("test_acc") if h.exists() else None


def main():
    items = load_testset()
    if not items:
        raise SystemExit(f"{MY_DIGITS_DIR} 가 비어 있습니다. collect_testset.py 로 먼저 수집하세요.")
    counts = np.bincount([d for _, d in items], minlength=10)
    print(f"자체 테스트셋 {len(items)}장 (숫자별 {counts.tolist()})")
    RESULTS_DIR.mkdir(exist_ok=True)
    canvases = [Image.open(p).convert("L") for p, _ in items]
    labels = np.array([d for _, d in items])

    rows = []
    for name, arch, ckpt, method in EXPERIMENTS:
        ckpt_path = CKPT_DIR / ckpt
        if not ckpt_path.exists():
            print(f"  - {name}: {ckpt} 없음 → 건너뜀")
            continue
        model = load_model(arch, ckpt_path)
        prepped = [prepare(c, method) for c in canvases]
        x = torch.cat([t for _, t in prepped])
        with torch.no_grad():
            prob = torch.softmax(model(x), 1).numpy()
        pred = prob.argmax(1)
        acc = 100.0 * (pred == labels).mean()
        per_digit = [100.0 * (pred[labels == d] == d).mean() if (labels == d).any() else float("nan")
                     for d in range(10)]
        mean_conf_correct = 100.0 * prob[np.arange(len(pred)), pred][pred == labels].mean() \
            if (pred == labels).any() else float("nan")
        rows.append({"experiment": name, "mnist_test_acc": mnist_test_acc(ckpt),
                     "custom_acc": acc, "correct": int((pred == labels).sum()), "n": len(labels),
                     "mean_conf_when_correct": mean_conf_correct,
                     **{f"digit_{d}": per_digit[d] for d in range(10)}})
        print(f"  - {name:26s} custom acc {acc:6.2f}%  ({rows[-1]['correct']}/{len(labels)})")

        save_confusion(labels, pred, name, RESULTS_DIR / f"confusion_{slug(name)}.png")
        save_errors(canvases, prepped, labels, pred, prob, name, RESULTS_DIR / f"errors_{slug(name)}.png")

    if not rows:
        raise SystemExit("평가할 체크포인트가 없습니다. train.py 로 먼저 학습하세요.")

    with open(RESULTS_DIR / "custom_eval.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}"

    lines = ["| 실험 | MNIST 테스트 정확도(%) | 자체 테스트셋 정확도(%) | 맞힌 개수 |",
             "|---|---|---|---|"]
    lines += [f"| {r['experiment']} | {fmt(r['mnist_test_acc'])} | {fmt(r['custom_acc'])} | "
              f"{r['correct']}/{r['n']} |" for r in rows]
    lines += ["", "| 실험 | " + " | ".join(str(d) for d in range(10)) + " |",
              "|---|" + "---|" * 10]
    lines += [f"| {r['experiment']} | " + " | ".join(fmt(r[f'digit_{d}']) for d in range(10)) + " |"
              for r in rows]
    (RESULTS_DIR / "custom_eval.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n결과 저장: {RESULTS_DIR}")


def save_confusion(labels, pred, title, path):
    cm = np.zeros((10, 10), int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_errors(canvases, prepped, labels, pred, prob, title, path, max_show=24):
    wrong = np.nonzero(pred != labels)[0][:max_show]
    if len(wrong) == 0:
        return
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 1.1, rows * 1.4))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, i in enumerate(wrong):
        r, c = divmod(k, cols)
        axes[r, 2 * c].imshow(canvases[i], cmap="gray")
        axes[r, 2 * c].set_title(f"true {labels[i]}", fontsize=7)
        axes[r, 2 * c + 1].imshow(prepped[i][0], cmap="gray")
        axes[r, 2 * c + 1].set_title(f"pred {pred[i]} ({prob[i, pred[i]] * 100:.0f}%)", fontsize=7, color="red")
    fig.suptitle(f"{title} - errors", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
