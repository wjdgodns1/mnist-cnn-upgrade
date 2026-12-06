"""MLP / CNN 학습 스크립트 (CPU 기준).

예)
  python train.py --model mlp                 # 기준선 재학습 → checkpoints/mlp.pth
  python train.py --model cnn                 # → checkpoints/cnn.pth
  python train.py --model cnn --augment       # → checkpoints/cnn_aug.pth

원본 mnist.py 대비 수정 사항
  - [버그 수정] 원본은 test_loader 가 train_dataset 을 가리켜 '훈련 정확도'를 테스트 정확도로 출력함
  - 학습 데이터 60,000 장 중 5,000 장을 검증용으로 떼어 best 모델 선택 (테스트셋은 마지막에 1번만 평가)
  - Loss 를 데이터 개수로 올바르게 평균, 에폭별 기록을 results/<이름>_history.json 으로 저장
  - 학습 곡선 그래프 자동 저장 (results/<이름>_curves.png)
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import CKPT_DIR, DATA_ROOT, MNIST_MEAN, MNIST_STD, RESULTS_DIR
from models import build_model, count_params
from plot_curves import plot_single


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(augment, batch_size, val_size, seed, subset=None):
    normalize = [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    plain_tf = transforms.Compose(normalize)
    if augment:
        # 회전·이동·크기·기울기 변화를 학습 데이터에만 적용
        train_tf = transforms.Compose([
            transforms.RandomAffine(degrees=12, translate=(0.12, 0.12),
                                    scale=(0.85, 1.15), shear=8),
            *normalize,
        ])
    else:
        train_tf = plain_tf

    train_full = datasets.MNIST(DATA_ROOT, train=True, download=True, transform=train_tf)
    val_full = datasets.MNIST(DATA_ROOT, train=True, download=True, transform=plain_tf)
    test_set = datasets.MNIST(DATA_ROOT, train=False, download=True, transform=plain_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    if subset:  # 빠른 동작 확인용
        train_idx = train_idx[:subset]
        val_idx = val_idx[: max(1000, subset // 10)]

    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=1000)
    test_loader = DataLoader(test_set, batch_size=1000)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, 100.0 * correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "cnn"], required=True)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset", type=int, default=None, help="빠른 테스트용: 학습 샘플 수 제한")
    p.add_argument("--name", default=None, help="저장 이름 (기본: mlp / cnn / cnn_aug)")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = args.name or (args.model + ("_aug" if args.augment else ""))
    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader = make_loaders(
        args.augment, args.batch_size, args.val_size, args.seed, args.subset)

    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    # 원본도 Adam(lr=1e-3)을 쓰므로, 공정 비교를 위해 옵티마이저·학습률·에폭은 동일하게 둠
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print(f"[{name}] device={device}  params={count_params(model):,}  "
          f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}")

    history = {"name": name, "arch": args.model, "augment": args.augment,
               "params": count_params(model), "epochs": []}
    best_val, ckpt_path = -1.0, CKPT_DIR / f"{name}.pth"
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        history["epochs"].append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                                  "val_loss": va_loss, "val_acc": va_acc,
                                  "sec": time.time() - te})
        flag = ""
        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), ckpt_path)
            flag = "  * saved"
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:6.2f}% | "
              f"val loss {va_loss:.4f} acc {va_acc:6.2f}% | {time.time() - te:5.1f}s{flag}")

    # best 모델로 공식 테스트셋 1회 평가
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)
    history.update(best_val_acc=best_val, test_loss=test_loss, test_acc=test_acc,
                   total_sec=time.time() - t0)
    print(f"[{name}] MNIST test acc {test_acc:.2f}%  (loss {test_loss:.4f})  "
          f"total {history['total_sec']:.1f}s  → {ckpt_path}")

    hist_path = RESULTS_DIR / f"{name}_history.json"
    hist_path.write_text(json.dumps(history, indent=2))
    plot_single(history, RESULTS_DIR / f"{name}_curves.png")


if __name__ == "__main__":
    main()
