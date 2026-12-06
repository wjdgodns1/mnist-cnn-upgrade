"""마우스로 그린 캔버스 이미지(흰 배경, 검은 글씨) → 모델 입력 텐서.

legacy      : 원본 draw_predict.py 와 동일 (반전 후 28x28 로 단순 축소)
mnist_style : MNIST 데이터셋 제작 방식을 흉내 낸 개선 전처리
              1) 반전  2) 글씨 영역(bounding box)만 잘라 여백 제거
              3) 긴 변을 20px 로 비율 유지 축소 (획이 너무 얇아지면 미리 굵게)
              4) 28x28 빈 화면에 무게중심(center of mass)이 정중앙에 오도록 배치
"""
import math

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from config import LINE_WIDTH, MNIST_MEAN, MNIST_STD

DIGIT_BOX = 20          # MNIST 원본: 숫자를 20x20 안에 넣고 28x28 중앙에 배치
MIN_STROKE_PX = 2.0     # 28x28 에서 이 정도 굵기는 유지 (MNIST 획 두께와 비슷하게)
INK_THRESHOLD = 30      # 반전 후 이 값보다 밝으면 '잉크'로 간주


def legacy_preprocess(canvas_img: Image.Image) -> Image.Image:
    inv = ImageOps.invert(canvas_img.convert("L"))
    return inv.resize((28, 28), Image.LANCZOS)


def mnist_style_preprocess(canvas_img: Image.Image, line_width: int = LINE_WIDTH) -> Image.Image:
    inv = ImageOps.invert(canvas_img.convert("L"))
    arr = np.asarray(inv)
    ys, xs = np.nonzero(arr > INK_THRESHOLD)
    if len(xs) == 0:
        return Image.new("L", (28, 28), 0)

    # 2) 여백 제거
    crop = inv.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    scale = DIGIT_BOX / max(w, h)

    # 3-a) 크게 그린 글씨는 축소하면 획이 1px 이하로 얇아짐 → 축소 전에 굵게(dilation)
    if line_width * scale < MIN_STROKE_PX:
        extra = math.ceil(MIN_STROKE_PX / scale - line_width)
        k = extra + 1 if extra % 2 == 0 else extra   # MaxFilter 크기는 홀수
        if k >= 3:
            crop = ImageOps.expand(crop, border=k, fill=0).filter(ImageFilter.MaxFilter(k))
            w, h = crop.size
            scale = DIGIT_BOX / max(w, h)

    # 3-b) 비율 유지 축소
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    digit = crop.resize((nw, nh), Image.LANCZOS)

    # 4) 무게중심을 (14, 14) 에 맞춰 배치
    d = np.asarray(digit, dtype=np.float64)
    total = d.sum()
    if total > 0:
        cy = (d.sum(axis=1) * np.arange(nh)).sum() / total
        cx = (d.sum(axis=0) * np.arange(nw)).sum() / total
    else:
        cy, cx = nh / 2, nw / 2
    left = int(round(14 - cx))
    top = int(round(14 - cy))
    left = min(max(left, 0), 28 - nw)
    top = min(max(top, 0), 28 - nh)

    out = Image.new("L", (28, 28), 0)
    out.paste(digit, (left, top))
    return out


PREPROCESSORS = {
    "legacy": legacy_preprocess,
    "mnist_style": mnist_style_preprocess,
}


def to_tensor(img28: Image.Image) -> torch.Tensor:
    """28x28 L 이미지(검은 배경, 흰 글씨) → 정규화된 1x1x28x28 텐서."""
    x = torch.from_numpy(np.asarray(img28, dtype=np.float32) / 255.0)
    x = (x - MNIST_MEAN) / MNIST_STD
    return x.unsqueeze(0).unsqueeze(0)


def prepare(canvas_img: Image.Image, method: str):
    """(28x28 미리보기 이미지, 모델 입력 텐서) 반환."""
    img28 = PREPROCESSORS[method](canvas_img)
    return img28, to_tensor(img28)
