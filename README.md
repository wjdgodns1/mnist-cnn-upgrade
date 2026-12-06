# CPU 기반 실시간 손글씨 숫자 인식 — MLP → CNN 개선

마우스로 그린 숫자를 실시간으로 인식하는 PyTorch + Tkinter 프로젝트입니다.
원본의 3층 MLP를 CNN으로 바꾸고, 손글씨 전처리·데이터 증강과 모델 비교 GUI를 더해
**GPU 없이 CPU만으로** 학습·시연할 수 있게 만들었습니다.

- 참고 코드: [SakshamVats/pytorch-mnist-net](https://github.com/SakshamVats/pytorch-mnist-net)
  ([ZIP 다운로드](https://github.com/SakshamVats/pytorch-mnist-net/archive/refs/heads/main.zip))

## 주요 기능
- **MLP vs CNN 비교**: Conv2d + BatchNorm + MaxPool + Dropout 구조의 경량 CNN
- **손글씨 전처리**: 여백 제거 → 비율 유지 20px 축소 → 무게중심 정렬 (MNIST 제작 방식)
- **데이터 증강**: RandomAffine (회전·이동·크기·기울기)
- **비교 GUI**: 실시간 예측, 여러 모델 동시 비교, Top-3 확률, 전처리 이미지 표시, 학습 곡선 저장
- **자체 테스트셋**: 직접 그린 숫자 100장을 모아 개선 전후 인식률을 수치로 비교

## 결과 (MNIST 공식 테스트셋, 10 에폭, CPU)
| 모델 | 파라미터 | 테스트 정확도 |
|---|---|---|
| MLP (원본 구조) | 109,386 | 97.88% |
| CNN | 421,834 | 99.14% |
| CNN + 증강 | 421,834 | 99.13% |

![학습 곡선](results/curves_compare.png)

## 결과 (마우스로 직접 그린 자체 테스트셋 100장)
| 실험 | 모델 | 학습 증강 | 추론 전처리 | 정확도 |
|---|---|---|---|---|
| A | MLP | X | 원본 | 50% |
| B | MLP | X | 개선 | 93% |
| C | CNN | X | 개선 | 97% |
| D | CNN | O | 개선 | **97%** |
| E | CNN | O | 원본 | 94% |

- 전처리 개선만으로 MLP 인식률이 50% → 93% (+43%p)
- CNN 전환으로 93% → 97% (+4%p)
- 증강만 적용해도(전처리 없이) 94%까지 회복
- 숫자별 정확도·혼동 행렬·오답 모음: [`results/`](results/) (`custom_eval.md`, `confusion_*.png`, `errors_*.png`)

## 폴더 구조
```
mnist-cnn-upgrade/
├── config.py           # 공통 설정 (캔버스 크기·선 굵기·실험 A~E 정의)
├── models.py           # SimpleNN(원본 MLP) / ImprovedCNN
├── preprocess.py       # legacy(원본) / mnist_style(여백 제거 + 20px 축소 + 무게중심 정렬)
├── train.py            # 학습 (증강 옵션, 검증 분리, 기록·그래프 저장)
├── plot_curves.py      # 여러 모델 학습 곡선 비교 그래프
├── collect_testset.py  # 자체 손글씨 테스트셋 수집 GUI
├── evaluate_custom.py  # 자체 테스트셋으로 A~E 비교 → 표·혼동행렬·오답 모음
├── gui_compare.py      # 실시간 비교 GUI (모델 선택, Top-3 확률, 학습 곡선 저장)
├── data/MNIST/raw/     # ← 원본 저장소의 data 폴더를 그대로 복사
├── checkpoints/        # mlp.pth / cnn.pth / cnn_aug.pth
├── results/            # 학습 기록, 그래프, 평가 표
└── my_digits/0..9/     # 자체 테스트셋 (원본 캔버스 280x280 PNG)
```

## 실행 순서
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pillow numpy matplotlib

# 1) 학습 (같은 조건: Adam lr=1e-3, batch 128, 10 epoch, seed 42)
python train.py --model mlp
python train.py --model cnn
python train.py --model cnn --augment
python plot_curves.py                      # results/curves_compare.png

# 2) 자체 테스트셋 수집 (숫자별 10개 = 100장, 무작위 순서로 요청)
python collect_testset.py --writer me
#    (선택) 친구에게도 부탁: python collect_testset.py --writer friend1

# 3) 정량 비교
python evaluate_custom.py                  # results/custom_eval.md, confusion_*.png, errors_*.png

# 4) 시연
python gui_compare.py
```

## 실험 설계 (어떤 개선이 얼마나 효과가 있었는지 분리)
| 실험 | 모델 | 학습 증강 | 추론 전처리 | 비교 포인트 |
|---|---|---|---|---|
| A | MLP | X | 원본 | 기준선 |
| B | MLP | X | 개선 | A→B: 전처리 효과 |
| C | CNN | X | 개선 | B→C: 구조 효과 |
| D | CNN | O | 개선 | C→D: 증강 효과 (최종) |
| E | CNN | O | 원본 | A→E: 전처리 없이 증강만의 효과 |

## 원본 코드에서 고친 점
- `mnist.py` 의 `test_loader` 가 `train_dataset` 을 쓰고 있어 **출력된 '테스트 정확도'가 사실은 훈련 정확도**였음 → 수정
- 모델 경로가 `"MNIST\mnist_model_best.pth"` (Windows 역슬래시, 실제 파일은 루트) → `config.py` 로 통일
- Loss 평균 계산 방식 수정, best 모델은 검증셋(5,000장)으로 선택하고 테스트셋은 마지막에 1번만 평가
- 원본도 이미 Adam 을 사용하므로, 옵티마이저는 '추가 개선'이 아니라 '동일 조건'으로 둠
