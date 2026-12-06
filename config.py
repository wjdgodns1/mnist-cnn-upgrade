"""프로젝트 공통 설정.

캔버스 크기·선 굵기는 자체 테스트셋 수집(collect_testset.py)과
비교 GUI(gui_compare.py)가 반드시 같은 값을 써야 공정한 비교가 됩니다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"            # data/MNIST/raw/... (원본 저장소의 data 폴더를 그대로 복사)
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
MY_DIGITS_DIR = ROOT / "my_digits"    # 자체 테스트셋: my_digits/<라벨>/<이름>_<번호>.png

CANVAS_SIZE = 280
LINE_WIDTH = 18

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# 비교 실험 구성: (표시 이름, 모델 구조, 체크포인트 파일, 전처리 방식)
#   A → B : 전처리 개선 효과   (모델은 같고 전처리만 바뀜)
#   B → C : 구조 개선 효과     (전처리는 같고 MLP → CNN)
#   C → D : 데이터 증강 효과   (구조·전처리 같고 증강만 추가)
#   E     : (선택) 전처리 없이 증강만으로 얼마나 버티는지 — A 와 비교
EXPERIMENTS = [
    ("A. MLP (original prep)", "mlp", "mlp.pth", "legacy"),
    ("B. MLP + new prep",      "mlp", "mlp.pth", "mnist_style"),
    ("C. CNN + new prep",      "cnn", "cnn.pth", "mnist_style"),
    ("D. CNN + aug + new prep", "cnn", "cnn_aug.pth", "mnist_style"),
    ("E. CNN + aug (original prep)", "cnn", "cnn_aug.pth", "legacy"),
]
