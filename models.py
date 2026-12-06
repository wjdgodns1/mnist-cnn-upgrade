import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleNN(nn.Module):
    """원본 저장소의 3층 MLP (비교 기준선). 구조를 바꾸지 않습니다."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ImprovedCNN(nn.Module):
    """Conv2d + BatchNorm + MaxPool + Dropout 구조의 경량 CNN (CPU 학습용).

    입력 1x28x28 → [Conv 32 → BN → ReLU → Pool] 32x14x14
                 → [Conv 64 → BN → ReLU → Pool] 64x7x7
                 → Dropout → FC 128 → Dropout → FC 10
    """

    def __init__(self, dropout_conv=0.25, dropout_fc=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 28 → 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 14 → 7
            nn.Dropout(dropout_conv),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_fc),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


ARCHS = {"mlp": SimpleNN, "cnn": ImprovedCNN}


def build_model(arch: str) -> nn.Module:
    return ARCHS[arch]()


def load_model(arch: str, ckpt_path, device="cpu") -> nn.Module:
    model = build_model(arch)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
