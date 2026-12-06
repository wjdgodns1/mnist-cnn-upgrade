"""자체 손글씨 테스트셋 수집 도구 (Tkinter).

  python collect_testset.py --writer me --per-digit 10

화면에 표시되는 숫자를 그리고 [저장](Enter)을 누르면
my_digits/<라벨>/<작성자>_<라벨>_<번호>.png 로 '원본 캔버스 그대로(280x280)' 저장합니다.
전처리 전 원본을 저장해 두어야 나중에 legacy / 새 전처리를 같은 그림으로 비교할 수 있습니다.

요청 순서는 무작위로 섞습니다 (같은 숫자를 연속으로 그리면 점점 똑같은 모양이 되므로).
일부러 위치·크기·기울기를 다양하게 그려야 '실사용' 테스트셋이 됩니다.
"""
import argparse
import random
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw

from config import CANVAS_SIZE, LINE_WIDTH, MY_DIGITS_DIR

TIPS = ["평소처럼", "작게", "크게", "왼쪽/위로 치우치게", "오른쪽/아래로 치우치게",
        "살짝 기울여서", "빠르게 흘려서", "평소처럼", "굵고 또박또박", "아무렇게나"]


class Collector:
    def __init__(self, root, writer, per_digit):
        self.root, self.writer = root, writer
        self.queue = []
        for d in range(10):
            for i in range(per_digit):
                path = MY_DIGITS_DIR / str(d) / f"{writer}_{d}_{i:02d}.png"
                if not path.exists():          # 이어서 수집 가능
                    self.queue.append((d, i, path))
        random.shuffle(self.queue)
        self.total = 10 * per_digit
        self.saved = []                        # 되돌리기용

        root.title("자체 테스트셋 수집")
        self.prompt = tk.Label(root, font=("Helvetica", 20, "bold"))
        self.prompt.pack(pady=(10, 0))
        self.tip = tk.Label(root, font=("Helvetica", 11), fg="#555")
        self.tip.pack()
        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white", cursor="pencil")
        self.canvas.pack(padx=10, pady=8)
        bar = tk.Frame(root)
        bar.pack(pady=(0, 10))
        tk.Button(bar, text="지우기 (Esc)", width=11, command=self.clear).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="저장 (Enter)", width=11, command=self.save).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="직전 취소", width=11, command=self.undo).pack(side=tk.LEFT, padx=3)

        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.draw)
        root.bind("<Return>", lambda e: self.save())
        root.bind("<Escape>", lambda e: self.clear())
        self.clear()
        self.update_prompt()

    def start(self, e):
        self.last = (e.x, e.y)

    def draw(self, e):
        x0, y0 = self.last
        self.canvas.create_line(x0, y0, e.x, e.y, width=LINE_WIDTH, capstyle=tk.ROUND, smooth=True)
        self.pil_draw.line([x0, y0, e.x, e.y], fill=0, width=LINE_WIDTH, joint="curve")
        r = LINE_WIDTH / 2
        self.pil_draw.ellipse([e.x - r, e.y - r, e.x + r, e.y + r], fill=0)  # 둥근 끝
        self.last = (e.x, e.y)

    def clear(self):
        self.canvas.delete("all")
        self.img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pil_draw = ImageDraw.Draw(self.img)

    def update_prompt(self):
        if not self.queue:
            self.prompt.config(text="수집 완료!")
            self.tip.config(text=f"{MY_DIGITS_DIR} 에 저장됨")
            return
        d, i, _ = self.queue[-1]
        done = self.total - len(self.queue)
        self.prompt.config(text=f"숫자  {d}  를 그려 주세요   ({done + 1}/{self.total})")
        self.tip.config(text=f"권장 스타일: {TIPS[i % len(TIPS)]}")

    def save(self):
        if not self.queue:
            return
        if not self.canvas.find_all():
            messagebox.showinfo("알림", "먼저 숫자를 그려 주세요.")
            return
        d, i, path = self.queue.pop()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.save(path)
        self.saved.append((d, i, path))
        self.clear()
        self.update_prompt()

    def undo(self):
        if not self.saved:
            return
        item = self.saved.pop()
        item[2].unlink(missing_ok=True)
        self.queue.append(item)
        self.clear()
        self.update_prompt()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="me", help="작성자 이름 (여러 명이 그리면 각자 다르게)")
    ap.add_argument("--per-digit", type=int, default=10)
    args = ap.parse_args()
    root = tk.Tk()
    Collector(root, args.writer, args.per_digit)
    root.mainloop()
