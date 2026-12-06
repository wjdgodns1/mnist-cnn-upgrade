"""MLP vs CNN 실시간 비교 GUI (Tkinter).

  python gui_compare.py

- 마우스를 뗄 때마다 자동 예측 (실시간)
- config.EXPERIMENTS 의 A~D 실험을 체크박스로 골라 동시 비교
- 실험별 상위 3개 후보 확률 막대 + 모델이 실제로 본 28x28 전처리 이미지 표시
- [학습 곡선 저장] : results/curves_compare.png 생성 후 미리보기
"""
import tkinter as tk
from tkinter import messagebox

import torch
from PIL import Image, ImageDraw, ImageTk

from config import CANVAS_SIZE, CKPT_DIR, EXPERIMENTS, LINE_WIDTH
from models import load_model
from plot_curves import save_comparison
from preprocess import prepare

BAR_W = 150
COLORS = ["#2563eb", "#93c5fd", "#cbd5e1"]


class ResultPanel(tk.Frame):
    def __init__(self, master, title):
        super().__init__(master, bd=1, relief=tk.GROOVE, padx=8, pady=6)
        tk.Label(self, text=title, font=("Helvetica", 10, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        # 이미지 없는 Label 의 width/height 는 '글자 수' 단위라 창이 거대해짐 → 빈 84x84 이미지로 고정
        self._blank = ImageTk.PhotoImage(Image.new("L", (84, 84), 0))
        self.preview = tk.Label(self, image=self._blank, bg="black")
        self.preview.grid(row=1, column=0, rowspan=3, padx=(0, 8))
        self.big = tk.Label(self, text="-", font=("Helvetica", 30, "bold"), width=2)
        self.big.grid(row=1, column=1, rowspan=3)
        self.bars = tk.Canvas(self, width=BAR_W + 70, height=72, highlightthickness=0)
        self.bars.grid(row=1, column=2, rowspan=3)
        self._img = None

    def show(self, img28, top3):
        self._img = ImageTk.PhotoImage(img28.resize((84, 84), Image.NEAREST))
        self.preview.config(image=self._img)
        self.big.config(text=str(top3[0][0]))
        self.bars.delete("all")
        for k, (digit, p) in enumerate(top3):
            y = 6 + k * 22
            self.bars.create_text(8, y + 8, text=str(digit), font=("Helvetica", 11, "bold"))
            self.bars.create_rectangle(20, y, 20 + BAR_W, y + 16, outline="#e2e8f0")
            self.bars.create_rectangle(20, y, 20 + BAR_W * p, y + 16, fill=COLORS[k], width=0)
            self.bars.create_text(26 + BAR_W, y + 8, text=f"{p * 100:5.1f}%", anchor="w", font=("Helvetica", 9))

    def reset(self):
        self.big.config(text="-")
        self.bars.delete("all")
        self.preview.config(image=self._blank)


class App:
    def __init__(self, root):
        self.root = root
        root.title("MNIST: MLP vs CNN 비교")

        # 사용 가능한 실험 로드
        self.exps = []
        cache = {}
        for name, arch, ckpt, method in EXPERIMENTS:
            path = CKPT_DIR / ckpt
            if not path.exists():
                print(f"[skip] {name}: {path} 없음")
                continue
            if ckpt not in cache:
                cache[ckpt] = load_model(arch, path)
            self.exps.append({"name": name, "model": cache[ckpt], "method": method})
        if not self.exps:
            messagebox.showerror("오류", "checkpoints/ 에 모델이 없습니다. train.py 를 먼저 실행하세요.")
            root.destroy()
            return

        left = tk.Frame(root)
        left.pack(side=tk.LEFT, padx=10, pady=10, anchor="n")
        self.canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white", cursor="pencil")
        self.canvas.pack()
        btns = tk.Frame(left)
        btns.pack(pady=6)
        tk.Button(btns, text="지우기", width=9, command=self.clear).pack(side=tk.LEFT, padx=2)
        tk.Button(btns, text="예측", width=9, command=self.predict).pack(side=tk.LEFT, padx=2)
        tk.Button(btns, text="학습 곡선 저장", width=12, command=self.save_curves).pack(side=tk.LEFT, padx=2)

        tk.Label(left, text="비교할 실험 선택", font=("Helvetica", 10, "bold")).pack(anchor="w", pady=(8, 0))
        self.right = tk.Frame(root)
        self.right.pack(side=tk.LEFT, padx=(0, 10), pady=10, anchor="n")
        for e in self.exps:
            e["var"] = tk.BooleanVar(value=True)
            e["panel"] = ResultPanel(self.right, e["name"])
            tk.Checkbutton(left, text=e["name"], variable=e["var"], command=self.layout).pack(anchor="w")
        self.layout()

        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", lambda e: self.predict())
        root.bind("<Escape>", lambda e: self.clear())
        self.clear()

    # --- 그리기 (collect_testset.py 와 같은 방식이어야 함) ---
    def start(self, e):
        self.last = (e.x, e.y)

    def draw(self, e):
        x0, y0 = self.last
        self.canvas.create_line(x0, y0, e.x, e.y, width=LINE_WIDTH, capstyle=tk.ROUND, smooth=True)
        self.pil_draw.line([x0, y0, e.x, e.y], fill=0, width=LINE_WIDTH, joint="curve")
        r = LINE_WIDTH / 2
        self.pil_draw.ellipse([e.x - r, e.y - r, e.x + r, e.y + r], fill=0)
        self.last = (e.x, e.y)

    def clear(self):
        self.canvas.delete("all")
        self.img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pil_draw = ImageDraw.Draw(self.img)
        for e in self.exps:
            e["panel"].reset()

    def layout(self):
        visible = [e for e in self.exps if e["var"].get()]
        cols = 2 if len(visible) > 3 else 1          # 패널이 많으면 2열 배치
        for e in self.exps:
            e["panel"].grid_forget()
        for i, e in enumerate(visible):
            e["panel"].grid(row=i // cols, column=i % cols, sticky="ew", padx=3, pady=3)

    def predict(self):
        if not self.canvas.find_all():
            return
        prepped = {}
        for e in self.exps:
            if not e["var"].get():
                continue
            if e["method"] not in prepped:
                prepped[e["method"]] = prepare(self.img, e["method"])
            img28, x = prepped[e["method"]]
            with torch.no_grad():
                prob = torch.softmax(e["model"](x), 1)[0]
            top = torch.topk(prob, 3)
            e["panel"].show(img28, list(zip(top.indices.tolist(), top.values.tolist())))

    def save_curves(self):
        try:
            path = save_comparison()
        except FileNotFoundError as err:
            messagebox.showwarning("알림", str(err))
            return
        win = tk.Toplevel(self.root)
        win.title(str(path))
        im = Image.open(path)
        im.thumbnail((900, 400))
        win._img = ImageTk.PhotoImage(im)
        tk.Label(win, image=win._img).pack()
        tk.Label(win, text=f"저장됨: {path}").pack(pady=4)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
