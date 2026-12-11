"""Browse sample Craftax frames and ask InternVL3 about the selected frame."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

SAMPLE_IMAGES = Path(__file__).resolve().parent / "sample_images"
FRAME_GUIDE = SAMPLE_IMAGES.with_name("frame.md")


class GameplayWindow:
    def __init__(self, root):
        self.root = root
        self.frames = sorted(SAMPLE_IMAGES.glob("frame-*.png"))
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.model = None
        self.preview_image = None
        self.current = 0

        root.title("Craftax Frame Q&A")
        root.minsize(600, 650)
        panel = ttk.Frame(root, padding=20)
        panel.pack(fill="both", expand=True)
        self.preview = ttk.Label(panel, anchor="center")
        self.preview.pack(fill="x")
        self.frame_label = ttk.Label(panel)
        self.frame_label.pack(anchor="w", pady=(8, 0))
        ttk.Scale(
            panel, from_=0, to=len(self.frames) - 1, command=self.show_frame
        ).pack(fill="x", pady=(0, 12))

        ttk.Label(panel, text="Question").pack(anchor="w")
        self.question = ttk.Entry(panel)
        self.question.pack(fill="x", pady=(4, 8))
        self.question.bind("<Return>", self.submit)
        self.ask = ttk.Button(panel, text="Ask", command=self.submit)
        self.ask.pack(anchor="w")
        self.status = ttk.Label(panel)
        self.status.pack(anchor="w", pady=(8, 4))
        self.answer = tk.Text(panel, height=5, wrap="word", state="disabled")
        self.answer.pack(fill="both", expand=True)
        self.show_frame(0)
        self.question.focus_set()

    def show_frame(self, value):
        self.current = round(float(value))
        with Image.open(self.frames[self.current]) as image:
            preview = image.resize((432, 432), Image.Resampling.NEAREST)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview.configure(image=self.preview_image)
        self.frame_label.configure(
            text=f"Sample {self.current + 1} / {len(self.frames)}"
        )

    def infer(self, path, question):
        from run import MODEL_DIR, ask_image, load

        if self.model is None:
            self.model = load(MODEL_DIR, trust_remote_code=False)
        with Image.open(path) as image:
            return ask_image(
                *self.model,
                image.convert("RGB"),
                question,
                context=FRAME_GUIDE.read_text(encoding="utf-8"),
            )

    def submit(self, event=None):
        question = self.question.get().strip()
        if not question or self.ask.instate(["disabled"]):
            return
        frame = self.current + 1
        self.ask.state(["disabled"])
        self.set_answer("")
        self.status.configure(text=f"Analyzing sample {frame}…")
        future = self.worker.submit(self.infer, self.frames[self.current], question)
        self.root.after(100, self.poll_answer, future, frame)

    def poll_answer(self, future, frame):
        if not future.done():
            self.root.after(100, self.poll_answer, future, frame)
            return
        try:
            self.set_answer(future.result())
            self.status.configure(text=f"Answer for sample {frame}")
        except Exception as error:
            self.set_answer(str(error))
            self.status.configure(text="Inference failed")
        self.ask.state(["!disabled"])

    def set_answer(self, text):
        self.answer.configure(state="normal")
        self.answer.delete("1.0", "end")
        self.answer.insert("1.0", text)
        self.answer.configure(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    window = GameplayWindow(root)
    root.mainloop()
    window.worker.shutdown(wait=False)
