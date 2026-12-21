import time
import tkinter as tk

import numpy as np
from library import OUT, PARENTS
from retrieval import Bank, frame, heading

MODES = (
    "Live retrieval",
    "Retrieval replay",
    "Mamba arms",
    "Transformer arms",
    "Mamba alone",
    "Transformer alone",
)
ACCENT = "#73edd1"
INK = "#e6f0fa"
MUTED = "#9aaec3"
BG = "#101923"


class Player:
    def __init__(self):
        self.bank = Bank()
        with np.load(OUT / "motions.npz") as data:
            self.samples = [data[k] for k in ("retrieval", "mamba", "transformer")]
        for m in ("mamba", "transformer"):
            raw = np.load(OUT.parent / "A48" / (m + "-constant.npy"))
            self.samples.append(
                raw.reshape(4, 2, 8, 112, 22, 3).transpose(0, 2, 1, 3, 4, 5).reshape(64, 112, 22, 3)
            )
        self.case = 0
        self.mode = 0
        self.walk = True
        self.paused = False
        self.reset()

    def reset(self):
        self.past = self.samples[0][self.case * 2, :32].copy()
        self.orientation = frame(heading(self.past)[-1])
        self.origin = self.past[-1, 0].copy()
        self.request(self.walk)

    def request(self, walk):
        self.walk = walk
        if self.mode == 0:
            seq, self.donor, _ = self.bank.run(self.past, walk)
            self.frames = seq[32:]
        else:
            self.frames = self.samples[self.mode - 1][self.case * 2 + int(walk)]
        self.index = 0

    def advance(self):
        if self.paused:
            return
        if self.index >= len(self.frames):
            self.request(self.walk)
        self.past = np.concatenate((self.past[1:], self.frames[self.index : self.index + 1]))
        self.index += 1


class Viewer:
    def __init__(self, root):
        self.root = root
        self.player = Player()
        root.title("A49   /   Motion retrieval lab")
        root.geometry("1000x700")
        root.minsize(800, 600)
        root.configure(bg=BG)
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        tray = tk.Frame(root, bg=BG)
        tray.pack(pady=(4, 22))
        self.buttons = {}
        actions = (
            ("Walk", "w"),
            ("Stop", "s"),
            ("Pause", "space"),
            ("Mode", "m"),
            ("Next case", "n"),
            ("Reset", "r"),
        )
        for label, key in actions:
            button = tk.Button(
                tray,
                text=label,
                command=lambda k=key: self.key(k),
                relief="flat",
                bd=0,
                bg="#23364a",
                fg=INK,
                activebackground=ACCENT,
                activeforeground=BG,
                width=12,
                pady=9,
                font=("Segoe UI", 10, "bold"),
                takefocus=False,
            )
            button.pack(side="left", padx=4)
            self.buttons[key] = button
        root.bind("<KeyPress>", lambda event: self.key(event.keysym.lower()))
        self.next = time.perf_counter() + 0.05
        self.render()

    def key(self, key):
        p = self.player
        if key in ("w", "s"):
            p.request(key == "w")
            p.paused = False
        elif key == "space":
            p.paused = not p.paused
        elif key in ("m", "n", "r"):
            p.mode = (p.mode + int(key == "m")) % len(MODES)
            p.case = (p.case + int(key == "n")) % 32
            p.reset()
        self.render()

    def render(self):
        p, c = self.player, self.canvas
        c.delete("all")
        width, height = c.winfo_width(), c.winfo_height()
        if width < 100:
            return
        joints = (p.past[-1] - p.origin) @ p.orientation
        joints[:, 1] = p.past[-1, :, 1]
        scale = (height - 210) / 2.3

        def point(x, y, z):
            a = x - joints[0, 0]
            b = z - joints[0, 2]
            return width * 0.5 + scale * (0.48 * a + 0.877 * b), height - 106 - scale * (
                y + 0.17 * a - 0.093 * b
            )

        def label(x, y, text, color, size):
            c.create_text(x, y, text=text, fill=color, anchor="nw", font=("Segoe UI", size, "bold"))

        label(28, 18, "A49    /    SIDE EXPERIMENT", ACCENT, 10)
        label(28, 40, MODES[p.mode], INK, 20)
        label(width - 180, 24, f"Case  {p.case + 1:02d} / 32", MUTED, 12)
        for k in range(-10, 11):
            a = k * 0.5 + np.floor(joints[0, 0] * 2) / 2
            b = k * 0.5 + np.floor(joints[0, 2] * 2) / 2
            c.create_line(*point(a, 0, b - 10), *point(a, 0, b + 10), fill="#223243")
            c.create_line(*point(a - 10, 0, b), *point(a + 10, 0, b), fill="#223243")
        points = [point(*j) for j in joints]
        for i, parent in enumerate(PARENTS, 1):
            color = ACCENT if i in (1, 4, 7, 10, 13, 16, 18, 20) else "#85afff"
            if i >= 18 and p.mode in (2, 3):
                color = "#ffc674"
            c.create_line(
                *points[parent],
                *points[i],
                fill=color,
                width=max(5, int(scale * 0.041)),
                capstyle="round",
            )
        for i, (x, y) in enumerate(points):
            r = scale * (0.088 if i == 15 else 0.024)
            c.create_oval(x - r, y - r, x + r, y + r, fill=INK, outline="")
        speed = np.linalg.norm(np.diff(p.past[-6:, 0][:, [0, 2]], axis=0), axis=1).mean() * 20
        label(28, 82, f"Root speed   {speed:.2f} m/s", MUTED, 11)
        desc = (
            ("Live   /   training clip " + p.donor["clip"])
            if p.mode == 0
            else "Recorded comparison   /   1.6 s history + 4 s response"
        )
        label(28, height - 60, desc, INK, 11)
        label(
            28,
            height - 33,
            "W  walk     S  stop     Space  pause     M  switch mode     N  next history     R  restart",
            MUTED,
            10,
        )
        c.create_rectangle(
            0, height - 3, width * p.index / len(p.frames), height, fill=ACCENT, outline=""
        )
        for key in ("w", "s"):
            on = p.walk == (key == "w")
            self.buttons[key].configure(bg=ACCENT if on else "#23364a", fg=BG if on else INK)
        self.buttons["space"].configure(text="Resume" if p.paused else "Pause")

    def tick(self):
        now = time.perf_counter()
        if now >= self.next:
            self.player.advance()
            self.render()
            self.next = max(self.next + 0.05, now + 0.005)
        self.root.after(max(1, int((self.next - time.perf_counter()) * 1000)), self.tick)


def main():
    root = tk.Tk()
    viewer = Viewer(root)
    viewer.tick()
    root.mainloop()


if __name__ == "__main__":
    main()
