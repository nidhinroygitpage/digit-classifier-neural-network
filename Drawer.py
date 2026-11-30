import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np


class DrawMatrixApp:
    def __init__(self, scale=10):
        #Display size(28 * 10 = 280x280 pixels)
        self.grid_size = 28
        self.scale = scale
        self.canvas_size = self.grid_size * self.scale

        #GUI window
        self.root = tk.Tk()
        self.root.title("28x28 Drawer")

        self.canvas = tk.Canvas(self.root,width=self.canvas_size,height=self.canvas_size,bg="black",)
        self.canvas.pack()
        self.image = Image.new("L", (28, 28), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        # Controls
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill="x")

        tk.Button(btn_frame, text="Get Matrix", command=self.get_matrix).pack(side="left", expand=True, fill="x")
        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side="left", expand=True, fill="x")
        self.matrix = None

    def paint(self, event):
        # Mapping canvas coordinates back to 28x28 grid coordinates
        x, y = event.x // self.scale, event.y // self.scale
        self.draw.rectangle([x, y, x + 1, y + 1], fill=255)

        # Rendering on the scaled screen canvas
        cx1, cy1 = x * self.scale, y * self.scale
        cx2, cy2 = (x + 2) * self.scale, (y + 2) * self.scale
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2, fill="white", outline="white")

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (28, 28), 0)
        self.draw = ImageDraw.Draw(self.image)

    def get_matrix(self):
        self.matrix = np.array(self.image)
        return self.matrix

    def run(self):
        self.root.mainloop()

    def load_matrix(self, matrix):
        """Loads a 28x28 2D numpy array or list into the canvas and PIL image."""
        self.clear()
        self.matrix = np.array(matrix, dtype=np.uint8)

        # 1. Updating the PIL Image memory
        self.image = Image.fromarray(self.matrix, mode="L")
        self.draw = ImageDraw.Draw(self.image)

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                val = self.matrix[y, x]
                if val > 0:
                    cx1, cy1 = x * self.scale, y * self.scale
                    cx2, cy2 = (x + 1) * self.scale, (y + 1) * self.scale
                    # Grayscale mapping - Converting 0-255 pixel value to hex color string
                    color = f"#{val:02x}{val:02x}{val:02x}"
                    self.canvas.create_rectangle(cx1, cy1, cx2, cy2, fill=color, outline=color)


if __name__ == "__main__":
    app = DrawMatrixApp()
    app.run()