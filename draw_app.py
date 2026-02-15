import torch
import torch.nn as nn
import torch.nn.functional as F
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np

# ----- MODEL -----
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 1, 28, 28)

        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

model = CNN()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

# ----- SETTINGS -----
canvas_size = 280
image_size = 28

# ----- TKINTER -----
root = tk.Tk()
root.title("Draw a digit")

canvas = tk.Canvas(root, width=canvas_size, height=canvas_size, bg="black")
canvas.pack()

result_label = tk.Label(root, text="Draw a digit", font=("Arial", 16))
result_label.pack()

# ----- IMAGE STATE (IMPORTANT FIX) -----
def reset_image():
    global image, draw
    image = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(image)

reset_image()

# ----- DRAW -----
def draw_lines(event):
    x, y = event.x, event.y
    r = 8

    canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
    draw.ellipse([x-r, y-r, x+r, y+r], fill=255)

canvas.bind("<B1-Motion>", draw_lines)

# ----- CLEAR -----
def clear():
    canvas.delete("all")
    reset_image()
    result_label.config(text="Draw a digit")

# ----- PREDICT -----
def predict():
    img = image.copy().convert("L")

    img = img.resize((28, 28))

    arr = np.array(img, dtype=np.float32)

    # invert (MNIST style)
    arr = 255 - arr

    # normalize
    arr = arr / 255.0

    # centering (your version is fine)
    coords = np.column_stack(np.where(arr > 0.1))

    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        arr = arr[y_min:y_max+1, x_min:x_max+1]

        h, w = arr.shape
        pad_y = (28 - h) // 2
        pad_x = (28 - w) // 2

        arr = np.pad(
            arr,
            ((pad_y, 28 - h - pad_y),
             (pad_x, 28 - w - pad_x)),
            mode="constant"
        )

    # 🔥 CRITICAL FIX: add channel dimension
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        _, pred = torch.max(output, 1)

    result_label.config(text=f"Prediction: {pred.item()}")    

# ----- BUTTONS -----
btn_predict = tk.Button(root, text="Predict", command=predict)
btn_predict.pack()

btn_clear = tk.Button(root, text="Clear", command=clear)
btn_clear.pack()

# ----- RUN -----
root.mainloop()