# MNIST Digit Classifier (CNN + Drawing UI)

This project is a lightweight Convolutional Neural Network (CNN) built with PyTorch to classify handwritten digits (0–9) using the MNIST dataset. It also includes a simple drawing interface built with Tkinter where users can draw digits and get real-time predictions.

---

## Model Overview

The model is a simple CNN designed for image classification:

- 2 convolutional layers
- Max pooling for feature reduction
- Fully connected layers for classification

It takes 28×28 grayscale images as input and outputs a probability distribution over 10 digit classes (0–9).

---

## Dataset

The model is trained on the **MNIST dataset**, which contains:

- 60,000 training images
- 10,000 test images
- Handwritten digits (0–9)
- 28×28 grayscale images

The dataset is automatically downloaded via `torchvision.datasets`.

---

## Performance

- Test Accuracy: ~98%
- Loss decreases steadily during training
- Works well on clean MNIST-like inputs

However, performance is slightly lower on real user-drawn inputs due to variations in handwriting style, stroke thickness, and centering.

---

## Drawing UI

The project includes a simple Tkinter-based UI:

- Draw digits using mouse input
- Click "Predict" to classify the digit
- Click "Clear" to reset canvas

The input image is preprocessed and resized to match MNIST format before prediction.

---

## Limitations

- Not 100% accurate on real-world drawings (98.472)
- Sensitive to digit positioning and stroke style
- Some digits may be misclassified depending on drawing quality

This is expected due to the model being trained primarily on clean MNIST data.

---

## Tech Stack

- Python
- PyTorch
- torchvision
- NumPy
- Tkinter
- Matplotlib

---

