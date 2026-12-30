# Handwritten Digit Recognition (CNN)

A convolutional neural network built with TensorFlow/Keras that recognizes handwritten digits (0–9) from images, trained on the MNIST dataset.

This is a course exercise: the code comes from **CS50's Introduction to Artificial Intelligence with Python** (Harvard, 2020), Lecture 5. See [Credit](#credit).

## What it does

- Loads the MNIST dataset: 60,000 training images and 10,000 test images of handwritten digits, each 28x28 pixels, grayscale
- Normalizes pixel values to a 0–1 range
- Converts labels into one-hot encoded vectors (e.g. digit `3` becomes `[0,0,0,1,0,0,0,0,0,0]`)
- Builds a convolutional neural network:
  - Convolutional layer: 32 filters, 3x3 kernel, ReLU activation
  - Max-pooling layer: 2x2 pool size
  - Flatten layer
  - Dense hidden layer: 128 units, ReLU activation, with 50% dropout
  - Output layer: 10 units (one per digit), softmax activation
- Trains for 10 epochs using the Adam optimizer and categorical cross-entropy loss
- Evaluates final accuracy on the test set
- Optionally saves the trained model to a file

## Result

Accuracy on the 10,000 test images was **98.8%** in each of 3 runs (98.79% to 98.84%, TensorFlow 2.22). One run takes about 5 minutes on a laptop CPU.

## How to run it

```bash
pip install -r requirements.txt
python handwriting.py
```

To save the trained model to a file, pass a filename as an argument:

```bash
python handwriting.py model.keras
```

## Files

| File | Description |
|---|---|
| `handwriting.py` | Main script: loads MNIST data, builds and trains the CNN, evaluates it |
| `requirements.txt` | Python dependencies (tensorflow) |

## What I learned

This project demonstrates convolutional neural networks (CNNs) for image classification:
- How convolutional layers scan an image with learned filters to detect visual patterns (edges, curves, shapes)
- How pooling layers reduce dimensionality while keeping important features
- How dropout helps prevent overfitting by randomly deactivating neurons during training
- How softmax output turns raw scores into a probability distribution across multiple classes

## Credit

`handwriting.py` is the lecture example [`digits/handwriting.py`](https://cdn.cs50.net/ai/2020/spring/lectures/5/src5/digits/handwriting.py) by CS50 AI (Brian Yu and David J. Malan, Harvard). The only change is that the input shape is declared in its own `Input` layer, as current Keras versions recommend.

CS50 AI material is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which also applies to this code. The dataset is [MNIST](https://en.wikipedia.org/wiki/MNIST_database).
