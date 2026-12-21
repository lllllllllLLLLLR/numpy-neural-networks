# Neural Networks and Gradient Checks in NumPy

Follow the transition from array operations to trainable neural networks. The experiments cover convolutional image classifiers and variational autoencoders, connecting prediction with image generation.

[Trace the convolution implementation](convolution.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Mar – Apr 2026 source files · GitHub, Oct 2026

![Gradient validation → Choose direction → Perturb weights → Estimate slope → Check derivative](docs/figures/method.svg)

## What to check

A classifier can learn even with a faulty gradient. Check each derivative against a reference under different strides and padding before interpreting held-out accuracy.

Run `python -m unittest -v test_convolution` with NumPy and PyTorch. The checks run on CPU.

## Check gradients and train on digits

[The two-layer NumPy classifier](lab3_mnist.ipynb) checks the directional derivative of each weight matrix and bias vector before training. On the seed-42 stratified split of scikit-learn digits, it classified **347 of 360** held-out images correctly (96.39%) after 20 epochs. The training set contains 1,437 images. Run all cells with NumPy and scikit-learn installed.

For a separate MNIST run, set `MNIST_NPZ` before starting Jupyter. Supply `x_train`, `x_test` (28 × 28 uint8 pixels) and `y_train`, `y_test` (integer class IDs). The score above covers only the bundled 8 × 8 dataset.

## Verify convolution on CPU

[Convolution from pixels to gradients](lab6_cnn.ipynb) starts with a direct loop, switches to a vectorized [NumPy implementation](convolution.py) and checks gradients for the input, filters and bias against PyTorch. The test covers four stride and padding combinations with multichannel rectangular kernels.

```bash
python -m pip install numpy matplotlib scikit-learn torch
python -m unittest -v test_convolution
```

Open the notebook in a Jupyter kernel using the same environment. No separate image download or model checkpoint is required. The CPU run used the **scikit-learn digits** sample, 1,437 training images and 360 held-out images. After 12 epochs the classifier got **345/360 correct (95.83%)** with PyTorch 2.9.1 and scikit-learn 1.3.2. This is a new single-split experiment on 8 × 8 images. It must not be reported as MNIST performance.

## What’s inside

- **NumPy-first fundamentals**: linear classification, gradient descent and backpropagation implemented by hand before touching a deep learning framework.
- **Digit recognition** with a two-layer network and optional MNIST input.
- **CNN + PyTorch**: convolutional networks and the PyTorch `nn` / `optim` workflow on the same task.
- **VAE**: training a variational autoencoder and visualising generated samples.
- `dataset_loader.py` — shared MNIST loader used across the later labs.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

> The original labs shipped `mnist.pkl.gz` alongside the notebooks. It is not committed here (binary dataset); download / place it next to `dataset_loader.py` if a lab needs it.

## Layout

| File | Topic |
|------|-------|
| `lab1_numpy.ipynb` | NumPy reminder, vectorised operations, basic plots |
| `lab2_linear_classification.ipynb` | Linear classification with a softmax / logistic model, gradient descent by hand |
| `lab3_mnist.ipynb` | NumPy classifier with optional MNIST input |
| `lab4_backprop_intro.ipynb` | Backpropagation on a small computational graph (graphviz visualisation) |
| `lab5_backprop_vectors.ipynb` | Vectorised backpropagation through a fully-connected layer |
| `lab6_cnn.ipynb` | Convolutional neural network from scratch (NumPy) |
| `lab6_pytorch.ipynb` | CNN training with PyTorch `nn` |
| `lab7_vae.ipynb` | Variational autoencoder in PyTorch, with generated sample grids |
| `dataset_loader.py` | Legacy MNIST loader |
