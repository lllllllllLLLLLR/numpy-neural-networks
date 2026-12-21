"""NumPy 2-D cross-correlation in NCHW layout, matching torch.conv2d."""
import numpy as np


def _prepare(x, weights, stride, padding):
    x, weights = np.asarray(x, dtype=float), np.asarray(weights, dtype=float)
    if x.ndim != 4 or weights.ndim != 4 or x.shape[1] != weights.shape[1]:
        raise ValueError("Expected NCHW inputs and OIHW filters with matching channels")
    if type(stride) is not int or type(padding) is not int or stride < 1 or padding < 0:
        raise ValueError("Use positive integer stride and nonnegative integer padding")
    kh, kw = weights.shape[2:]
    if min(kh, kw) < 1 or kh > x.shape[2]+2*padding or kw > x.shape[3]+2*padding:
        raise ValueError("Kernel does not fit the padded input")
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(2, 3))
    return padded, weights, windows[:, :, ::stride, ::stride]


def forward(x, weights, bias, stride=1, padding=0):
    _, weights, windows = _prepare(x, weights, stride, padding)
    bias = np.asarray(bias)
    if bias.shape != (weights.shape[0],):
        raise ValueError("Expected one bias per output channel")
    return np.einsum("ncijuv,ocuv->noij", windows, weights) + bias[None, :, None, None]


def backward(x, weights, upstream, stride=1, padding=0):
    padded, weights, windows = _prepare(x, weights, stride, padding)
    upstream = np.asarray(upstream, dtype=float)
    n, _, h, w, kh, kw = windows.shape
    if upstream.shape != (n, weights.shape[0], h, w):
        raise ValueError("Gradient shape does not match output")
    dw = np.einsum("noij,ncijuv->ocuv", upstream, windows)
    db = upstream.sum(axis=(0, 2, 3))
    dx = np.zeros_like(padded)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i+h*stride:stride, j:j+w*stride:stride] += np.einsum(
                "noij,oc->ncij", upstream, weights[:, :, i, j])
    if padding:
        dx = dx[:, :, padding:-padding, padding:-padding]
    return dx, dw, db
