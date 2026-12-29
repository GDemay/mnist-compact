"""Original 64-unit teacher and common feature extraction."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from scipy.ndimage import map_coordinates

N = 50_000
HERE = Path(__file__).resolve().parent

def compile_grid(work):
    library = Path(work) / "desc.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", HERE / "desc.cpp", "-o", library], check=True)
    grid = ct.CDLL(str(library)).grid
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    grid.argtypes = [p, p, i, i, i, f, f, f, i, f]
    grid.restype = None
    return grid


def features(grid, images):
    raw = np.empty((len(images), 16, 6), "f")
    grid(images.ctypes.data, raw.ctypes.data, len(images), 4, 4,
         .875, .9375, 1., 1, 3.)
    mass = raw[:, :, :4].sum((1, 2), keepdims=True)
    u = np.sqrt(np.sqrt(raw / np.maximum(mass, 1))) * 4
    # Preserve the intermediate rounding of the original descriptor.
    u[:, :, 4] *= .625
    x = np.ascontiguousarray((u.reshape(len(raw), -1) - .75) * 2)
    x[:, 4::6] = (x[:, 4::6] + 1.5) / .625 - 1.5
    return x


def augment(images, seed):
    """Apply random translation, scaling, shear and mild curvature."""
    rng = np.random.default_rng(seed)
    by, bx = np.mgrid[0:28, 0:28].astype("f") - 13.5
    result = np.empty_like(images)
    for start in range(0, len(images), 500):
        block = images[start:start + 500]
        n = len(block)

        def u(v):
            return rng.uniform(-v, v, size=(n, 1, 1)).astype("f")

        xx = 13.5 + u(.6) + (1 + u(.07))*bx + u(.15)*by + u(.4)*(by/8)**2
        yy = 13.5 + u(.6) + (1 + u(.07))*by + u(.15)*bx + u(.4)*(bx/8)**2
        xx = np.clip(xx, 1, 26)
        yy = np.clip(yy, 1, 26) + np.arange(n, dtype="f")[:, None, None] * 28
        result[start:start+n] = map_coordinates(block.reshape(-1, 28), [yy, xx],
                                                order=1, mode="nearest")
    return result


def quant(matrix, bits):
    if not bits:
        return matrix
    high = (1 << bits) - 1
    gain = {2: 2, 4: 3.55}[bits]
    scale = np.maximum(np.mean(abs(matrix), axis=0), 1e-8) * gain / high
    codes = np.rint((matrix / scale + high) * .5)
    return np.clip(codes * 2 - high, -high, high) * scale


def train(pool, labels, width, seed, drop, stop):
    rng = np.random.default_rng(seed)

    def rand(i, j):
        return (rng.normal(size=(i, j)) / np.sqrt(i)).astype("f")

    w = rand(pool.shape[1], width)
    u = rand(width, 10)
    g = np.ones(width, "f")
    b = np.zeros(width, "f")
    d = np.zeros(10, "f")
    params = [w, u, g, b, d]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    steps = 0

    for epoch in range(1, stop + 1):
        order = rng.permutation(N)
        eta = .007 * (.04 + .96 * np.cos(np.pi * .5 * (epoch - 1) / 84)**2)
        use_quant = epoch > 84 * .4
        for start in range(0, N, 256):
            idx = order[start:start + 256]
            n = len(idx)
            x = pool[idx + N * rng.integers(8, size=n)]
            y = labels[idx]
            # Forward pass uses quantized weights from epoch 34. Gradients
            # update the floating-point weights throughout training.
            W = quant(w, 2 if use_quant else 0)
            U = quant(u, 4 if use_quant else 0)
            a = x @ W
            centered = a - a.mean(axis=0)
            inv = 1 / np.sqrt((centered * centered).mean(axis=0) + 1e-5)
            z = centered * inv
            h = z * g + b
            keep = rng.random(h.shape, dtype="f") > drop
            mask = keep * (h > 0) * np.float32(1 / (1 - drop))
            h *= mask
            logits = h @ U + d
            delta = np.exp(logits - logits.max(axis=1, keepdims=True))
            delta /= delta.sum(axis=1, keepdims=True)
            delta[np.arange(n), y] -= 1
            delta /= n
            dh = (delta @ U.T) * mask
            db = dh.sum(axis=0)
            dg = (z * dh).sum(axis=0)
            da = (dh - (db + z * dg) / n) * (inv * g)
            grads = [x.T @ da, h.T @ delta, dg, db, delta.sum(axis=0)]
            steps += 1
            rate = np.float32(eta * np.sqrt(1 - .999**steps) / (1 - .9**steps))
            for j, (p, grad) in enumerate(zip(params, grads)):
                m[j] *= .9
                m[j] += .1 * grad
                v[j] *= .999
                v[j] += .001 * (grad * grad)
                p -= rate * m[j] / (np.sqrt(v[j]) + 1e-8)
                if j < 2:
                    p *= 1 - eta * .03
    # Fold batch normalization into a gain and offset per hidden unit.
    W, U = quant(w, 2), quant(u, 4)
    h = pool[:N] @ W
    scale = g / np.sqrt(h.var(axis=0) + 1e-5)
    offset = b - h.mean(axis=0) * scale
    return W, U, offset, scale, d


