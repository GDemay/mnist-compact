"""Fit the selected two-bit / four-bit classifiers from MNIST training images."""
import teacher
from teacher import N, np, compile_grid, features, augment, Path, argparse, TemporaryDirectory


def quant(matrix, bits, gain2):
    if not bits:
        return matrix
    high = (1 << bits) - 1
    gain = {2: gain2, 4: 3.55}[bits]
    scale = np.maximum(np.mean(abs(matrix), axis=0), 1e-8) * gain / high
    codes = np.rint((matrix / scale + high) * .5)
    return np.clip(codes * 2 - high, -high, high) * scale


def train(pool, labels, width, seed, drop, stop, penalty, peak, batch, target, soft, gain2, checkpoint):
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

    initial_drop = drop
    for epoch in range(1, checkpoint + 1):
        frac = (epoch - 1) / stop
        drop = initial_drop * min(1., .35 + max(0., 2.8 - 3.1 * frac))
        order = rng.permutation(N)
        eta = peak * (.018 + .982 * np.cos(np.pi * .5 * frac)**2)
        use_quant = frac > .33
        for start in range(0, N, batch):
            idx = order[start:start + batch]
            n = len(idx)
            slots = idx + N * rng.integers(len(pool) // N, size=n)
            x = pool[slots]
            y = labels[idx]
            # Quantize the forward pass after a third of the schedule. Gradients
            # update the floating-point weights throughout training.
            W = quant(w, 2 if use_quant else 0, gain2)
            U = quant(u, 4 if use_quant else 0, gain2)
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
            if soft:
                temp = 2.
                probabilities = np.exp((logits - logits.max(axis=1, keepdims=True))/temp)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                delta += soft * temp * (probabilities - target[slots])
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
            # Progressively pull the floating-point weights toward the integer grid.
            if use_quant and penalty:
                w -= np.float32((frac - .33)**2 * penalty) * (w - W)
                u -= np.float32((frac - .33)**2 * penalty) * (u - U)
    # Fold batch normalization into a gain and offset per hidden unit.
    W, U = quant(w, 2, gain2), quant(u, 4, gain2)
    h = pool[:N] @ W
    scale = g / np.sqrt(h.var(axis=0) + 1e-5)
    offset = b - h.mean(axis=0) * scale
    return W, U, offset, scale, d


def decode(matrix, bits):
    scale = np.min(abs(matrix), axis=0)
    high = (1 << bits) - 1
    # A matrix column can lack the lowest magnitude, so recover the
    # smallest odd multiplier giving an exactly representable column.
    for j in range(len(scale)):
        for mul in range(1, high + 1, 2):
            values = matrix[:, j] / (scale[j] / mul)
            rounded = np.rint(values)
            if np.all(np.abs(values - rounded) < 1e-4) and np.all(rounded % 2 == 1):
                scale[j] /= mul
                break
    q = np.rint(matrix / scale).astype("i")
    assert np.max(abs(q)) <= high and np.all(q % 2 == 1)
    assert np.max(abs(q * scale - matrix)) < 1e-5
    return q, scale


def packed_layer(q, a, b, bits):
    high = (1 << bits) - 1
    row_size = (q.shape[0] * bits + 7) // 8
    blob = bytearray()
    for neuron, column in enumerate(q.T):
        word = 0
        for i, val in enumerate(column):
            word |= ((int(val) + high) // 2) << (bits * i)
        blob.extend(word.to_bytes(row_size, byteorder="little"))
        blob.extend(np.array([a[neuron], b[neuron]], "<f2").tobytes())
    return blob


def pack(W, U, offset, scale, d):
    w, s = decode(W, 2)
    u, c = decode(U, 4)
    # Training uses x = 8 * f - 1.5. Inference uses f directly.
    a = 8 * s * scale
    b = offset - 1.5 * W.sum(0) * scale
    return packed_layer(w, a, b, 2) + packed_layer(u, c, d, 4)




# Dropout, integer attraction, batch size, schedule length, peak rate, hidden
# quantizer multiplier and distillation weight. Add 0.06 dropout above width 32.
CONFIG = [
    (.12, .02,  512, 116, .010, 2.1, 0.),
    (.12, .006, 512, 120, .010, 2., .18),
    (.10, .003, 256,  98, .006, 2.2, 0.),
    (.12, .003, 256, 112, .007, 2., .08),
    (.16, .045, 512, 150, .010, 2.3, .04),
    (.12, .007, 512, 160, .009, 2., .06),
    (.10, .004, 256, 120, .008, 2.1, .12),
    (.08, .007, 256, 126, .007, 2.2, .06),
]
# Width maps to configuration index and validation-selected epoch.
RUNS = {18: (2, 88), 20: (15, 84), 22: (3, 88), 24: (2, 84), 56: (7, 96), 60: (7, 80), 62: (2, 72)}


def targets(pool, labels):
    # Recreate the previous 64-unit network using only the training subset.
    base = np.concatenate([pool[:N]] * 2 + [pool[4*N:10*N]])
    W, U, bias, scale, d = teacher.train(base, labels, 64, 78, .17, 81)
    scores = np.maximum((pool @ W) * scale + bias, 0) @ U + d
    p = np.exp((scores - scores.max(axis=1, keepdims=True)) / 2)
    return p / p.sum(axis=1, keepdims=True)


def fit(pool, labels, width, target):
    index, epoch = RUNS[width]
    drop, penalty, batch, duration, peak, gain, soft = CONFIG[index % len(CONFIG)]
    if width > 32:
        drop += .06
    return train(pool, labels, width, 87*index + 51, drop, duration, penalty,
                 peak, batch, target, soft, gain, epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist", type=Path)
    parser.add_argument("--width", type=int, choices=RUNS, default=None)
    parser.add_argument("--out", type=Path, default=Path("refit"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.mnist, allow_pickle=False) as ds:
        images = np.ascontiguousarray(ds["x_train"], "B")
        y = np.ascontiguousarray(ds["y_train"], "B")
    if images.shape != (60000, 28, 28) or y.shape != (60000,):
        raise ValueError("Expected standard MNIST training images and labels")
    with TemporaryDirectory() as work:
        grid = compile_grid(work)
        x = features(grid, images)
        pool = np.concatenate([x[:N]] * 4 + [
            features(grid, augment(images[:N], seed)) for seed in range(10, 22)
        ])
    target = None
    for width, (index, _) in RUNS.items():
        if args.width is not None and args.width != width:
            continue
        if CONFIG[index % len(CONFIG)][-1] and target is None:
            target = targets(pool, y)
        model = fit(pool, y, width, target)
        blob = pack(*model)
        path = args.out / f"q{width}2.bin"
        path.write_bytes(blob)
        W, U, offset, scale, d = model
        score = np.maximum((x[N:] @ W) * scale + offset, 0) @ U + d
        valid = (score.argmax(1) == y[N:]).mean()
        print(f"{path} {len(blob)} bytes, validation before FP16 rounding {valid:.2%}",
              flush=True)


if __name__ == "__main__":
    main()
