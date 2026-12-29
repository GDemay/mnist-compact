"""Check Linux x86-64 digit classifiers against the same MNIST files."""
import argparse
import array
import fcntl
import gzip
import hashlib
from pathlib import Path
import re
import shutil
import statistics
import subprocess as sp
import tempfile
import termios
import time
from urllib.request import urlopen
import numpy as np

HERE = Path(__file__).resolve().parent
QURL = 'https://raw.githubusercontent.com/facebookresearch/qmnist/master/'
DATA = {
    'mnist.npz': ('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',
                  '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'),
    'qmnist-test-images-idx3-ubyte.gz': (QURL + 'qmnist-test-images-idx3-ubyte.gz',
                  '43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375'),
    'qmnist-test-labels-idx2-int.gz': (QURL + 'qmnist-test-labels-idx2-int.gz',
                  '9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06'),
}


def get(folder, name):
    url, digest = DATA[name]
    path = folder / name
    if not path.exists():
        with urlopen(url, timeout=90) as r:
            buf = r.read()
        if hashlib.sha256(buf).hexdigest() != digest:
            raise ValueError(f'Bad download for {name}')
        path.write_bytes(buf)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Bad checksum for {name}')
    return path


def run(exe, images):
    out = sp.check_output([exe], input=images, timeout=90)
    digits = np.frombuffer(out[::2], dtype='u1') - ord('0')
    assert out[1::2] == b'\n' * (len(images)//784)
    assert len(digits) == len(images)//784 and np.all(digits <= 9)
    return digits


def streams(exe, images, expected):
    assert sp.run([exe], input=b'', capture_output=True, timeout=5).returncode == 0
    for n in (1, 783, 784+37):
        res = sp.run([exe], input=images[:n], capture_output=True, timeout=5)
        assert res.returncode > 0 and res.stdout == expected[:2*(n//784)], n
    # Force separate reads by waiting for the kernel pipe to empty after each write.
    with sp.Popen([exe], stdin=sp.PIPE, stdout=sp.PIPE) as p:
        try:
            pos = 0
            remaining = array.array('i', [0])
            for end in (1, 122, 783, 800, 1568):
                p.stdin.write(images[pos:end])
                p.stdin.flush()
                pos = end
                until = time.monotonic() + 3
                while True:
                    fcntl.ioctl(p.stdin, termios.FIONREAD, remaining)
                    if remaining[0] == 0:
                        break
                    if p.poll() is not None or time.monotonic() > until:
                        raise RuntimeError('Partial read did not complete')
                    time.sleep(.001)
            out, _ = p.communicate(timeout=5)
            assert p.returncode == 0 and out == expected
        finally:
            if p.poll() is None:
                p.kill()
    print('Passed empty input, truncated input and fragmented pipe tests')


def controls(src, name, model, images, labels, expected, binary):
    # Split the packed selectors or output neurons into equal rows, LSB first.
    prefix = b""
    width = re.search(r"WIDTH, *(\d+)", (src / "settings.inc").read_text())
    if width:
        # Keep all hidden units. Every output row ends in a gain and a bias.
        hidden = int(width.group(1))
        split = hidden * (16 if 'BITS, 1' in (src / 'settings.inc').read_text() else 28)
        prefix, model = model[:split], model[split:]
        assert len(model)==10*(hidden//2+4)
    bits, extra = divmod(len(model)*8, 10)
    assert not extra
    packed = int.from_bytes(model, 'little')
    rows = [(packed >> (d*bits)) & ((1 << bits)-1) for d in range(10)]
    swapped = rows.copy()
    swapped[2], swapped[7] = swapped[7], swapped[2]
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for f in src.iterdir():
            if f.suffix in ('.S', '.s', '.asm', '.ld', '.lds', '.sh', '.py', '.c', '.h', '.inc'):
                shutil.copyfile(f, work / f.name)
        def rebuild(templates):
            n = sum(row << (d*bits) for d, row in enumerate(templates))
            data = prefix + n.to_bytes(len(model), 'little')
            (work / 'model.bin').write_bytes(data)
            sp.run(['sh', 'build.sh'], cwd=work, check=True, stdout=sp.DEVNULL, timeout=30)
            return data, (work / name).read_bytes(), run(work / name, images)
        orig, ref, pred = rebuild(rows)
        assert orig == prefix+model and ref.count(orig) == 1 and np.array_equal(pred, expected)
        print('Rebuild matches supplied executable:', ref == binary)
        alt, code, pred = rebuild(swapped)
        assert code == ref.replace(orig, alt)
        target = np.where(expected == 2, 7, np.where(expected == 7, 2, expected))
        assert np.array_equal(pred, target)
        print(f'Swap 2 and 7: {sum(pred != expected)} predictions changed, all follow the swap')
        alt, code, pred = rebuild([rows[-1]]*10)
        assert code == ref.replace(orig, alt) and np.all(pred == pred[0])
        print(f'Identical templates: always {pred[0]}, {sum(pred == labels)}/{len(labels)} correct')
        print('Both controls change only the embedded weights')


def bench(exes, images, rounds):
    # Warm each program. Alternate order. File reads and /dev/null writes are timed.
    samples = [[], []]
    with tempfile.TemporaryFile() as inp:
        inp.write(images)
        for r in range(rounds+1):
            for i in ([0, 1] if r % 2 else [1, 0]):
                inp.seek(0)
                start = time.perf_counter_ns()
                sp.run([exes[i]], stdin=inp, stdout=sp.DEVNULL, check=True)
                elapsed = time.perf_counter_ns()-start
                if r:
                    samples[i].append(elapsed/1000/(len(images)//784))
    old, new = map(statistics.median, samples)
    for name, row in zip(['Old', 'New'], samples):
        print(f'{name} µs/image: median {statistics.median(row):.3f}, trials',
              ' '.join(f'{v:.3f}' for v in row))
    print(f'Throughput ratio {old/new:.3f}x, time reduction {1-new/old:.2%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new', type=Path, default=HERE/'nn24/digits')
    parser.add_argument('--old', type=Path, default=HERE/'previous/digits')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--src', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--qmnist', action='store_true')
    parser.add_argument('--rounds', type=int, default=0, help='0 skips timing')
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error('Timing rounds must be nonnegative')
    if not __debug__:
        parser.error('Run Python without -O so checks are active')
    old, new = exes = (args.old.resolve(), args.new.resolve())
    src = args.src or new.parent
    model = (args.model or src/'model.bin').read_bytes()
    binary = new.read_bytes()
    assert binary.count(model) == 1
    size = old.stat().st_size
    print(f'{size} -> {len(binary)} bytes ({len(binary)/size-1:+.2%}),',
          f'{len(model)} embedded bytes at offset {binary.index(model)}')
    print('SHA-256', hashlib.sha256(binary).hexdigest())
    args.data.mkdir(parents=True, exist_ok=True)
    with np.load(get(args.data, 'mnist.npz'), allow_pickle=False) as ds:
        images, labels = ds['x_test'].tobytes(), ds['y_test']
    before, after = [run(exe, images) for exe in exes]
    print(f'MNIST old {sum(before == labels)}/10000, new {sum(after == labels)}/10000,',
          f'prediction differences {sum(before != after)}')
    streams(new, images, ''.join(f'{v}\n' for v in after[:2]).encode())
    controls(src, new.name, model, images, labels, after, binary)
    if args.qmnist:
        x = gzip.decompress(get(args.data, 'qmnist-test-images-idx3-ubyte.gz').read_bytes())
        y = gzip.decompress(get(args.data, 'qmnist-test-labels-idx2-int.gz').read_bytes())
        qy = np.frombuffer(y, '>i4', offset=12).reshape(60000, 8)[10000:, 0]
        a, b = [run(exe, x[16+10000*784:]) for exe in exes]
        print(f'Extra QMNIST old {sum(a == qy)}/50000, new {sum(b == qy)}/50000,',
              f'prediction differences {sum(a != b)}')
    if args.rounds:
        bench(exes, images, args.rounds)


if __name__ == '__main__':
    main()
