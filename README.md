# MNIST in 147 bytes of NumPy

[`printable.py`](src/mnist/programs/printable.py) gets **9,531 of 10,000** official MNIST test images right. The 147 bytes include the NumPy import, all 54 weight bytes, feature extraction and prediction. Compared with Miles Cranmer’s 154-byte program, that saves seven bytes and gets 20 more images right.

```python
from numpy import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:3,:3].flat)
```

Keep the leading space inside the string. Supply one unmodified 28 × 28 NumPy `uint8` image named `X` with values from 0 to 255. The result is `p`. The file uses two semicolons in place of the two line breaks shown above so every source byte is printable ASCII. Both forms are 147 bytes with no final newline.

## Printable finalists

| Program | Source | Weight string | Correct | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| [Replace the third weight](src/mnist/programs/printable.py) | 147 B | 54 B | 9,531 | **95.31%** |
| [Add the input image](src/mnist/programs/add_x.py) | 149 B | 54 B | 9,530 | 95.30% |
| [Weights found on Apple silicon](src/mnist/programs/mac.py) | 147 B | 54 B | 9,529 | 95.29% |

All three use the 3 × 3 slice from Solstice Emporium’s program. The files run with NumPy alone.

- The first changes the third weight from a space to `@`. Its byte value 64 raised to each power from 11 through 20 wraps to zero in 64-bit integer arithmetic. This removes one feature. On the test set, 13 predictions change. Six 1s become correct, one 6 becomes incorrect and six other images get a different wrong answer.
- The second keeps the 147-byte reference weights and adds `X` to the six derivative planes before the transform.
- The third uses a different weight string found on an M2 Pro.

## Comparison programs

| Program | Source | Weight string | Correct | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| [Miles Cranmer](src/mnist/programs/cranmer.py) | 154 B | 57 B | 9,511 | 95.11% |
| [Solstice Emporium](src/mnist/programs/solstice.py) | 147 B | 54 B | 9,526 | 95.26% |
| [Control bytes allowed](src/mnist/programs/tiny.py) | 153 B | 54 B | 9,541 | 95.41% |

The first two entries reproduce the reference programs shared by Miles Cranmer and Solstice Emporium. The third is our earlier classifier. It exceeds the 149-byte limit and contains control characters.

We used the first 50,000 training images for fitting and the last 10,000 for validation. Some variants start with published weights. We evaluated several finalists on the official test set during development, so the ranking reflects those comparisons. One image separates each pair of adjacent finalists. The goal is 96% in fewer than 150 printable bytes.

## Run the comparison

```sh
uv run mnist
uv run python -m unittest discover -s tests
```

The first run caches the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) as `mnist.npz` in the working directory. The loader checks its SHA-256 digest. The benchmark executes all six files as written, one image at a time. The tests check the sizes, correct counts and every prediction of the optional batch implementation.

Each file is counted exactly as stored, with no trailing newline. Both `predict` and `predict_batch` default to `printable.py`. To run the 153-byte model, pass `program=TINY` explicitly.

```python
from mnist import FINALISTS, load_mnist
from mnist.batch import predict_batch

images, labels = load_mnist("test")
for program in FINALISTS:
    digits = predict_batch(images, program=program)
    print(program.name, (digits == labels).mean())
```

## Inside the 153-byte model

**Preserve the raw file.** This earlier classifier uses literal ASCII control bytes in its weight string. Copying through a text editor can change them.

The original takes 57 entries from a flattened inverse Fourier transform. Taking a 3 × 3 slice first leaves exactly 54 entries, six per spatial position. This saves four bytes in the slice expression and three in the weight string. Starting the exponent range at 7 saves one more. Seven of those eight bytes go to `%57` and `+488`.

Each byte selects a column of ten class weights. The ten powers wrap as signed 64-bit integers **before** the remainder operation. Python's arbitrary-precision integers or modular exponentiation would give different weights. Adding 488 before the transform shifts only the first coefficient. Multiplying that shift by each class's first weight produces five distinct offsets across the ten digits.

Here is the same classifier with copy-safe hexadecimal weights. Only the linked raw file is 153 bytes.

```python
import numpy as np

payload = bytes.fromhex(
    "26654b41405111606f101f076618025a09345e1f4e0b396d342a16"
    "45524303667f68437651390b5a3164403b1755083e6c195b1d2d42"
)
seeds = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
weights = seeds ** np.arange(7, 17, dtype=np.int64)[:, None] % 57

def classify(X):
    derivatives = np.gradient(np.gradient(X))
    features = np.fft.irfftn(X * derivatives + 488).T[:3, :3].ravel()
    return int(np.argmin(weights @ features))
```

## Replay the 153-byte search

```sh
uv run --locked --group train python training/fit.py
```

The [Python trainer](training/fit.py) fits a regularized linear classifier on the first 50,000 training images. The [C++ search](training/search.cpp) uses simulated annealing to choose bytes, then proposes groups of changes and evaluates them on training subsets. A final sweep over integer offsets from 1 to 999 selects 488. The command replays the chosen seeds and settings and compares the generated source byte for byte with `tiny.py`. It leaves both programs untouched.

The remaining 10,000 training images were used for validation. The 153-byte model scored 95.77% there. No official test images or labels enter this training replay.

Exact replay was verified on Linux with an AMD Ryzen 7 8845HS, GCC 16.2.1, Python 3.14.10, NumPy 2.5.5 and SciPy 1.18.1. The training kernels use AVX-512F. Changes in floating-point evaluation order, BLAS or the C++ shuffle implementation can change the search trajectory.

## Optional batch inference

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m mnist.batch
```

[`predict_batch(images)`](src/mnist/batch.py) folds the transform and derivatives into precomputed coefficients for pairs of pixels. It supports the five 54-weight programs and rechecks near ties with the selected file. This trades additional code and memory for throughput and is separate from the size comparison.

The speed benchmark compares the default printable model against its direct NumPy formula with weights already decoded. It uses the first 4,096 training images, five trials and one BLAS thread, with setup excluded. The test suite compares every batch prediction with the corresponding literal file on all 10,000 test images.

## License and credits

Original contributions are available under the [MIT License](LICENSE). The benchmark programs and associated weights are credited to Miles Cranmer and Solstice Emporium. MNIST is downloaded separately and is not distributed in this repository.
