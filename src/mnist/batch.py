"""Optional batch inference for tiny.py. Only the standalone file counts for size."""

from functools import cache
from statistics import median
from timeit import repeat

import numpy as np
from numpy.typing import NDArray

from mnist import TINY, check_images, load_mnist, predict


def _weights() -> NDArray[np.float64]:
    payload = TINY.read_bytes().split(b'"')[1]
    seeds = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
    powers = np.arange(7, 17, dtype=np.int64)[:, None]
    return (seeds**powers % 57).astype(np.float64)


@cache
def _compile() -> tuple[dict[int, NDArray[np.float64]], NDArray[np.float64], float]:
    """Fold the FFT and finite differences into coefficients for pixel pairs."""
    weights = _weights()

    # Apply the transpose of the inverse FFT to all ten classifiers once.
    # The interior frequencies have a conjugate partner at the opposite end.
    padded = np.zeros((10, 3, 2, 28, 54))
    padded[..., :3, :3] = weights.reshape(10, 3, 3, 2, 3).transpose(0, 4, 3, 2, 1)
    filters = np.fft.rfftn(padded, axes=(1, 2, 3, 4), norm="forward").real
    filters[..., 1:-1] *= 2

    # Each pixel can interact with itself or a neighbor at one of six
    # distances in either direction. These 13 offsets are distinct modulo 20.
    # Differentiating 20 impulse patterns recovers every interaction, including
    # the one-sided differences at the image boundary.
    colors = np.arange(784) % 20
    basis = np.eye(20)[colors].reshape(28, 28, 20)
    first = np.gradient(basis, axis=(0, 1))
    second = np.gradient(first, axis=(0, 1, 2))
    directed = np.einsum(
        "cgp,gpk->pck", filters.reshape(10, 6, 784), np.reshape(second, (6, 784, 20))
    )
    bands: dict[int, NDArray[np.float64]] = {}
    magnitude = np.zeros(10)
    for offset in (0, 1, 2, 27, 28, 29, 56):
        left = np.arange(784 - offset)
        right = left + offset
        block = directed[left, :, colors[right]]
        if offset:
            block += directed[right, :, colors[left]]
        bands[offset] = np.ascontiguousarray(block, dtype=np.float64)
        magnitude += np.abs(block).sum(axis=0) * 255**2

    # The 488 added before the transform affects only the first feature.
    bias = 488.0 * weights[:, 0]
    # Allow for summation error in up to 7 * 784 products per class.
    tolerance = float(2 * 7 * 784 * np.finfo(float).eps * magnitude.max())
    return bands, bias, tolerance


def predict_batch(images: NDArray[np.uint8]) -> NDArray[np.intp]:
    """Score raw uint8 images in batches and recheck near ties with tiny.py."""
    check_images(images)
    bands, bias, tolerance = _compile()
    result = np.empty(len(images), dtype=np.intp)
    for start in range(0, len(images), 96):
        batch = images[start : start + 96]
        pixels = batch.reshape(len(batch), 784).astype(np.float64)
        scores = np.broadcast_to(bias, (len(batch), 10)).copy()
        for offset, block in bands.items():
            scores += (pixels[:, : 784 - offset] * pixels[:, offset:]) @ block
        labels = scores.argmin(axis=1)
        scores.partition(1, axis=1)
        close = scores[:, 1] - scores[:, 0] <= tolerance
        if close.any():
            labels[close] = predict(batch[close])
        result[start : start + len(batch)] = labels
    return result


if __name__ == "__main__":
    images = load_mnist("train")[0][:4096]
    weights = _weights()

    def direct() -> NDArray[np.intp]:
        labels = np.empty(len(images), dtype=np.intp)
        for i, x in enumerate(images):
            features = np.fft.irfftn(x * np.gradient(np.gradient(x)) + 488)
            labels[i] = np.argmin(weights @ features.T[:3, :3].flat)
        return labels

    # Warm both paths and keep setup and I/O outside the timed region.
    np.testing.assert_array_equal(direct(), predict_batch(images))
    scalar = median(repeat(direct, number=1, repeat=5)) * 1e6 / len(images)
    batch = median(repeat(lambda: predict_batch(images), number=15, repeat=5))
    batch *= 1e6 / (15 * len(images))
    print(
        f"Direct {scalar:.2f} µs/image, batch {batch:.2f} µs/image ({scalar / batch:.1f}×)."
    )
