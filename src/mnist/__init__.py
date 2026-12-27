"""Run the byte-counted programs on the official MNIST test images."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from runpy import run_path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
PROGRAMS = Path(__file__).resolve().with_name("programs")
REFERENCE = PROGRAMS / "cranmer.py"
SOLSTICE = PROGRAMS / "solstice.py"
PRINTABLE = PROGRAMS / "printable.py"
ADD_X = PROGRAMS / "add_x.py"
MAC = PROGRAMS / "mac.py"
FINALISTS = (PRINTABLE, ADD_X, MAC)
TINY = PROGRAMS / "tiny.py"


def load_mnist(
    split: Literal["test", "train"],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Load just one split of the checksum-verified Keras archive."""
    path = Path("mnist.npz")
    if path.exists():
        raw = path.read_bytes()
    else:
        try:
            with urlopen(URL, timeout=30) as response:
                raw = response.read()
        except (URLError, TimeoutError) as error:
            raise SystemExit(
                f"Download failed ({error}). Save {URL} as {path} and retry."
            ) from error

    if sha256(raw).hexdigest() != SHA256:
        raise SystemExit(
            f"Unexpected MNIST archive. Use an unmodified copy of {URL} as {path}."
        )
    if not path.exists():
        path.write_bytes(raw)
    with np.load(BytesIO(raw)) as data:
        return data[f"x_{split}"], data[f"y_{split}"]


def check_images(images: NDArray[np.uint8]) -> None:
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.uint8:
        raise ValueError("Expected a batch of 28 × 28 uint8 images.")


def predict(
    images: NDArray[np.uint8], *, program: Path = PRINTABLE
) -> NDArray[np.intp]:
    """Run a trusted classifier script in a fresh namespace for each image."""
    check_images(images)
    predictions = np.empty(len(images), dtype=np.intp)
    for i, image in enumerate(images):
        digit = run_path(str(program), init_globals={"X": image}).get("p")
        if not isinstance(digit, (int, np.integer)) or not 0 <= digit <= 9:
            raise ValueError(f"Expected a digit for image {i}, got {digit!r}")
        predictions[i] = digit
    return predictions


def main() -> None:
    images, labels = load_mnist("test")

    for path in (*FINALISTS, SOLSTICE, REFERENCE, TINY):
        size = path.stat().st_size
        matches = predict(images, program=path) == labels
        correct = np.count_nonzero(matches)
        print(
            f"{path.name:14} {size} bytes  {correct}/{len(labels)}  {correct / len(labels):.2%}",
            flush=True,
        )
