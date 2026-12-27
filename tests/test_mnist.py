import unittest

import numpy as np

from mnist import PRINTABLE, REFERENCE, SOLSTICE, TINY, load_mnist, predict
from mnist.batch import predict_batch


class ClassifierTests(unittest.TestCase):
    def test_printable_source(self) -> None:
        self.assertTrue(all(32 <= byte <= 126 for byte in PRINTABLE.read_bytes()))

    def test_official_benchmark(self) -> None:
        images, labels = load_mnist("test")
        self.assertEqual(len(labels), 10_000)
        for program, size, correct in (
            (REFERENCE, 154, 9_511),
            (SOLSTICE, 147, 9_526),
            (PRINTABLE, 143, 9_531),
            (TINY, 153, 9_541),
        ):
            with self.subTest(program=program.name):
                self.assertEqual(program.stat().st_size, size)
                digits = predict(images, program=program)
                self.assertEqual(np.count_nonzero(digits == labels), correct)
                if program == TINY:
                    np.testing.assert_array_equal(predict_batch(images), digits)

    def test_batch_boundaries_and_edges(self) -> None:
        images = np.random.default_rng(228).integers(
            0, 256, size=(99, 28, 28), dtype=np.uint8
        )
        images[:4] = np.array([0, 1, 127, 255], dtype=np.uint8)[:, None, None]
        images[4:48, 2:-2, 2:-2] = 0
        images = images[:, :, ::-1]
        np.testing.assert_array_equal(predict_batch(images), predict(images))
        self.assertEqual(predict_batch(images[:0]).shape, (0,))

    def test_reject_unbatched_input(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        for scorer in (predict, predict_batch):
            with self.assertRaisesRegex(ValueError, "batch"):
                scorer(image)
