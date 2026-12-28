import unittest
from pathlib import Path

import numpy as np

from mnist import (
    ADD_X,
    FINALISTS,
    MAC,
    PRINTABLE,
    REFERENCE,
    SOLSTICE,
    TINY,
    load_mnist,
    predict,
)
from mnist.batch import predict_batch


class ClassifierTests(unittest.TestCase):
    def test_printable_source(self) -> None:
        for program in FINALISTS:
            with self.subTest(program=program.name):
                source = program.read_bytes()
                self.assertLess(len(source), 150)
                self.assertTrue(all(32 <= byte <= 126 for byte in source))
                self.assertTrue(source.startswith(b"from numpy import*;"))

    def test_official_benchmark(self) -> None:
        images, labels = load_mnist("test")
        self.assertEqual(len(labels), 10_000)
        for program, size, correct in (
            (REFERENCE, 154, 9_511),
            (SOLSTICE, 147, 9_526),
            (PRINTABLE, 147, 9_531),
            (ADD_X, 149, 9_530),
            (MAC, 147, 9_529),
            (TINY, 153, 9_541),
        ):
            with self.subTest(program=program.name):
                self.assertEqual(program.stat().st_size, size)
                digits = predict(images, program=program)
                self.assertEqual(np.count_nonzero(digits == labels), correct)
                if program != REFERENCE:
                    np.testing.assert_array_equal(
                        predict_batch(images, program=program), digits
                    )

    def test_batch_boundaries_and_edges(self) -> None:
        images = np.random.default_rng(228).integers(
            0, 256, size=(99, 28, 28), dtype=np.uint8
        )
        images[:4] = np.array([0, 1, 127, 255], dtype=np.uint8)[:, None, None]
        images[4:48, 2:-2, 2:-2] = 0
        images = images[:, :, ::-1]
        expected = predict(images, program=PRINTABLE)
        np.testing.assert_array_equal(predict(images), expected)
        np.testing.assert_array_equal(predict_batch(images), expected)
        for program in (ADD_X, MAC, SOLSTICE, TINY):
            with self.subTest(program=program.name):
                np.testing.assert_array_equal(
                    predict_batch(images, program=program),
                    predict(images, program=program),
                )
        self.assertEqual(predict_batch(images[:0]).shape, (0,))

    def test_batch_program_path(self) -> None:
        images = np.zeros((1, 28, 28), dtype=np.uint8)
        relative = ADD_X.relative_to(Path.cwd(), walk_up=True)
        np.testing.assert_array_equal(
            predict_batch(images, program=relative), predict(images, program=ADD_X)
        )
        with self.assertRaisesRegex(ValueError, "Use predict"):
            predict_batch(images, program=REFERENCE)

    def test_reject_unbatched_input(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        for scorer in (predict, predict_batch):
            with self.assertRaisesRegex(ValueError, "batch"):
                scorer(image)
