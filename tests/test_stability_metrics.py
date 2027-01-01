import unittest

from phase2.stability_metrics import (
    aligned_vectors,
    cosine_similarity,
    prediction_consistent,
    summarize,
)


class StabilityMetricTests(unittest.TestCase):
    def test_alignment_zero_fills_and_keeps_segments_separate(self):
        keys, a, b = aligned_vectors(
            [("A", "Rain", 1.0), ("A", "rain", 2.0), ("B", "rain", 4.0)],
            [("A", "rain", 3.0), ("B", "sun", -2.0)],
        )
        self.assertEqual(keys, [("A", "rain"), ("B", "rain"), ("B", "sun")])
        self.assertEqual(a.tolist(), [3.0, 4.0, 0.0])
        self.assertEqual(b.tolist(), [3.0, 0.0, -2.0])

    def test_cosine_identical_and_opposite(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [1, 2]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 2], [-1, -2]), -1.0)

    def test_zero_vector_is_undefined(self):
        self.assertIsNone(cosine_similarity([0, 0], [1, 2]))
        self.assertIsNone(cosine_similarity([0, 0], [0, 0]))

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1], [1, 2])

    def test_prediction_consistency(self):
        self.assertTrue(prediction_consistent(1, 1))
        self.assertFalse(prediction_consistent(1, 0))

    def test_summary_counts_undefined(self):
        result = summarize([0.5, 1.0, None])
        self.assertEqual(result["n_total"], 3)
        self.assertEqual(result["n_defined"], 2)
        self.assertEqual(result["n_undefined"], 1)
        self.assertAlmostEqual(result["mean"], 0.75)


if __name__ == "__main__":
    unittest.main()
