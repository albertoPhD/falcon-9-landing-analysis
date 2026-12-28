"""Offline checks for the landing benchmark. Run with python -m unittest -v."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

import pandas as pd

from benchmark import evaluate


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            'PayloadMass': [1000, 2000, None, 4000] * 10,
            'Flights': [1, 2] * 20,
            'Orbit': ['LEO', 'GTO'] * 20,
            'LaunchSite': [f'site-{n}' for n in range(40)],
            'GridFins': True,
            'Legs': True,
            'Reused': False,
            'Class': [0, 1] * 20,
        })

    def test_holdout_handles_missing_mass_and_unseen_sites(self):
        with redirect_stdout(StringIO()):
            name, score, matrix = evaluate(self.data)
        self.assertEqual(matrix.sum(), 8)
        self.assertEqual(matrix.sum(axis=1).tolist(), [4, 4])
        self.assertEqual(score, 1.0)  # Orbit perfectly predicts the synthetic label.
        self.assertNotEqual(name, 'Majority baseline')

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            evaluate(self.data.assign(Class=1))

    def test_missing_feature(self):
        with self.assertRaises(KeyError):
            evaluate(self.data.drop(columns='Orbit'))


if __name__ == '__main__':
    unittest.main()
