import unittest

import pandas as pd

from model import (
    split_data,
    train_baseline,
    train_model,
    predict_play
)
from preprocessing import prepare_features


class TestModel(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "week": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "down": [1, 3, 1, 3, 1, 3, 1, 3, 1, 3],
            "ydstogo": [2, 12] * 5,
            "yardline_100": [50, 50] * 5,
            "target": [0, 1] * 5
        })

        self.train_data, self.test_data = split_data(self.data)

        self.X_train, self.y_train = prepare_features(
            self.train_data
        )

        self.model = train_model(self.X_train, self.y_train)

    def test_chronological_split(self):
        self.assertEqual(len(self.train_data), 8)
        self.assertEqual(len(self.test_data), 2)

        self.assertLess(
            self.train_data["week"].max(),
            self.test_data["week"].min()
        )

    def test_invalid_split_ratio(self):
        with self.assertRaises(ValueError):
            split_data(self.data, train_ratio=1.0)

        with self.assertRaises(ValueError):
            split_data(self.data, train_ratio=0)

    def test_baseline(self):
        features, target = prepare_features(self.data)
        target = pd.Series([1] * 6 + [0] * 4)

        baseline = train_baseline(features, target)
        predictions = baseline.predict(features)

        self.assertTrue((predictions == 1).all())

    def test_model_training(self):
        self.assertEqual(self.model.coef_.shape, (1, 3))
        self.assertEqual(self.model.classes_.tolist(), [0, 1])

    def test_prediction_probabilities(self):
        result = predict_play(self.model, 3, 10, 45)

        run = result["run_probability"]
        passing = result["pass_probability"]

        self.assertTrue(0 <= run <= 1)
        self.assertTrue(0 <= passing <= 1)
        self.assertAlmostEqual(run + passing, 1.0)

    def test_prediction_class(self):
        run_result = predict_play(self.model, 1, 2, 50)
        pass_result = predict_play(self.model, 3, 12, 50)

        self.assertEqual(run_result["predicted_play"], "Run")
        self.assertEqual(pass_result["predicted_play"], "Pass")

    def test_invalid_down(self):
        with self.assertRaises(ValueError):
            predict_play(self.model, 5, 10, 50)

    def test_invalid_distance(self):
        with self.assertRaises(ValueError):
            predict_play(self.model, 2, -5, 50)

    def test_invalid_field_position(self):
        with self.assertRaises(ValueError):
            predict_play(self.model, 1, 10, 100)

    def test_impossible_game_situation(self):
        with self.assertRaises(ValueError):
            predict_play(self.model, 1, 10, 5)


if __name__ == "__main__":
    unittest.main()