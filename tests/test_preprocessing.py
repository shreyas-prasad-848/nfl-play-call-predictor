import unittest

import pandas as pd

from preprocessing import clean_data, prepare_features


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "game_id": ["game1"] * 7,
            "week": [1] * 7,
            "posteam": ["KC"] * 7,
            "season_type": [
                "REG", "REG", "REG", "REG",
                "REG", "POST", "REG"
            ],
            "down": [1, 3, 4, None, 5, 2, 2],
            "ydstogo": [10, 8, 10, 5, 10, 7, 0],
            "yardline_100": [75, 35, 60, 40, 50, 30, 50],
            "play_type": [
                "run", "pass", "punt", "pass",
                "run", "pass", "run"
            ]
        })

    def test_clean_data(self):
        cleaned = clean_data(self.data)

        self.assertEqual(len(cleaned), 2)
        self.assertTrue(
            cleaned["play_type"].isin(["run", "pass"]).all()
        )
        self.assertEqual(cleaned.isna().sum().sum(), 0)

    def test_target_encoding(self):
        cleaned = clean_data(self.data)

        self.assertEqual(
            cleaned["target"].tolist(), [0, 1]
        )

    def test_prepare_features(self):
        cleaned = clean_data(self.data)
        features, target = prepare_features(cleaned)

        self.assertEqual(features.shape, (2, 3))
        self.assertEqual(target.shape, (2,))
        self.assertEqual(
            features.columns.tolist(),
            ["down", "ydstogo", "yardline_100"]
        )

    def test_empty_cleaned_data(self):
        invalid_data = self.data.iloc[[2]]

        with self.assertRaises(ValueError):
            clean_data(invalid_data)


if __name__ == "__main__":
    unittest.main()