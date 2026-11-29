import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

import pandas as pd

from main import prediction_loop
from model import train_model
from preprocessing import FEATURES


class TestMain(unittest.TestCase):

    def setUp(self):
        features = pd.DataFrame(
            [[1, 2, 50], [3, 12, 50]] * 5,
            columns=FEATURES
        )

        target = pd.Series([0, 1] * 5)
        self.model = train_model(features, target)

    def run_prediction_loop(self, inputs):
        output = StringIO()

        with patch("builtins.input", side_effect=inputs):
            with redirect_stdout(output):
                prediction_loop(self.model)

        return output.getvalue()

    def test_valid_prediction(self):
        output = self.run_prediction_loop(
            ["3", "10", "45", "q"]
        )

        self.assertIn("Prediction Results", output)
        self.assertIn("Run probability:", output)
        self.assertIn("Pass probability:", output)

    def test_invalid_input(self):
        output = self.run_prediction_loop(
            ["hello", "q"]
        )

        self.assertIn("Invalid input", output)

    def test_empty_input(self):
        output = self.run_prediction_loop(["", "q"])

        self.assertIn("Invalid input", output)

    def test_quit(self):
        output = self.run_prediction_loop(["q"])

        self.assertIn("Thank you", output)

    def test_multiple_predictions(self):
        output = self.run_prediction_loop(
            ["1", "2", "50", "3", "12", "50", "q"]
        )

        self.assertEqual(
            output.count("Prediction Results"), 2
        )


if __name__ == "__main__":
    unittest.main()