import unittest
import pandas as pd
import os
import shutil
import joblib
import sys

# Add src to path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from preprocess import preprocess_data
import train_model
import predict

class TestFootballPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Create a temporary directory for test artifacts
        cls.test_dir = "tests/temp_data"
        cls.test_model_dir = "tests/temp_models"

        if not os.path.exists(cls.test_dir):
            os.makedirs(cls.test_dir)
        if not os.path.exists(cls.test_model_dir):
            os.makedirs(cls.test_model_dir)

        # Mock global variables in modules to use temp dirs
        # We need to monkeypatch the paths in the modules
        # This is a bit hacky but avoids refactoring the whole codebase for dependency injection right now
        train_model.MODEL_DIR = cls.test_model_dir
        train_model.PROCESSED_DATA_PATH = os.path.join(cls.test_dir, "matches.csv")

        predict.MODEL_PATH = os.path.join(cls.test_model_dir, "rf_model.pkl")
        predict.GOALS_MODEL_PATH = os.path.join(cls.test_model_dir, "rf_goals_model.pkl")
        predict.ENCODER_PATH = os.path.join(cls.test_model_dir, "label_encoder.pkl")
        predict.PROCESSED_DATA_PATH = os.path.join(cls.test_dir, "matches.csv")

        # We also need to monkeypatch preprocess module's MODEL_DIR because it saves the encoder
        import preprocess
        preprocess.MODEL_DIR = cls.test_model_dir

    @classmethod
    def tearDownClass(cls):
        # Cleanup
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)
        if os.path.exists(cls.test_model_dir):
            shutil.rmtree(cls.test_model_dir)

    def test_01_preprocess(self):
        # Create sample raw data
        data = {
            'Date': ['01/01/2023', '08/01/2023'],
            'HomeTeam': ['TeamA', 'TeamB'],
            'AwayTeam': ['TeamB', 'TeamA'],
            'FTHG': [1, 2],
            'FTAG': [0, 2],
            'FTR': ['H', 'D'],
            'B365H': [1.5, 2.0],
            'B365D': [3.5, 3.0],
            'B365A': [5.0, 3.5]
        }
        df = pd.DataFrame(data)

        # Run preprocessing
        clean_df = preprocess_data(df)

        # Checks
        self.assertEqual(len(clean_df), 2)
        self.assertIn('Target', clean_df.columns)
        self.assertIn('HomeTeamCode', clean_df.columns)
        self.assertEqual(clean_df.iloc[0]['Target'], 0) # H -> 0
        self.assertEqual(clean_df.iloc[1]['Target'], 1) # D -> 1

        # Check if encoder was saved
        self.assertTrue(os.path.exists(os.path.join(self.test_model_dir, "label_encoder.pkl")))

        # Save this data for training test
        clean_df.to_csv(train_model.PROCESSED_DATA_PATH, index=False)

    def test_02_train(self):
        # Ensure data exists (from previous test)
        if not os.path.exists(train_model.PROCESSED_DATA_PATH):
            self.fail("Processed data not found for training test.")

        # Run training
        # We capture stdout to avoid cluttering test output
        from io import StringIO
        import sys
        captured_output = StringIO()
        sys.stdout = captured_output

        try:
            train_model.train_model()
        finally:
            sys.stdout = sys.__stdout__

        # Check if model exists
        self.assertTrue(os.path.exists(os.path.join(self.test_model_dir, "rf_model.pkl")))
        self.assertTrue(os.path.exists(os.path.join(self.test_model_dir, "rf_goals_model.pkl")))

    def test_03_predict(self):
        # Capture stdout
        from io import StringIO
        import sys
        captured_output = StringIO()
        sys.stdout = captured_output

        try:
            # Predict for TeamA vs TeamB
            # Since we trained on tiny data, accuracy might be whatever, but code should run.
            predict.predict("TeamA", "TeamB", 1.5, 3.5, 5.0)
        finally:
            sys.stdout = sys.__stdout__

        output = captured_output.getvalue()
        self.assertIn("Prediction for TeamA vs TeamB", output)
        self.assertIn("Probabilities:", output)
        self.assertIn("Predicted Total Goals:", output)

    def test_04_predict_invalid_team(self):
        from io import StringIO
        import sys
        captured_output = StringIO()
        sys.stdout = captured_output

        try:
            predict.predict("InvalidTeam", "TeamB", 1.5, 3.5, 5.0)
        finally:
            sys.stdout = sys.__stdout__

        output = captured_output.getvalue()
        self.assertIn("Error: Team name not found", output)

if __name__ == '__main__':
    unittest.main()
