import pandas as pd
import joblib
import sys
import os

MODEL_PATH = "models/rf_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

def predict(home_team, away_team, b365h, b365d, b365a):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        print("Model or LabelEncoder not found. Please train the model first.")
        return

    # Load model and encoder
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)

    try:
        home_code = le.transform([home_team])[0]
        away_code = le.transform([away_team])[0]
    except ValueError as e:
        print(f"Error: Team name not found in training data. Make sure the name matches exactly. {e}")
        return

    # Prepare input
    # Feature order: ['HomeTeamCode', 'AwayTeamCode', 'B365H', 'B365D', 'B365A']
    input_data = pd.DataFrame([[home_code, away_code, b365h, b365d, b365a]],
                              columns=['HomeTeamCode', 'AwayTeamCode', 'B365H', 'B365D', 'B365A'])

    # Predict
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]

    # Handle case where model might not have seen all classes in training (e.g. during testing with small data)
    classes = model.classes_
    prob_map = {cls: prob for cls, prob in zip(classes, probs)}

    home_prob = prob_map.get(0, 0.0)
    draw_prob = prob_map.get(1, 0.0)
    away_prob = prob_map.get(2, 0.0)

    target_map = {0: 'Home Win', 1: 'Draw', 2: 'Away Win'}
    result = target_map.get(prediction, "Unknown")

    print(f"Prediction for {home_team} vs {away_team}: {result}")
    print(f"Probabilities: Home: {home_prob:.2f}, Draw: {draw_prob:.2f}, Away: {away_prob:.2f}")

if __name__ == "__main__":
    if len(sys.argv) < 6:
        print("Usage: python src/predict.py <HomeTeam> <AwayTeam> <OddsHome> <OddsDraw> <OddsAway>")
        print("Example: python src/predict.py Arsenal Liverpool 2.5 3.2 2.8")
    else:
        h_team = sys.argv[1]
        a_team = sys.argv[2]
        try:
            odds_h = float(sys.argv[3])
            odds_d = float(sys.argv[4])
            odds_a = float(sys.argv[5])
            predict(h_team, a_team, odds_h, odds_d, odds_a)
        except ValueError:
            print("Odds must be numbers.")
