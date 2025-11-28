import pandas as pd
import joblib
import sys
import os
import glob
from datetime import datetime

MODEL_PATH = "models/rf_model.pkl"
GOALS_MODEL_PATH = "models/rf_goals_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
PROCESSED_DATA_PATH = "data/processed/matches.csv"

def get_latest_team_stats(team_name, df):
    """
    Finds the most recent stats (PointsLast5, GoalDiffLast5) for a given team
    from the historical dataframe.
    """
    # Filter for matches involving this team
    # The dataframe has 'HomeTeam', 'AwayTeam', and stats are 'HomeTeamPointsLast5', etc.
    # We need to find the latest match involving the team and see what their form was *after* that match?
    # No, the model uses 'PointsLast5' which are stats *entering* the match.
    # So if we want to predict a *future* match, we need the stats calculated *after* the last known match.

    # Actually, calculate_rolling_stats in preprocess calculates stats *before* the match (shift(1)).
    # So if we look at the last row in the DF for Arsenal, that row contains Arsenal's form *before* that last match.
    # We need to update that form with the result of the last match to get the form for the *next* match.

    # This is getting complicated to do on the fly without a dedicated "TeamState" object.
    # Simplified approach: Take the stats from the *latest* match available in the DB for that team.
    # This might be 1 game out of date if the DB isn't updated, but it's the best we have from static CSV.
    # Better: Recalculate on the fly using the logic from preprocess.

    # Let's reuse the logic: finding the sequence of results.

    # 1. Get all matches for the team
    home_matches = df[df['HomeTeam'] == team_name].copy()
    away_matches = df[df['AwayTeam'] == team_name].copy()

    if home_matches.empty and away_matches.empty:
        return None

    # Standardize
    home_matches['Date'] = pd.to_datetime(home_matches['Date'])
    home_matches['Points'] = home_matches['FTR'].map({'H': 3, 'D': 1, 'A': 0})
    home_matches['GoalDiff'] = home_matches['FTHG'] - home_matches['FTAG']

    away_matches['Date'] = pd.to_datetime(away_matches['Date'])
    away_matches['Points'] = away_matches['FTR'].map({'A': 3, 'D': 1, 'H': 0})
    away_matches['GoalDiff'] = away_matches['FTAG'] - home_matches['FTHG'] # Wait, this index alignment is wrong if strictly copying.
    # Correct calculation:
    away_matches['GoalDiff'] = away_matches['FTAG'] - away_matches['FTHG']

    # Combine
    all_matches = pd.concat([
        home_matches[['Date', 'Points', 'GoalDiff']],
        away_matches[['Date', 'Points', 'GoalDiff']]
    ]).sort_values('Date')

    # Take last 5
    last_5 = all_matches.tail(5)

    points_last_5 = last_5['Points'].sum()
    goal_diff_last_5 = last_5['GoalDiff'].sum()

    return points_last_5, goal_diff_last_5

def predict(home_team, away_team, b365h, b365d, b365a):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        print("Model or LabelEncoder not found. Please train the model first.")
        return

    if not os.path.exists(PROCESSED_DATA_PATH):
        print("Processed data not found. Cannot calculate recent form.")
        return

    # Load resources
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Get Team Codes
    try:
        home_code = le.transform([home_team])[0]
        away_code = le.transform([away_team])[0]
    except ValueError as e:
        print(f"Error: Team name not found in training data. Make sure the name matches exactly. {e}")
        return

    # Get Form Stats
    home_stats = get_latest_team_stats(home_team, df)
    if home_stats is None:
        print(f"No historical data for {home_team}")
        return
    h_points, h_gd = home_stats

    away_stats = get_latest_team_stats(away_team, df)
    if away_stats is None:
        print(f"No historical data for {away_team}")
        return
    a_points, a_gd = away_stats

    print(f"Stats for {home_team}: Points Last 5: {h_points}, GD Last 5: {h_gd}")
    print(f"Stats for {away_team}: Points Last 5: {a_points}, GD Last 5: {a_gd}")

    # Prepare input
    # Feature order: ['HomeTeamCode', 'AwayTeamCode', 'B365H', 'B365D', 'B365A', 'HomeTeamPointsLast5', 'AwayTeamPointsLast5', 'HomeTeamGoalDiffLast5', 'AwayTeamGoalDiffLast5']
    input_data = pd.DataFrame([[
        home_code, away_code, b365h, b365d, b365a,
        h_points, a_points, h_gd, a_gd
    ]], columns=[
        'HomeTeamCode', 'AwayTeamCode', 'B365H', 'B365D', 'B365A',
        'HomeTeamPointsLast5', 'AwayTeamPointsLast5',
        'HomeTeamGoalDiffLast5', 'AwayTeamGoalDiffLast5'
    ])

    # Predict Outcome
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]

    # Handle case where model might not have seen all classes in training
    classes = model.classes_
    prob_map = {cls: prob for cls, prob in zip(classes, probs)}

    home_prob = prob_map.get(0, 0.0)
    draw_prob = prob_map.get(1, 0.0)
    away_prob = prob_map.get(2, 0.0)

    target_map = {0: 'Home Win', 1: 'Draw', 2: 'Away Win'}
    result = target_map.get(prediction, "Unknown")

    print(f"Prediction for {home_team} vs {away_team}: {result}")
    print(f"Probabilities: Home: {home_prob:.2f}, Draw: {draw_prob:.2f}, Away: {away_prob:.2f}")

    # Predict Total Goals
    if os.path.exists(GOALS_MODEL_PATH):
        goals_model = joblib.load(GOALS_MODEL_PATH)
        predicted_goals = goals_model.predict(input_data)[0]
        print(f"Predicted Total Goals: {predicted_goals:.2f}")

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
