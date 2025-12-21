import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

PROCESSED_DATA_PATH = "data/processed/matches.csv"
MODEL_DIR = "models"

def train_model():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # Check if processed data exists, if not, try to run preprocessing
    if not os.path.exists(PROCESSED_DATA_PATH):
        print("Processed data not found. Attempting to run preprocessing...")
        try:
            import preprocess
            preprocess.main()
        except ImportError:
            try:
                from src import preprocess
                preprocess.main()
            except Exception as e:
                print(f"Failed to import preprocess module: {e}")
                print("Please run 'python src/preprocess.py' manually first.")
                return
        except Exception as e:
            print(f"Preprocessing failed: {e}")
            print("Please ensure you have run 'python src/download_data.py' first.")
            return

    if not os.path.exists(PROCESSED_DATA_PATH):
         print(f"Error: {PROCESSED_DATA_PATH} still not found after preprocessing attempt.")
         return

    # Load data
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Define features
    features = [
        'HomeTeamCode', 'AwayTeamCode',
        'B365H', 'B365D', 'B365A',
        'HomeTeamPointsLast5', 'AwayTeamPointsLast5',
        'HomeTeamGoalDiffLast5', 'AwayTeamGoalDiffLast5'
    ]

    # Check for missing columns
    required_cols = features + ['Target', 'TotalGoals']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in data: {missing_cols}")
        print("Please re-run src/preprocess.py")
        return

    X = df[features]

    # --- Match Outcome Model ---
    y_outcome = df['Target']
    X_train, X_test, y_train, y_test = train_test_split(X, y_outcome, test_size=0.2, random_state=42)

    print("Training Match Outcome Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Outcome Accuracy: {accuracy:.4f}")

    unique_labels = sorted(set(y_test) | set(y_pred))
    target_names = [name for i, name in enumerate(['Home', 'Draw', 'Away']) if i in unique_labels]
    print(classification_report(y_test, y_pred, target_names=target_names, labels=unique_labels))

    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Match Outcome Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion Matrix saved to {cm_path}")

    outcome_model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    joblib.dump(clf, outcome_model_path)
    print(f"Outcome Model saved to {outcome_model_path}")

    # --- Total Goals Model ---
    y_goals = df['TotalGoals']
    X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(X, y_goals, test_size=0.2, random_state=42)

    print("\nTraining Total Goals Regressor...")
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_g, y_train_g)

    y_pred_g = reg.predict(X_test_g)
    mae = mean_absolute_error(y_test_g, y_pred_g)
    mse = mean_squared_error(y_test_g, y_pred_g)
    print(f"Total Goals MAE: {mae:.4f}")
    print(f"Total Goals MSE: {mse:.4f}")

    # Plot Residuals
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test_g, y=y_pred_g)
    plt.plot([y_test_g.min(), y_test_g.max()], [y_test_g.min(), y_test_g.max()], '--r', linewidth=2)
    plt.title('Actual vs Predicted Total Goals')
    plt.xlabel('Actual Goals')
    plt.ylabel('Predicted Goals')
    res_path = os.path.join(MODEL_DIR, "goals_prediction_plot.png")
    plt.savefig(res_path)
    plt.close()
    print(f"Goals Prediction Plot saved to {res_path}")

    goals_model_path = os.path.join(MODEL_DIR, "rf_goals_model.pkl")
    joblib.dump(reg, goals_model_path)
    print(f"Goals Model saved to {goals_model_path}")

if __name__ == "__main__":
    train_model()
