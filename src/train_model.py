import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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

    # Define features and target
    # Added recent form features
    features = [
        'HomeTeamCode', 'AwayTeamCode',
        'B365H', 'B365D', 'B365A',
        'HomeTeamPointsLast5', 'AwayTeamPointsLast5',
        'HomeTeamGoalDiffLast5', 'AwayTeamGoalDiffLast5'
    ]
    target = 'Target'

    # Ensure columns exist (backwards compatibility check if users have old csv)
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in data: {missing_cols}")
        print("Please re-run src/preprocess.py")
        return

    X = df[features]
    y = df[target]

    # Split data
    # Use time-based split or random? Random is fine for now but ideally time-series.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")

    unique_labels = sorted(set(y_test) | set(y_pred))
    target_names = [name for i, name in enumerate(['Home', 'Draw', 'Away']) if i in unique_labels]

    print(classification_report(y_test, y_pred, target_names=target_names, labels=unique_labels))

    # Save model
    model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    joblib.dump(clf, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model()
