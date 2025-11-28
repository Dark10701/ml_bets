import pandas as pd
import os
import glob
import joblib
from sklearn.preprocessing import LabelEncoder

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"

def load_data():
    all_files = glob.glob(os.path.join(RAW_DIR, "*.csv"))
    df_list = []
    for filename in all_files:
        try:
            df = pd.read_csv(filename, encoding='unicode_escape') # handle potential encoding issues
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {filename}: {e}")

    if not df_list:
        return pd.DataFrame()

    full_df = pd.concat(df_list, ignore_index=True)
    return full_df

def preprocess_data(df):
    # Keep relevant columns
    cols_to_keep = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'B365H', 'B365D', 'B365A']

    # Filter columns that exist
    cols_to_keep = [c for c in cols_to_keep if c in df.columns]
    df = df[cols_to_keep].copy()

    # Drop rows with missing values in critical columns
    df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTR'], inplace=True)

    # Convert Date
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    df = df.sort_values('Date')

    # Feature Engineering
    # 1. Encode Teams
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    le = LabelEncoder()
    all_teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
    le.fit(all_teams)

    # Save the encoder
    encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    joblib.dump(le, encoder_path)
    print(f"LabelEncoder saved to {encoder_path}")

    df['HomeTeamCode'] = le.transform(df['HomeTeam'])
    df['AwayTeamCode'] = le.transform(df['AwayTeam'])

    # 2. Target Variable encoding
    target_map = {'H': 0, 'D': 1, 'A': 2}
    df['Target'] = df['FTR'].map(target_map)

    return df

def main():
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    df = load_data()
    print(f"Loaded {len(df)} rows.")

    if not df.empty:
        clean_df = preprocess_data(df)
        print(f"Processed {len(clean_df)} rows.")

        output_path = os.path.join(PROCESSED_DIR, "matches.csv")
        clean_df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
    else:
        print("No data loaded. Please run src/download_data.py first.")

if __name__ == "__main__":
    main()
