# Football Bet Predictor

This project aims to build a machine learning model to predict the outcome of football matches (Home Win, Draw, Away Win).

## Project Structure

- `data/`: Contains raw and processed data.
- `src/`: Source code for data acquisition, processing, training, and prediction.
- `models/`: Saved machine learning models.

## Usage

1.  **Download Data**: Run `python src/download_data.py`
2.  **Preprocess Data**: Run `python src/preprocess.py`
3.  **Train Model**: Run `python src/train_model.py`
    - This will also generate performance plots in the `models/` directory:
        - `confusion_matrix.png`: Visualizes classification performance.
        - `goals_prediction_plot.png`: Scatter plot of Actual vs Predicted goals.
4.  **Predict**: Run `python src/predict.py <HomeTeam> <AwayTeam>`

## Testing

To run the automated tests:
```bash
python tests/test_project.py
```

## Methodology

### Data Processing
The data is sourced from `football-data.co.uk`, covering the English Premier League.
- **Cleaning**: Rows with missing key data are dropped. Dates are parsed for chronological sorting.
- **Feature Engineering**:
    - **Team Encoding**: Team names are converted to numerical identifiers using Label Encoding.
    - **Recent Form**: Rolling statistics (Points and Goal Difference over the last 5 games) are calculated for both home and away teams to capture current performance trends.
    - **Total Goals**: Calculated as the sum of Full Time Home Goals and Full Time Away Goals (for regression training).

### Model Selection
We utilize **Random Forest** algorithms for this task.

1.  **Match Outcome (Classification)**: `RandomForestClassifier` is used to predict whether the match will result in a Home Win, Draw, or Away Win.
2.  **Total Goals (Regression)**: `RandomForestRegressor` is used to predict the total number of goals scored in the match.

### Why Random Forest?
- **Robustness**: As an ensemble method (combining multiple decision trees), it is less prone to overfitting than individual decision trees.
- **Non-Linearity**: Football results involve complex, non-linear interactions between team strength, form, and odds. Random Forests capture these well without requiring extensive data transformation (like scaling).
- **Versatility**: It handles both the categorical features (Team IDs) and numerical features (Odds, Form Stats) effectively.
