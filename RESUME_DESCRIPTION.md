# Football Match Outcome & Goals Predictor

**Project Summary:**
Designed and implemented a machine learning pipeline to predict English Premier League match outcomes (Home/Draw/Away) and total goals scored. The system leverages historical match data and betting odds to generate probabilistic predictions and expected goal counts, aiding in quantitative sports analysis.

**Data Source:**
-   **Source:** [Football-Data.co.uk](https://www.football-data.co.uk) (Historical English Premier League data).
-   **Data Scope:** 5 seasons of match statistics (2020/2021 - 2024/2025).
-   **Features Extracted:** Match dates, teams, full-time results, goals scored/conceded, and pre-match betting odds (Bet365).

**Methodology & Training:**
-   **Data Engineering:** Built a robust ETL pipeline using `pandas` to clean raw CSV data, handle missing values, and perform time-series feature engineering.
-   **Feature Engineering:**
    -   **Rolling Statistics:** Calculated "Recent Form" features, specifically **Points earned in last 5 games** and **Goal Difference in last 5 games** for both home and away teams, to capture temporal performance trends.
    -   **Categorical Encoding:** Applied `LabelEncoder` to transform team names into numerical features for model consumption.
-   **Machine Learning Models:**
    -   **Classification:** Trained a **Random Forest Classifier** (`scikit-learn`) to predict the categorical match outcome (Win/Draw/Loss).
    -   **Regression:** Trained a **Random Forest Regressor** to predict the continuous variable of Total Goals.
    -   **Validation:** Employed `train_test_split` validation to evaluate model accuracy (Classification) and Mean Absolute Error (Regression).
-   **Visualization:** Integrated `matplotlib` and `seaborn` to generate confusion matrices and residual plots for model performance auditing.

**Prediction Interface:**
-   **CLI Application:** Developed a Python command-line tool that accepts two team names and current betting odds as input.
-   **Automated Lookup:** The system automatically queries the historical database to retrieve the latest form statistics (Points/GD) for the specified teams to enhance prediction accuracy without manual user input.

**Tech Stack:**
Python, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib, Unittest.
