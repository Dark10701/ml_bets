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
4.  **Predict**: Run `python src/predict.py <HomeTeam> <AwayTeam>`

## Testing

To run the automated tests:
```bash
python tests/test_project.py
```
