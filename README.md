# 🏎️ F1 StrategyLab
### Machine Learning-Based Lap Time Prediction and Pit Stop Strategy Optimization

Machine Learning-Based Lap Time Prediction and Pit Stop Strategy Optimization using Formula 1 race data.

The project combines Python, data analysis, machine learning, and an interactive Streamlit dashboard to explore how tyre conditions and race information can influence race strategy.

---

## 🎯 Project Objectives

- Collect and analyse Formula 1 race data.
- Explore the relationship between tyre age and lap times.
- Build machine learning models to predict lap times.
- Compare Linear Regression and Random Forest models.
- Experiment with training on multiple races.
- Simulate different pit-stop strategies.
- Display strategy comparisons through an interactive dashboard.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Scikit-learn | Machine learning |
| FastF1-compatible data source (`tif1`) | Race data collection |
| Joblib | Model saving and loading |
| Streamlit | Interactive dashboard |
| Plotly | Interactive charts |

---

## 📂 Project Structure

```text
F1_StrategyLab/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── random_forest_model.pkl
│   └── multi_race_model.pkl
│
├── src/
│   ├── load_race.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── predict_lap.py
│   ├── simulator.py
│   ├── load_validation_race.py
│   ├── preprocess_validation.py
│   ├── test_validation.py
│   ├── multi_race_training.py
│   ├── test_multi_race_model.py
│   ├── load_third_race.py
│   ├── preprocess_third_race.py
│   ├── test_third_race.py
│   └── diagnose_australia.py
│
├── requirements.txt
└── README.md
```

---

## 📊 Data and Features

The project experiments with three 2024 Formula 1 race datasets:

- Bahrain Grand Prix
- Saudi Arabian Grand Prix
- Australian Grand Prix

The model uses the following features:

- TyreLife
- Compound
- LapNumber
- Stint
- TrackTemp
- Driver
- Team

**Target variable:** LapTimeSeconds

---

## 🤖 Machine Learning

Two regression algorithms were explored:

1. Linear Regression
2. Random Forest Regression

A preprocessing pipeline handles missing values and categorical variables using imputation and one-hot encoding.

### Initial Bahrain model results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.522 s | 1.280 s | 0.544 |
| Random Forest | 0.339 s | 0.643 s | 0.885 |

### Multi-race model experiment

The model was trained using combined Bahrain and Saudi Arabian race data.

| Metric | Result |
|---|---:|
| Total laps | 1,904 |
| Training laps | 1,523 |
| Testing laps | 381 |
| MAE | 0.413 s |
| RMSE | 1.000 s |
| R² | 0.955 |

**Evaluation note:** The multi-race experiment used a random train-test split of the combined Bahrain and Saudi Arabian datasets. Since laps from both races were represented in the training and testing sets, these results measure performance on a mixed-race holdout, not generalisation to a completely unseen circuit. The Australian Grand Prix dataset was reserved for a separate validation experiment.
