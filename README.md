# 🏎️ F1 StrategyLab
### Machine Learning-Based Lap Time Prediction and Pit Stop Strategy Optimization

F1 StrategyLab is a machine learning project that explores Formula 1 lap-time prediction and pit-stop strategy optimization using historical race data.

The project combines Python, data analysis, machine learning, and an interactive Streamlit dashboard to investigate how tyre conditions and race information influence predicted lap times and race strategies.

---

## 🎯 Project Objectives

- Collect and analyse Formula 1 race data.
- Explore the relationship between tyre age and lap times.
- Build machine learning models to predict lap times.
- Compare Linear Regression and Random Forest models.
- Experiment with training on multiple races.
- Evaluate model performance on an unseen circuit.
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
├── .gitignore
└── README.md
```

---

## 📊 Data and Features

The project uses three 2024 Formula 1 race datasets:

- Bahrain Grand Prix
- Saudi Arabian Grand Prix
- Australian Grand Prix

### Model features

- TyreLife
- Compound
- LapNumber
- Stint
- TrackTemp
- Driver
- Team

**Target variable:** `LapTimeSeconds`

The datasets were cleaned and preprocessed before being used for model training and evaluation.

---

## 🤖 Machine Learning

Two regression algorithms were explored:

1. Linear Regression
2. Random Forest Regression

A preprocessing pipeline handles missing values and categorical variables using imputation and one-hot encoding.

### 1. Initial Bahrain model results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.522 s | 1.280 s | 0.544 |
| Random Forest | 0.339 s | 0.643 s | 0.885 |

The Random Forest model performed better than Linear Regression in the initial Bahrain experiment.

### 2. Multi-race model experiment

The model was trained using combined Bahrain and Saudi Arabian race data.

| Metric | Result |
|---|---:|
| Total laps | 1,904 |
| Training laps | 1,523 |
| Testing laps | 381 |
| MAE | 0.413 s |
| RMSE | 1.000 s |
| R² | 0.955 |

**Evaluation note:** The multi-race experiment used a random train-test split of the combined Bahrain and Saudi Arabian datasets. Since laps from both races were represented in the training and testing sets, these results measure performance on a mixed-race holdout, not generalisation to a completely unseen circuit.

### 3. Unseen-circuit validation: Australian Grand Prix

The multi-race model was evaluated on the Australian Grand Prix dataset, which was not included in its training data.

| Metric | Result |
|---|---:|
| Australian laps tested | 922 |
| MAE | 13.884 s |
| RMSE | 16.935 s |
| R² | -8.272 |

**Interpretation:**

The model performed poorly on the unseen Australian circuit.

The negative R² indicates that its predictions performed worse than a simple baseline that predicts the average actual lap time on this test dataset.

This experiment revealed that strong performance on a random mixed-race split does not necessarily translate into good generalisation to a completely unseen circuit.

---

## 🏁 Pit-Stop Strategy Simulation

The project includes a simplified strategy simulator that compares three hypothetical tyre strategies:

| Strategy | Tyre Sequence | Stint Lengths |
|---|---|---|
| Strategy A | Medium → Hard | 25 → 32 laps |
| Strategy B | Soft → Medium → Hard | 15 → 20 → 22 laps |
| Strategy C | Hard → Medium | 32 → 25 laps |

The simulator:

1. Loads the trained multi-race model.
2. Generates hypothetical lap-by-lap race conditions.
3. Predicts lap times for each strategy.
4. Adds an assumed pit-stop time loss of 22 seconds per stop.
5. Calculates estimated total race times.
6. Ranks strategies by predicted total time.

The results are saved as CSV files for further analysis.

---

## 📈 Interactive Dashboard

The Streamlit dashboard provides:

- Strategy comparison table.
- Best predicted strategy.
- Estimated total race time.
- Number of pit stops.
- Predicted lap-time visualisation.
- Tyre usage visualisation.
- CSV download of strategy results.

### Run the dashboard

From the project root, activate your virtual environment and run:

```bash
python -m streamlit run app/dashboard.py
```

---

## ⚠️ Limitations

This project is an educational machine learning prototype, not a professional Formula 1 race-strategy system.

Current limitations include:

- Poor generalisation to the unseen Australian circuit.
- Simplified tyre degradation assumptions.
- Fixed pit-stop time loss.
- Constant track temperature during simulation.
- No explicit modelling of traffic, safety cars, weather changes, or race incidents.
- Strategy predictions use a simplified hypothetical race scenario rather than a complete race simulation.

These limitations provide opportunities for future improvements.

---

## 🚀 Future Improvements

- Improve cross-circuit model generalisation.
- Investigate circuit-specific features and lap-time baselines.
- Improve tyre degradation modelling.
- Incorporate changing weather and track conditions.
- Model safety-car and traffic scenarios.
- Explore more realistic pit-stop optimisation techniques.

---

## 📌 Project Conclusion

F1 StrategyLab demonstrates an end-to-end machine learning workflow, from collecting and preprocessing race data to training regression models, evaluating their performance, and building an interactive strategy simulation dashboard.

An important finding was that a model achieving strong results on a random train-test split may still struggle when evaluated on an unseen circuit.

The project highlights the importance of proper validation, understanding model limitations, and building realistic assumptions into machine learning applications.

**Built as a learning project exploring Machine Learning, Data Analysis, and Formula 1 Strategy.**
