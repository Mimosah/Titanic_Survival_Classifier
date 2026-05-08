# Titanic Survival Classifier 🚢

> A machine learning classification project comparing Logistic Regression, Random Forest, and XGBoost to predict passenger survival on the Titanic.

---

## Overview

This project applies supervised machine learning to the classic Titanic dataset to predict whether a passenger survived the disaster. It follows a full ML pipeline: data exploration, feature engineering, model training, evaluation, and comparison — culminating in the identification of the best-performing model.

---

## Academic Context

| | |
|---|---|
| **Institution** | George Washington University |
| **Course** | Introduction to Machine Learning |
| **Term** | Fall 2024 |
| **Author** | Mimosa Chapananga |

---

## Project Structure

```
titanic-survival-classifier/
├── notebooks/
│   └── Mimosa_Chapananga_Titanic_Survival_Classifier_Fall_2024.ipynb
├── README.md
└── requirements.txt
```

---

## Dataset

**Source:** [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)

A combined version of the Titanic dataset hosted on GitHub, containing passenger demographics, ticket information, and survival labels.

| Feature | Description |
|---|---|
| `pclass` | Passenger class (1st, 2nd, 3rd) |
| `gender` | Passenger gender |
| `age` | Age in years (imputed by class/gender median) |
| `sibsp` | Number of siblings/spouses aboard |
| `parch` | Number of parents/children aboard |
| `fare` | Ticket fare |
| `embarked` | Port of embarkation (C, Q, S) |
| `survived` | **Target** — 0 = Did not survive, 1 = Survived |

---

## Methodology

### Part 1 — Data Processing

- **Explored** distributions, correlations, and class imbalances with Seaborn and Matplotlib visualizations
- **Handled missing values**: age imputed by passenger class & gender median; embarked by mode; fare by class median; cabin dropped (too many nulls)
- **Encoded** gender ordinally and embarked port with one-hot encoding
- **Scaled** numerical features (`age`, `fare`, `sibsp`, `parch`) using `StandardScaler`
- **Split** into 80/20 train/test sets with `stratify=y` and `random_state=42`

### Part 2 — Benchmark Models

Three classifiers were trained with default hyperparameters:

| Model | Library |
|---|---|
| Logistic Regression | `sklearn.linear_model` |
| Random Forest | `sklearn.ensemble` |
| XGBoost | `xgboost` |

Each model was evaluated using:
- Classification report (precision, recall, F1-score)
- ROC AUC score
- Confusion matrix heatmap

### Part 3 — Best Model

Models were compared by ROC AUC score. **Logistic Regression** achieved the best benchmark performance, indicating that the relationships in the Titanic dataset are largely linear in nature.

---

## Results

| Model | Accuracy | ROC AUC |
|---|---|---|
| Logistic Regression | ~80% | **Best** |
| Random Forest | Competitive | Slightly lower |
| XGBoost | Competitive | Slightly lower |

### Key Findings

- **Gender** was the strongest predictor of survival — female passengers had significantly higher survival rates
- **Passenger class** was the second most important feature — 1st class passengers survived at much higher rates
- **Fare** and **age** also contributed meaningfully to predictions
- Logistic Regression's strong performance confirms the dataset's linear separability for the most important features

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/Mimosah/titanic-survival-classifier.git
cd titanic-survival-classifier

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook notebooks/Mimosa_Chapananga_Titanic_Survival_Classifier_Fall_2024.ipynb
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
jupyter
```

Or install via:

```bash
pip install -r requirements.txt
```

---

## Acknowledgements

Dataset sourced from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data). Project completed as part of coursework at George Washington University.
