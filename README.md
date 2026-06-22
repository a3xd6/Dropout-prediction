# Student Dropout Risk Prediction

A Flask web application that predicts the risk of student dropout using machine learning. Built on the [UCI Dataset #697 — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).

## Features

- Predict whether a student is at risk of dropping out based on academic and demographic inputs
- Risk levels: Low / Medium / High with probability score
- Analytics dashboard with model comparison charts and feature importance
- Trained with XGBoost and scikit-learn; best model saved and served via Flask

## Project Structure

```
project/
├── app.py              # Flask application
├── notebook.ipynb      # Data exploration, training, and evaluation
├── model.pkl           # Saved model package (model + scaler + features)
├── requirements.txt    # Python dependencies
├── static/
│   ├── style.css
│   └── charts/         # Generated chart images
└── templates/
    ├── index.html      # Input form
    ├── result.html     # Prediction result
    └── analytics.html  # Model analytics dashboard
```

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Train the model**

Open and run `notebook.ipynb` from top to bottom. This will:
- Download the UCI dataset
- Train and evaluate multiple models
- Save `model.pkl` and the charts under `static/charts/`

**3. Run the app**

```bash
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Input Features

| Field | Description | Scale |
|---|---|---|
| Admission Grade | Entry exam score | 0 – 100 % |
| Semester 1 & 2 GPA | Academic performance | 0 – 4.0 |
| Courses Approved | Units passed per semester | 0 – 10 |
| Age | Student age at enrollment | — |
| Scholarship | Has scholarship? | Yes / No |
| Tuition Up to Date | Fees paid on time? | Yes / No |
| Debtor | Has outstanding debt? | Yes / No |
| Gender | — | Male / Female |

## Tech Stack

- **Backend:** Python, Flask
- **ML:** scikit-learn, XGBoost
- **Data:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Dataset:** UCI ML Repository (`ucimlrepo`)
