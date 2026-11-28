# EduRisk Insight

**Student Early-Warning & Learner Profiling System**

A Python and Streamlit web app that predicts which students are at risk of failing, explains why, suggests support actions, and groups learners into behaviour profiles. It is an Educational Data Mining and Learning Analytics project built around classification and clustering.

---

## Aim

To identify students at risk of failing early in a course, explain the factors behind each prediction, and group learners into behaviour profiles so teachers can offer timely support.

---

## Features

| Area | What it does |
|---|---|
| Data input | Upload a CSV or use the built-in sample of 400 simulated students |
| Data cleaning | Removes duplicates and invalid outcomes, fills missing values with the median, shows a data-quality report |
| Leakage guard | Columns such as `Final_Exam` or `Final_Result` are not offered as features, because they reveal the outcome |
| Exploration | Class balance, feature distributions by risk group, correlation heatmap |
| Models | Logistic Regression, Decision Tree and Random Forest compared on accuracy, precision, recall, F1, ROC AUC and cross-validated F1 |
| Model insight | Confusion matrices, ROC curves, feature importance, logistic-regression coefficients |
| Clustering | K-Means learner profiles with an elbow and silhouette chart and a PCA plot |
| Predict a student | Risk probability, risk level, the factors driving it, and rule-based support advice |
| Watchlist | Students ranked by risk, filterable and downloadable as CSV |

---

## Results on the sample data

Test set of 100 simulated students (21 at risk), trained on 300:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.82 | 0.54 | 0.91 | 0.68 | 0.92 |
| Decision Tree | 0.80 | 0.52 | 0.81 | 0.63 | 0.87 |
| Random Forest | 0.83 | 0.57 | 0.81 | 0.67 | 0.91 |

The sample data is simulated, so these numbers show that the pipeline works and are **not** findings about real students. Values can differ slightly between library versions.

---

## Tech stack

- **Frontend:** Streamlit
- **Backend:** Python, Pandas, NumPy
- **Machine learning:** scikit-learn
- **Charts:** Matplotlib, Seaborn
- **Testing:** pytest

---

## Project structure

```
EduRisk-Insight/
├── app.py                      Streamlit frontend
├── backend/
│   ├── data_processing.py      load, clean, leakage check
│   ├── models.py               train and compare classifiers
│   ├── risk.py                 risk scoring, explanations, advice rules
│   └── clustering.py           K-Means, PCA, cluster profiles
├── visualizations/
│   └── charts.py               all figures
├── data/
│   ├── sample_students.csv     simulated dataset (400 students)
│   └── generate_sample_data.py script that created the sample data
├── tests/
│   └── test_backend.py         unit tests
├── run_app.bat                 Windows one-click launcher
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

You need Python 3.10 or newer and VS Code (or any terminal).

```bash
# 1. Get the project
git clone <your-repository-url>
cd EduRisk-Insight

# 2. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install the libraries
python -m pip install -r requirements.txt
```

Or install the libraries directly:

```bash
python -m pip install streamlit pandas numpy matplotlib seaborn scikit-learn pytest
```

## Run the app

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** in your browser if it does not open by itself. Stop the app with `Ctrl+C` in the terminal. On Windows you can also double-click `run_app.bat`.

> Always start the app with the command above. Running `app.py` with an editor's play button shows "missing ScriptRunContext" warnings and does not open the website.

## Run the tests

```bash
python -m pytest -q
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised, or an installer window opens | Use `py` instead of `python` in the commands |
| `File does not exist: app.py` | The terminal is in the wrong folder. Use `cd` to go into the folder that contains `app.py` |
| `No module named ...` | Run the pip install command again, using the same Python you run the app with |
| Page does not open | Type `http://localhost:8501` into the browser address bar |

---

## CSV format

| Column | Required | Description |
|---|---|---|
| `Student_ID` | Yes | Anonymous identifier, for example `S0001` |
| `At_Risk` | Yes | `1` = at risk (for example fails the course), `0` = not at risk |
| `Attendance` | No | Attendance percentage |
| `Study_Hours` | No | Weekly study hours |
| `LMS_Logins` | No | Weekly learning-platform logins |
| `Forum_Posts` | No | Discussion forum posts |
| `Assignment_Avg` | No | Average assignment marks |
| `Quiz_Avg` | No | Average quiz marks |
| `Midterm_Marks` | No | Midterm marks |
| `Previous_GPA` | No | GPA from earlier terms |

Any other numeric columns are also used as features. The support-advice rules look for the column names above. Use anonymous IDs only and do not upload names or other personal data.

---

## Responsible use

- Predictions are probabilities, not facts, and can be wrong.
- Use the watchlist to offer help early, never to label or penalise students.
- Keep a human in the loop and check results for fairness before real use.
- The support-advice thresholds are examples and should be tuned by teachers.

---

## Author

Saumya Kumari, B.Tech CSE (Ed-Tech), VIT Bhopal
