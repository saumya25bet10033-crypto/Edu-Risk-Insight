"""Create data/sample_students.csv: 400 simulated, anonymous students.

Run:  python data/generate_sample_data.py
Two hidden traits (aptitude, engagement) drive every column, so the features
are realistically correlated. At_Risk = 1 when the final exam score is below 40.
Final_Exam is saved for reference but must NOT be used as a model feature.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 400
aptitude = rng.normal(0, 1, n)
engage = rng.normal(0, 1, n)


def clip(x, lo, hi):
    return np.clip(x, lo, hi)


df = pd.DataFrame({
    "Student_ID": [f"S{i:04d}" for i in range(1, n + 1)],
    "Attendance": clip(76 + 9 * engage + rng.normal(0, 6, n), 30, 100).round(1),
    "Study_Hours": clip(10 + 3.5 * engage + rng.normal(0, 2, n), 0, 30).round(1),
    "LMS_Logins": clip(np.round(12 + 5 * engage + rng.normal(0, 3, n)), 0, 40),
    "Forum_Posts": rng.poisson(np.maximum(0.3, 3 + 1.5 * engage)),
    "Assignment_Avg": clip(66 + 10 * aptitude + 6 * engage + rng.normal(0, 7, n), 0, 100).round(1),
    "Quiz_Avg": clip(60 + 11 * aptitude + 5 * engage + rng.normal(0, 8, n), 0, 100).round(1),
    "Midterm_Marks": clip(58 + 13 * aptitude + 6 * engage + rng.normal(0, 9, n), 0, 100).round(1),
    "Previous_GPA": clip(6.5 + 1.0 * aptitude + 0.3 * engage + rng.normal(0, 0.5, n), 3, 10).round(2),
})
final = clip(55 + 14 * aptitude + 7 * engage + rng.normal(0, 8, n), 0, 100)
df["Final_Exam"] = final.round(1)
df["At_Risk"] = (final < 40).astype(int)

out = Path(__file__).parent / "sample_students.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} students to {out}")
print("At-risk students:", int(df.At_Risk.sum()), f"({df.At_Risk.mean():.1%})")
