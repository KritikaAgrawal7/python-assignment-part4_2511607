# ============================================================
# ASSIGNMENT PART 4: DATA VISUALIZATION & MACHINE LEARNING
# ============================================================

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("students.csv")

print("=== TASK 1: DATA EXPLORATION WITH PANDAS ===\n")

# -----------------------------
# TASK 1: DATA EXPLORATION
# -----------------------------

# 1. First 5 rows
print("First 5 Rows:")
print(df.head(), "\n")

# 2. Shape and dtypes
print("Dataset Shape:")
print(df.shape, "\n")

print("Data Types:")
print(df.dtypes, "\n")

# 3. Summary statistics
print("Summary Statistics:")
print(df.describe(), "\n")

# 4. Count passed / failed
print("Pass / Fail Count:")
print(df["passed"].value_counts(), "\n")

# 5. Average score per subject for passed vs failed
subject_cols = ['math', 'science', 'english', 'history', 'pe']

passed_avg = df[df['passed'] == 1][subject_cols].mean()
failed_avg = df[df['passed'] == 0][subject_cols].mean()

print("Average Scores for Passed Students:")
print(passed_avg, "\n")

print("Average Scores for Failed Students:")
print(failed_avg, "\n")

# 6. Student with highest overall average
df["overall_avg"] = df[subject_cols].mean(axis=1)

top_student = df.loc[df["overall_avg"].idxmax()]

print("Student with Highest Overall Average:")
print(f"{top_student['name']} with average score {top_student['overall_avg']:.2f}\n")

# -----------------------------
# TASK 2: DATA VISUALIZATION WITH MATPLOTLIB
# -----------------------------
print("=== TASK 2: DATA VISUALIZATION WITH MATPLOTLIB ===\n")

# Required avg_score column
df["avg_score"] = df[subject_cols].mean(axis=1)

# 1. BAR CHART - Average score per subject
avg_subject_scores = df[subject_cols].mean()

plt.figure(figsize=(8, 5))
plt.bar(avg_subject_scores.index, avg_subject_scores.values)
plt.title("Average Score per Subject")
plt.xlabel("Subjects")
plt.ylabel("Average Score")
plt.tight_layout()
plt.savefig("plot1_bar.png")
plt.show()

# 2. HISTOGRAM - Math score distribution
math_mean = df["math"].mean()

plt.figure(figsize=(8, 5))
plt.hist(df["math"], bins=5, edgecolor='black')
plt.axvline(math_mean, linestyle='dashed', linewidth=2, label=f"Mean = {math_mean:.2f}")
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("plot2_hist.png")
plt.show()

# 3. SCATTER PLOT - Study hours vs avg_score
pass_df = df[df["passed"] == 1]
fail_df = df[df["passed"] == 0]

plt.figure(figsize=(8, 5))
plt.scatter(pass_df["study_hours_per_day"], pass_df["avg_score"], label="Pass")
plt.scatter(fail_df["study_hours_per_day"], fail_df["avg_score"], label="Fail")
plt.title("Study Hours vs Average Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("plot3_scatter.png")
plt.show()

# 4. BOX PLOT - Attendance of pass vs fail
pass_attendance = df[df["passed"] == 1]["attendance_pct"].tolist()
fail_attendance = df[df["passed"] == 0]["attendance_pct"].tolist()

plt.figure(figsize=(8, 5))
plt.boxplot([pass_attendance, fail_attendance], labels=["Pass", "Fail"])
plt.title("Attendance Percentage: Pass vs Fail")
plt.ylabel("Attendance %")
plt.tight_layout()
plt.savefig("plot4_box.png")
plt.show()

# 5. LINE PLOT - Math and Science score for each student
plt.figure(figsize=(10, 5))
plt.plot(df["name"], df["math"], marker='o', label="Math")
plt.plot(df["name"], df["science"], marker='s', label="Science")
plt.title("Math and Science Scores by Student")
plt.xlabel("Student Name")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("plot5_line.png")
plt.show()

# -----------------------------
# TASK 3: DATA VISUALIZATION WITH SEABORN
# -----------------------------
print("=== TASK 3: DATA VISUALIZATION WITH SEABORN ===\n")

# 1. Seaborn bar plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

sns.barplot(data=df, x="passed", y="math", ax=ax1)
ax1.set_title("Average Math Score by Pass/Fail")
ax1.set_xlabel("Passed (1=Yes, 0=No)")
ax1.set_ylabel("Math Score")

sns.barplot(data=df, x="passed", y="science", ax=ax2)
ax2.set_title("Average Science Score by Pass/Fail")
ax2.set_xlabel("Passed (1=Yes, 0=No)")
ax2.set_ylabel("Science Score")

plt.tight_layout()
plt.savefig("plot6_seaborn_bar.png")
plt.show()

# 2. Seaborn scatter plot with regression lines
plt.figure(figsize=(8, 5))

sns.scatterplot(data=df, x="attendance_pct", y="avg_score", hue="passed")

sns.regplot(
    data=df[df["passed"] == 1],
    x="attendance_pct",
    y="avg_score",
    scatter=False,
    label="Pass Trend"
)

sns.regplot(
    data=df[df["passed"] == 0],
    x="attendance_pct",
    y="avg_score",
    scatter=False,
    label="Fail Trend"
)

plt.title("Attendance % vs Average Score")
plt.xlabel("Attendance Percentage")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("plot7_seaborn_scatter.png")
plt.show()

# -----------------------------
# TASK 3: DATA VISUALIZATION WITH SEABORN
# -----------------------------
print("=== TASK 3: DATA VISUALIZATION WITH SEABORN ===\n")

# 1. Seaborn bar plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

sns.barplot(data=df, x="passed", y="math", ax=ax1)
ax1.set_title("Average Math Score by Pass/Fail")
ax1.set_xlabel("Passed (1=Yes, 0=No)")
ax1.set_ylabel("Math Score")

sns.barplot(data=df, x="passed", y="science", ax=ax2)
ax2.set_title("Average Science Score by Pass/Fail")
ax2.set_xlabel("Passed (1=Yes, 0=No)")
ax2.set_ylabel("Science Score")

plt.tight_layout()
plt.savefig("plot6_seaborn_bar.png")
plt.show()

# 2. Seaborn scatter plot with regression lines
plt.figure(figsize=(8, 5))

sns.scatterplot(data=df, x="attendance_pct", y="avg_score", hue="passed")

sns.regplot(
    data=df[df["passed"] == 1],
    x="attendance_pct",
    y="avg_score",
    scatter=False,
    label="Pass Trend"
)

sns.regplot(
    data=df[df["passed"] == 0],
    x="attendance_pct",
    y="avg_score",
    scatter=False,
    label="Fail Trend"
)

plt.title("Attendance % vs Average Score")
plt.xlabel("Attendance Percentage")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("plot7_seaborn_scatter.png")
plt.show()

# -----------------------------
# TASK 4: MACHINE LEARNING
# -----------------------------
print("=== TASK 4: MACHINE LEARNING WITH SCIKIT-LEARN ===\n")

# Features and target
X = df[['math', 'science', 'english', 'history', 'pe', 'attendance_pct', 'study_hours_per_day']]
y = df['passed']

# Keep original names using index later
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Training accuracy
train_preds = model.predict(X_train_scaled)
train_acc = accuracy_score(y_train, train_preds)

print(f"Training Accuracy: {train_acc:.2f}\n")

# Test accuracy
test_preds = model.predict(X_test_scaled)
test_acc = accuracy_score(y_test, test_preds)

print(f"Test Accuracy: {test_acc:.2f}\n")

# Student-by-student prediction results
print("Test Set Predictions:")
student_names = df.loc[X_test.index, "name"]

for name, actual, pred in zip(student_names, y_test, test_preds):
    result = "CORRECT" if actual == pred else "WRONG"
    print(f"{name}: Actual = {actual}, Predicted = {pred} --> {result}")

print()

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
print("Feature Importance (Logistic Regression Coefficients):")

coefficients = model.coef_[0]
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": coefficients
})

feature_importance["Abs_Coefficient"] = feature_importance["Coefficient"].abs()
feature_importance = feature_importance.sort_values(by="Abs_Coefficient", ascending=False)

print(feature_importance[["Feature", "Coefficient"]], "\n")

# Horizontal bar chart for coefficients
colors = ['green' if coef > 0 else 'red' for coef in feature_importance["Coefficient"]]

plt.figure(figsize=(9, 5))
plt.barh(feature_importance["Feature"], feature_importance["Coefficient"], color=colors)
plt.title("Feature Importance (Logistic Regression Coefficients)")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# -----------------------------
# BONUS: PREDICT A NEW STUDENT
# -----------------------------
print("=== BONUS: PREDICT A NEW STUDENT ===\n")

new_student = [[75, 70, 68, 65, 80, 82, 3.2]]  # same order as X columns

new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)[0]
probabilities = model.predict_proba(new_student_scaled)[0]

print("New Student Data:")
print(new_student)

if prediction == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

print(f"Probability of Fail: {probabilities[0]:.2f}")
print(f"Probability of Pass: {probabilities[1]:.2f}")

