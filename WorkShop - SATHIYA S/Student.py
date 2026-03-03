# ==========================================================
#  Student Placement Prediction System
# ==========================================================

# 1️ Import Necessary Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================================
# 2️ Load Dataset
# ==========================================================

data = pd.read_csv("Placement_Data_Full_Class.csv")

print("First 5 rows of dataset:")
print(data.head())

# ==========================================================
# 3️ Data Cleaning
# ==========================================================

# Drop unnecessary columns
data = data.drop(['sl_no', 'salary'], axis=1)

# Convert Target Variable
data['status'] = data['status'].map({'Placed': 1, 'Not Placed': 0})

# ==========================================================
# 4️ Encode Categorical Variables
# ==========================================================

data = pd.get_dummies(data, drop_first=True)

print("\nAfter Encoding:")
print(data.head())

# ==========================================================
# 5️ Separate Features and Target
# ==========================================================

X = data.drop('status', axis=1)
y = data['status']

# ==========================================================
# 6️ Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================================
# 7️ Logistic Regression Model
# ==========================================================

log_model = LogisticRegression(max_iter=2000)
log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)

print("\n Logistic Regression Results")
print("Accuracy:", log_acc)
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))

# ==========================================================
# 8️ Decision Tree Model
# ==========================================================

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)

print("\n Decision Tree Results")
print("Accuracy:", dt_acc)
print("Confusion Matrix:\n", confusion_matrix(y_test, dt_pred))

# ==========================================================
# 9️ Accuracy Comparison Chart
# ==========================================================

models = ['Logistic Regression', 'Decision Tree']
accuracies = [log_acc, dt_acc]

plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()

# ==========================================================
# 10 Feature Importance (Decision Tree)
# ==========================================================

print("\n Feature Importance (Decision Tree)")
importance = pd.Series(dt_model.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))

# ==========================================================
# 11 Manual Student Prediction
# ==========================================================

print("\n===== Manual Student Prediction =====")

ssc = float(input("Enter SSC Percentage (10th): "))
hsc = float(input("Enter HSC Percentage (12th): "))
degree = float(input("Enter Degree Percentage: "))
etest = float(input("Enter Employability Test Percentage: "))
mba = float(input("Enter MBA Percentage: "))

# Create empty dataframe with same columns as training data
input_data = pd.DataFrame(0, index=[0], columns=X.columns)

# Fill numeric fields
if 'ssc_p' in input_data.columns:
    input_data['ssc_p'] = ssc
if 'hsc_p' in input_data.columns:
    input_data['hsc_p'] = hsc
if 'degree_p' in input_data.columns:
    input_data['degree_p'] = degree
if 'etest_p' in input_data.columns:
    input_data['etest_p'] = etest
if 'mba_p' in input_data.columns:
    input_data['mba_p'] = mba

# Predict using Logistic Regression
prediction = log_model.predict(input_data)

if prediction[0] == 1:
    print("\n Prediction: Student is likely to be Placed ")
else:
    print("\n⚠ Prediction: Student is likely NOT Placed ")