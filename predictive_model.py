# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# Load Dataset
df = pd.read_csv("train.csv")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# Data Preprocessing

# Drop unnecessary columns
df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1, inplace=True)

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Encode categorical variables
encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])


# Features & Target
X = df.drop("Survived", axis=1)
y = df["Survived"]


# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# Logistic Regression
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

acc_lr = accuracy_score(y_test, pred_lr)

print("\n==============================")
print("Logistic Regression Accuracy")
print("==============================")
print(acc_lr)

print("\nClassification Report")
print(classification_report(y_test, pred_lr))

ConfusionMatrixDisplay.from_predictions(y_test, pred_lr)
plt.title("Logistic Regression - Confusion Matrix")
plt.show()

RocCurveDisplay.from_estimator(lr, X_test, y_test)
plt.title("Logistic Regression - ROC Curve")
plt.show()


# Decision Tree
dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

pred_dt = dt.predict(X_test)

acc_dt = accuracy_score(y_test, pred_dt)

print("\n==============================")
print("Decision Tree Accuracy")
print("==============================")
print(acc_dt)

print("\nClassification Report")
print(classification_report(y_test, pred_dt))

ConfusionMatrixDisplay.from_predictions(y_test, pred_dt)
plt.title("Decision Tree - Confusion Matrix")
plt.show()

RocCurveDisplay.from_estimator(dt, X_test, y_test)
plt.title("Decision Tree - ROC Curve")
plt.show()


# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

acc_rf = accuracy_score(y_test, pred_rf)

print("\n==============================")
print("Random Forest Accuracy")
print("==============================")
print(acc_rf)

print("\nClassification Report")
print(classification_report(y_test, pred_rf))

ConfusionMatrixDisplay.from_predictions(y_test, pred_rf)
plt.title("Random Forest - Confusion Matrix")
plt.show()

RocCurveDisplay.from_estimator(rf, X_test, y_test)
plt.title("Random Forest - ROC Curve")
plt.show()


# Accuracy Comparison
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        acc_lr,
        acc_dt,
        acc_rf
    ]
})

print("\n==============================")
print("Model Comparison")
print("==============================")
print(results)

# Plot Accuracy Comparison
plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["Accuracy"])
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.show()


# Best Model
best_model = results.loc[results["Accuracy"].idxmax()]

print("\n==============================")
print("Best Model")
print("==============================")
print("Model :", best_model["Model"])
print("Accuracy :", round(best_model["Accuracy"] * 100, 2), "%")
print("==============================")