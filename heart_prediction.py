import joblib
import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score


def build_model():
    # Load dataset
    data = pd.read_csv("heart_disease_uci.csv")

    # Remove missing values
    data = data.dropna()

    # Features and target
    X = data.drop("num", axis=1)

    # Remove id column if present
    if "id" in X.columns:
        X = X.drop("id", axis=1)

    # Binary Target
    # 0 = No Disease
    # 1 = Disease
    y = data["num"]
    y = y.apply(lambda x: 0 if x == 0 else 1)

    # Convert categorical columns
    X = pd.get_dummies(X)

    # Save column names
    model_columns = X.columns.tolist()

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1
    )

    # Random Forest Model
    model = RandomForestClassifier(n_estimators=100, random_state=1)

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Accuracy Score
    accuracy = accuracy_score(y_test, y_pred)

    # F1 Score
    f1 = f1_score(y_test, y_pred)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    # Print Results
    print("\n========== MODEL PERFORMANCE ==========\n")
    print("Accuracy Score:")
    print(accuracy)
    print("\nF1 Score:")
    print(f1)
    print("\nConfusion Matrix:")
    print(cm)
    print("\n=======================================\n")

    # Save model and columns
    joblib.dump(model, "heart_model.pkl")
    joblib.dump(model_columns, "model_columns.pkl")


def run_gui():
    # Load saved files
    model = joblib.load("heart_model.pkl")
    model_columns = joblib.load("model_columns.pkl")

    def predict_heart_disease():
        try:
            input_data = {
                "age": float(entry_age.get()),
                "sex": entry_sex.get(),
                "cp": entry_cp.get(),
                "trestbps": float(entry_trestbps.get()),
                "chol": float(entry_chol.get()),
                "fbs": entry_fbs.get(),
                "restecg": entry_restecg.get(),
                "thalach": float(entry_thalach.get()),
                "exang": entry_exang.get(),
                "oldpeak": float(entry_oldpeak.get()),
                "slope": entry_slope.get(),
                "ca": float(entry_ca.get()),
                "thal": entry_thal.get()
            }

            # Convert to DataFrame
            input_df = pd.DataFrame([input_data])

            # Convert categorical data
            input_df = pd.get_dummies(input_df)

            # Match columns with training data
            input_df = input_df.reindex(
                columns=model_columns, fill_value=0
            )

            # Prediction
            prediction = model.predict(input_df)[0]

            if prediction == 1:
                result = "Heart Disease Detected"
            else:
                result = "No Heart Disease"

            messagebox.showinfo("Prediction Result", result)

        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid values.")

    # GUI Window
    root = tk.Tk()
    root.title("Heart Disease Prediction")
    root.geometry("550x750")
    root.resizable(False, False)

    tk.Label(
        root,
        text="Heart Disease Prediction System",
        font=("Arial", 16, "bold")
    ).grid(row=0, column=0, columnspan=2, pady=15)

    labels = [
        "Age", "Sex (Male/Female)", "Chest Pain Type",
        "Resting Blood Pressure", "Cholesterol",
        "Fasting Blood Sugar (True/False)", "Rest ECG",
        "Maximum Heart Rate", "Exercise Angina (True/False)",
        "Oldpeak", "Slope", "CA", "Thal"
    ]

    entries = []
    for i, label in enumerate(labels):
        tk.Label(root, text=label).grid(
            row=i+1, column=0, padx=10, pady=8, sticky="w"
        )
        entry = tk.Entry(root, width=25)
        entry.grid(row=i+1, column=1, padx=10, pady=8)
        entries.append(entry)

    (entry_age, entry_sex, entry_cp, entry_trestbps, entry_chol,
     entry_fbs, entry_restecg, entry_thalach, entry_exang,
     entry_oldpeak, entry_slope, entry_ca, entry_thal) = entries

    tk.Button(
        root, text="Predict Heart Disease",
        width=24, bg="lightblue",
        command=predict_heart_disease
    ).grid(row=15, column=0, columnspan=2, pady=25)

    root.mainloop()


if __name__ == "__main__":
    build_model()
    run_gui()
