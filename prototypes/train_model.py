import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import os
import joblib

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

def main():
    dataset_path = "Students suspicious behaviors detection dataset_V1.csv"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return

    print("Loading dataset...")
    df = pd.read_csv(dataset_path)

    print("Preprocessing data...")
    # Separate features and target
    X = df.drop('label', axis=1)
    y = df['label']

    # Handle categorical variables (head_pose, gaze_direction)
    # Using pandas get_dummies for one-hot encoding
    X = pd.get_dummies(X, columns=['head_pose', 'gaze_direction'], drop_first=True)

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")

    # 1. Random Forest Classifier
    print("\n--- Training Random Forest Classifier ---")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_train)
    rf_preds = rf_clf.predict(X_test)
    
    print("Random Forest Results:")
    print(f"Accuracy:  {accuracy_score(y_test, rf_preds):.4f}")
    print(f"Precision: {precision_score(y_test, rf_preds):.4f}")
    print(f"Recall:    {recall_score(y_test, rf_preds):.4f}")
    print("\nClassification Report (Random Forest):")
    print(classification_report(y_test, rf_preds))

    # Save the trained model and feature columns
    joblib.dump(rf_clf, "models/rf_model.pkl")
    joblib.dump(list(X.columns), "models/model_columns.pkl")
    print("\nModel saved as 'rf_model.pkl'")

    # 2. XGBoost Classifier
    if XGB_AVAILABLE:
        print("\n--- Training XGBoost Classifier ---")
        xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        xgb_clf.fit(X_train, y_train)
        xgb_preds = xgb_clf.predict(X_test)
        
        print("XGBoost Results:")
        print(f"Accuracy:  {accuracy_score(y_test, xgb_preds):.4f}")
        print(f"Precision: {precision_score(y_test, xgb_preds):.4f}")
        print(f"Recall:    {recall_score(y_test, xgb_preds):.4f}")
        print("\nClassification Report (XGBoost):")
        print(classification_report(y_test, xgb_preds))
    else:
        print("\n--- XGBoost not installed. Skipping XGBoost model training. ---")
        print("To run XGBoost, install it using: pip install xgboost")

if __name__ == "__main__":
    main()
