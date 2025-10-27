import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

def prepare_classification_data(df: pd.DataFrame, student_only: bool = False) -> pd.DataFrame:
    """
    Prepare data for sleep disorder classification.
    
    Note: The original dataset does not contain 'Student' as an occupation.
    For academic purposes, we treat the entire cohort as a proxy for student-like
    sleep and stress patterns, as described in the project's business understanding.
    """
    df = df.copy()
    df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')
    
    if student_only:
        # Warning: This will return 0 rows
        df = df[df['Occupation'] == 'Student']
        print(f"⚠️ Filtered to {len(df)} students (likely 0).")
    else:
        print("ℹ️ Using full dataset as proxy for student wellness modeling.")
    
    return df

def build_classifier_pipeline(df: pd.DataFrame):
    """
    Build and train a Random Forest classifier to predict Sleep Disorder.
    Returns: trained model, test report, and feature names
    """
    # Define features
    numerical_features = [
        'Age', 'Sleep Duration', 'Quality of Sleep',
        'Physical Activity Level', 'Stress Level',
        'Heart Rate', 'Daily Steps'
    ]
    categorical_features = ['BMI Category', 'Gender']  # Add if available

    # Prepare X and y
    X = df[numerical_features + categorical_features].copy()
    y = df['Sleep Disorder']

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numerical_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )

    # Full pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, stratify=y_encoded, random_state=42
    )

    # Fit
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Feature importance (only if preprocessor is fitted)
    feature_names = (
        numerical_features +
        list(pipeline.named_steps['preprocessor']
             .named_transformers_['cat']
             .get_feature_names_out(categorical_features))
    )
    importances = pipeline.named_steps['classifier'].feature_importances_

    return pipeline, report, cm, feature_names, importances, le

def save_model_and_report(pipeline, report, feature_names, importances, le, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model
    joblib.dump(pipeline, os.path.join(output_dir, "sleep_disorder_classifier.pkl"))
    
    # Save feature importance
    fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    fi_df = fi_df.sort_values('importance', ascending=False)
    fi_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)
    
    # Save classification report
    report_df = pd.DataFrame(report).T
    report_df.to_csv(os.path.join(output_dir, "classification_report.csv"))
    
    print("✅ Supervised model and artifacts saved to", output_dir)
    return fi_df