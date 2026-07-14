"""
Data Cleaning and Preprocessing Pipeline
Project: AI-Powered Student Mental Health Risk Assessment System
Dataset: Student Depression Dataset (Kaggle)

This script performs data cleaning, text standardization, invalid value detection,
feature scaling, categorical encoding, and stratified splitting. The final 
preprocessor pipeline is saved for reuse in the model training step.
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def setup_logging():
    """Configure professional logging for the Preprocessing process."""
    log_dir = os.path.join("reports", "eda")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "preprocessing.log"), mode="w")
        ]
    )
    return logging.getLogger("Preprocessing")


def ensure_directories(logger):
    """Create directory structure for processed data and models if they don't exist."""
    dirs = [
        os.path.join("dataset", "processed"),
        "model"
    ]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            logger.info(f"Created directory: {d}")


def load_raw_data(file_path, logger):
    """Load the raw student depression dataset."""
    logger.info(f"Loading raw dataset from {file_path}...")
    if not os.path.exists(file_path):
        logger.error(f"Raw dataset file not found at {file_path}")
        raise FileNotFoundError(f"Missing raw dataset: {file_path}")
        
    df = pd.read_csv(file_path)
    logger.info(f"Loaded raw dataset with shape: {df.shape}")
    return df


def clean_dataset(df, logger):
    """Perform data cleaning including deduplication, text standardization, and type casting."""
    logger.info("--- Starting Data Cleaning ---")
    
    # 1. Remove duplicate rows
    initial_rows = len(df)
    df = df.drop_duplicates()
    dedup_rows = len(df)
    duplicates_removed = initial_rows - dedup_rows
    logger.info(f"Duplicates removed: {duplicates_removed} (Remaining rows: {dedup_rows})")
    
    # 2. Text standardization for object/string columns
    # Standardize casing (lowercase) and remove leading/trailing whitespace.
    # Preserve missing values (NaNs) so the Imputer can handle them.
    text_cols = df.select_dtypes(include=["object"]).columns.tolist()
    logger.info(f"Standardizing text fields: {text_cols}")
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
        # Convert string 'nan' back to actual NaN values
        df[col] = df[col].replace("nan", np.nan)
        
    # 3. Detect invalid values (logical boundary validations)
    logger.info("Performing invalid value detection...")
    
    # Validation constraints based on schema understanding
    # - Age: Must be non-negative and within a realistic student age range (e.g. 15 to 100)
    # - CGPA: Must be between 0.0 and 10.0
    # - Work/Study Hours: Must be non-negative and <= 24 hours per day
    # - Ratings (Academic Pressure, Work Pressure, Study/Job Satisfaction, Financial Stress):
    #   Should be within their expected ranges (e.g. 0 to 5 or 1 to 5)
    
    # Age check
    invalid_age = df[(df["Age"] < 15) | (df["Age"] > 100)]
    if not invalid_age.empty:
        logger.warning(f"Found {len(invalid_age)} rows with invalid Age values. Replacing with NaN.")
        df.loc[invalid_age.index, "Age"] = np.nan
        
    # CGPA check
    invalid_cgpa = df[(df["CGPA"] < 0.0) | (df["CGPA"] > 10.0)]
    if not invalid_cgpa.empty:
        logger.warning(f"Found {len(invalid_cgpa)} rows with invalid CGPA values. Replacing with NaN.")
        df.loc[invalid_cgpa.index, "CGPA"] = np.nan
        
    # Hours check
    invalid_hours = df[(df["Work/Study Hours"] < 0.0) | (df["Work/Study Hours"] > 24.0)]
    if not invalid_hours.empty:
        logger.warning(f"Found {len(invalid_hours)} rows with invalid Work/Study Hours. Replacing with NaN.")
        df.loc[invalid_hours.index, "Work/Study Hours"] = np.nan

    # Ratings boundary check (expected range 0-5)
    rating_cols = ["Academic Pressure", "Work Pressure", "Study Satisfaction", "Job Satisfaction", "Financial Stress"]
    for r_col in rating_cols:
        if r_col in df.columns:
            invalid_ratings = df[(df[r_col] < 0.0) | (df[r_col] > 5.0)]
            if not invalid_ratings.empty:
                logger.warning(f"Found {len(invalid_ratings)} rows with invalid values in rating {r_col}. Replacing with NaN.")
                df.loc[invalid_ratings.index, r_col] = np.nan
                
    logger.info("Invalid value detection and replacement complete.")
    return df


def split_features_and_target(df, logger):
    """Separate the dataset into features X and target y, removing auxiliary columns like id."""
    logger.info("Separating features (X) and target (y)...")
    
    # Check if 'id' is in the dataset and drop it
    cols_to_drop = []
    if "id" in df.columns:
        cols_to_drop.append("id")
        logger.info("Dropping identifier column 'id' from features.")
        
    if "Depression" not in df.columns:
        logger.error("Target column 'Depression' not found in dataset!")
        raise KeyError("Target column 'Depression' is missing.")
        
    y = df["Depression"].astype(int)
    
    # Drop target and identifier columns from X
    cols_to_drop.append("Depression")
    X = df.drop(columns=cols_to_drop)
    
    logger.info(f"Target column 'Depression' extracted. Distribution:\n{y.value_counts()}")
    return X, y


def build_preprocessing_pipeline(numerical_cols, categorical_cols):
    """Build the ColumnTransformer preprocessing pipeline."""
    # Numerical pipeline: Median Imputation + Standard Scaling
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    # Categorical pipeline: Most Frequent Imputation + One-Hot Encoding
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, numerical_cols),
        ("cat", cat_pipeline, categorical_cols)
    ], remainder="drop")
    
    # Set to return pandas DataFrames to retain column names
    preprocessor.set_output(transform="pandas")
    
    return preprocessor


def main():
    # 1. Setup logging
    logger = setup_logging()
    logger.info("Initializing Preprocessing Pipeline...")
    
    # 2. Ensure folders exist
    ensure_directories(logger)
    
    raw_data_path = os.path.join("dataset", "Student Depression Dataset.csv")
    
    try:
        # 3. Load raw dataset
        df_raw = load_raw_data(raw_data_path, logger)
        logger.info(f"Raw shape: {df_raw.shape}")
        
        # Log missing values before cleaning
        missing_before = df_raw.isnull().sum().sum()
        logger.info(f"Total missing values before preprocessing: {missing_before}")
        
        # 4. Clean dataset (dedup, standardize text, detect invalid values)
        df_clean = clean_dataset(df_raw, logger)
        
        # 5. Feature target separation (remove 'id', split X and y)
        X, y = split_features_and_target(df_clean, logger)
        
        # 6. Automatical detection of categorical and numerical features
        num_features = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        logger.info(f"Detected {len(num_features)} numerical features: {num_features}")
        logger.info(f"Detected {len(cat_features)} categorical features: {cat_features}")
        
        # 7. Perform Train-Test Split (80% Train, 20% Test, Stratified)
        logger.info("Performing stratified 80/20 Train-Test split (seed 42)...")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.2, 
            random_state=42, 
            stratify=y
        )
        
        logger.info(f"Train sizes: X_train={X_train_raw.shape}, y_train={y_train.shape}")
        logger.info(f"Test sizes: X_test={X_test_raw.shape}, y_test={y_test.shape}")
        
        # 8. Build preprocessing pipeline
        preprocessor = build_preprocessing_pipeline(num_features, cat_features)
        
        # 9. Fit and transform training data, transform test data
        logger.info("Fitting preprocessing pipeline on training features and transforming data splits...")
        X_train_processed = preprocessor.fit_transform(X_train_raw)
        X_test_processed = preprocessor.transform(X_test_raw)
        
        logger.info(f"Processed training features shape: {X_train_processed.shape}")
        logger.info(f"Processed testing features shape: {X_test_processed.shape}")
        
        # Verify missing values have been handled
        missing_after_train = X_train_processed.isnull().sum().sum()
        missing_after_test = X_test_processed.isnull().sum().sum()
        logger.info(f"Missing values remaining in X_train: {missing_after_train}")
        logger.info(f"Missing values remaining in X_test: {missing_after_test}")
        
        # 10. Save processed dataset splits
        logger.info("Saving preprocessed datasets to disk...")
        x_train_path = os.path.join("dataset", "processed", "X_train.csv")
        x_test_path = os.path.join("dataset", "processed", "X_test.csv")
        y_train_path = os.path.join("dataset", "processed", "y_train.csv")
        y_test_path = os.path.join("dataset", "processed", "y_test.csv")
        
        # Save preprocessed X as CSV, keeping column headers
        X_train_processed.to_csv(x_train_path, index=False)
        X_test_processed.to_csv(x_test_path, index=False)
        
        # Save y as CSV
        y_train.to_csv(y_train_path, index=False, header=True)
        y_test.to_csv(y_test_path, index=False, header=True)
        
        logger.info(f"Successfully saved all split data sets.")
        logger.info(f"  - X_train: {x_train_path}")
        logger.info(f"  - X_test: {x_test_path}")
        logger.info(f"  - y_train: {y_train_path}")
        logger.info(f"  - y_test: {y_test_path}")
        
        # 11. Save the preprocessor pipeline
        preprocessor_path = os.path.join("model", "preprocessor.joblib")
        joblib.dump(preprocessor, preprocessor_path)
        logger.info(f"Successfully serialized and saved preprocessing pipeline object to {preprocessor_path}")
        
        # 12. Final Console Output Summary (as requested by User)
        print("\n" + "=" * 60)
        print("PREPROCESSING PIPELINE SUMMARY")
        print("=" * 60)
        print(f"Dataset shape before preprocessing : {df_raw.shape}")
        print(f"Dataset shape after cleaning      : {df_clean.shape}")
        print(f"Features dimension (after OHE)     : {X_train_processed.shape}")
        print(f"Missing values handled (remaining) : {missing_after_train + missing_after_test}")
        print(f"Categorical columns detected ({len(cat_features)}) : {cat_features}")
        print(f"Numerical columns detected ({len(num_features)})   : {num_features}")
        print(f"Train size                         : {X_train_processed.shape[0]} rows")
        print(f"Test size                          : {X_test_processed.shape[0]} rows")
        print("Target class distribution in Train :")
        for val, count in y_train.value_counts().items():
            lbl = "Depressed (1)" if val == 1 else "No Depression (0)"
            print(f"  - {lbl:18}: {count} ({count/len(y_train)*100:.2f}%)")
        print("Target class distribution in Test  :")
        for val, count in y_test.value_counts().items():
            lbl = "Depressed (1)" if val == 1 else "No Depression (0)"
            print(f"  - {lbl:18}: {count} ({count/len(y_test)*100:.2f}%)")
        print("=" * 60)
        
        logger.info("Preprocessing Pipeline completed successfully.")
        
    except Exception as e:
        logger.exception("An error occurred during preprocessing.")
        raise e


if __name__ == "__main__":
    main()
