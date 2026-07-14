"""
Model Training & Evaluation Pipeline
Project: AI-Powered Student Mental Health Risk Assessment System
Dataset: Student Depression Dataset (Kaggle)

This script loads preprocessed train/test datasets, compares multiple classifiers
(Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, and XGBoost),
performs hyperparameter tuning, validates the best model using Stratified CV,
saves evaluation metrics and charts, and serializes the complete inference pipeline.
"""

import os
import time
import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

try:
    from src.inference_preprocessor import ProcessedFeatureAdapter
except ModuleNotFoundError:
    from inference_preprocessor import ProcessedFeatureAdapter

# Attempt XGBoost import
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False


def setup_logging():
    """Configure professional logging for the training process."""
    eval_dir = os.path.join("reports", "evaluation")
    if not os.path.exists(eval_dir):
        os.makedirs(eval_dir)
        
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(eval_dir, "model_training.log"), mode="w")
        ]
    )
    return logging.getLogger("ModelTraining")


def load_processed_data(logger):
    """Load the preprocessed train and test data splits."""
    logger.info("Loading preprocessed dataset splits...")
    
    x_train_path = os.path.join("dataset", "processed", "X_train.csv")
    x_test_path = os.path.join("dataset", "processed", "X_test.csv")
    y_train_path = os.path.join("dataset", "processed", "y_train.csv")
    y_test_path = os.path.join("dataset", "processed", "y_test.csv")
    
    # Verify existences
    for path in [x_train_path, x_test_path, y_train_path, y_test_path]:
        if not os.path.exists(path):
            logger.error(f"Processed file not found at {path}. Please run preprocess.py first.")
            raise FileNotFoundError(f"Missing processed data file: {path}")
            
    X_train = pd.read_csv(x_train_path)
    X_test = pd.read_csv(x_test_path)
    y_train = pd.read_csv(y_train_path).squeeze()  # Convert to Series
    y_test = pd.read_csv(y_test_path).squeeze()
    
    logger.info(f"Loaded training data: {X_train.shape}, testing data: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def build_fallback_preprocessor(X_train, logger):
    """Build a raw-input adapter from the processed training feature layout."""
    numeric_stats = {}
    for column in X_train.columns:
        if column.startswith("num__"):
            numeric_stats[column] = {
                "min": float(X_train[column].min()),
                "max": float(X_train[column].max()),
            }

    logger.warning(
        "model/preprocessor.joblib is missing. Using a fallback adapter built "
        "from processed feature columns."
    )
    return ProcessedFeatureAdapter(
        output_columns=X_train.columns.tolist(),
        numeric_stats=numeric_stats,
    )


def load_preprocessor(X_train, logger):
    """Load the serialized preprocessing pipeline."""
    preprocessor_path = os.path.join("model", "preprocessor.joblib")
    if not os.path.exists(preprocessor_path):
        return build_fallback_preprocessor(X_train, logger)
        
    preprocessor = joblib.load(preprocessor_path)
    logger.info("Successfully loaded preprocessor pipeline.")
    return preprocessor


def get_base_models(logger):
    """Return dictionary of base models initialized with random_state=42."""
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        # Configure SVM with max_iter and cache_size to control CPU overhead
        "Support Vector Machine": SVC(probability=True, random_state=42, max_iter=1000, cache_size=1000)
    }
    
    if XGB_AVAILABLE:
        logger.info("XGBoost is available. Adding to comparisons list.")
        models["XGBoost"] = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric="logloss")
    else:
        logger.info("XGBoost is not installed. Skipping gracefully.")
        
    return models


def evaluate_models(models, X_train, X_test, y_train, y_test, output_dir, logger):
    """Train models and collect evaluation metrics and visualization charts."""
    logger.info("--- Beginning Baseline Model Evaluations ---")
    results = []
    roc_curves_data = {}
    
    sns.set_theme(style="whitegrid")
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        
        # Track training time
        start_train = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_train
        
        # Track prediction time
        start_pred = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start_pred
        
        # Predict probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = y_pred
            
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        
        logger.info(f"[{name}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        logger.info(f"[{name}] Train Time: {train_time:.3f}s | Predict Time: {pred_time:.4f}s")
        
        # Store results
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": auc,
            "Training Time (s)": train_time,
            "Prediction Time (s)": pred_time,
            "object": model  # Reference to fitted object
        })
        
        # Save ROC Curve variables
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_curves_data[name] = (fpr, tpr, auc)
        
        # Plot Confusion Matrix
        plt.figure(figsize=(6, 5))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title(f"Confusion Matrix: {name}")
        plt.ylabel("Actual Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        cm_path = os.path.join(output_dir, f"confusion_matrix_{name.replace(' ', '_').lower()}.png")
        plt.savefig(cm_path, dpi=150)
        plt.close()
        
    df_results = pd.DataFrame(results)
    
    # Save comparison charts
    plot_comparisons(df_results, output_dir, logger)
    plot_joint_roc_curves(roc_curves_data, output_dir, logger)
    
    return df_results


def plot_comparisons(df_results, output_dir, logger):
    """Generate bar chart comparisons for Accuracy, Precision, Recall, and F1 Score."""
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    colors = ["#4F46E5", "#06B6D4", "#F43F5E", "#10B981"]  # Indigo, Cyan, Rose, Emerald
    
    for i, metric in enumerate(metrics):
        sns.barplot(
            x="Model", 
            y=metric, 
            data=df_results, 
            ax=axes[i], 
            palette="viridis",
            hue="Model",
            legend=False
        )
        axes[i].set_title(f"{metric} Comparison", fontweight="bold")
        axes[i].set_ylim(0.0, 1.05)
        axes[i].set_ylabel(metric)
        axes[i].set_xlabel("")
        # Rotate labels
        axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=20, ha="right")
        
        # Put values on top of the bars
        for p in axes[i].patches:
            height = p.get_height()
            axes[i].annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2., height),
                ha="center", va="bottom",
                fontsize=9, fontweight="bold",
                xytext=(0, 3), textcoords="offset points"
            )
            
    plt.suptitle("Model Evaluation Performance Comparison", y=0.99, fontsize=16, fontweight="bold")
    plt.tight_layout()
    comp_path = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(comp_path, dpi=150)
    plt.close()
    
    # Also save separate files for each metric as required
    for metric, color in zip(metrics, colors):
        plt.figure(figsize=(8, 5))
        ax = sns.barplot(
            x="Model",
            y=metric,
            data=df_results,
            color=color
        )
        plt.title(f"Model Comparison: {metric}", fontsize=13, fontweight="bold")
        plt.ylim(0.0, 1.05)
        plt.ylabel(metric)
        plt.xlabel("Model")
        plt.xticks(rotation=20, ha="right")
        
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(
                f"{height:.4f}",
                (p.get_x() + p.get_width() / 2., height),
                ha="center", va="bottom",
                fontsize=10, fontweight="bold",
                xytext=(0, 2), textcoords="offset points"
            )
        plt.tight_layout()
        metric_path = os.path.join(output_dir, f"metric_compare_{metric.replace(' ', '_').lower()}.png")
        plt.savefig(metric_path, dpi=150)
        plt.close()
        
    logger.info(f"Saved model comparison charts to {output_dir}")


def plot_joint_roc_curves(roc_curves_data, output_dir, logger):
    """Plot joint ROC curve for all trained classifiers."""
    plt.figure(figsize=(10, 8))
    
    for name, (fpr, tpr, auc) in roc_curves_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", lw=2)
        
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    roc_path = os.path.join(output_dir, "roc_curves_comparison.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    logger.info(f"Saved ROC curves plot to {roc_path}")


def select_best_model(df_results, logger):
    """
    Select best model using the criteria:
    1. Highest F1 Score.
    2. If F1 Scores are similar (difference < 0.01), choose the one with the highest ROC-AUC.
    """
    logger.info("--- Selecting Best Base Model ---")
    
    # Sort models by F1 Score descending
    df_sorted = df_results.sort_values(by="F1 Score", ascending=False).reset_index(drop=True)
    best_row = df_sorted.iloc[0]
    
    best_name = best_row["Model"]
    best_f1 = best_row["F1 Score"]
    best_auc = best_row["ROC-AUC"]
    best_obj = best_row["object"]
    reason = f"Selected '{best_name}' because it achieved the highest F1 Score ({best_f1:.4f})."
    
    # Check if second place has a similar F1 score (difference < 0.01)
    if len(df_sorted) > 1:
        second_row = df_sorted.iloc[1]
        f1_diff = best_f1 - second_row["F1 Score"]
        
        if f1_diff < 0.01:
            logger.info(f"F1 Score difference between '{best_name}' and '{second_row['Model']}' is {f1_diff:.4f} (< 0.01). Breaking tie with ROC-AUC.")
            if second_row["ROC-AUC"] > best_auc:
                best_name = second_row["Model"]
                best_f1 = second_row["F1 Score"]
                best_auc = second_row["ROC-AUC"]
                best_obj = second_row["object"]
                reason = (f"Selected '{best_name}' because its F1 Score ({best_f1:.4f}) is within 0.01 of the top score, "
                          f"and it has a superior ROC-AUC score ({best_auc:.4f} vs {best_row['ROC-AUC']:.4f}).")
                          
    logger.info(f"Best Base Model Selected: {best_name}")
    logger.info(f"Selection Reason: {reason}")
    
    return best_name, best_obj, reason


def tune_model(name, model, X_train, X_test, y_train, y_test, logger):
    """Perform GridSearchCV hyperparameter tuning for Random Forest or Gradient Boosting."""
    logger.info(f"--- Hyperparameter Tuning for {name} ---")
    
    # Define small search grids
    param_grids = {
        "Random Forest": {
            "n_estimators": [50, 100],
            "max_depth": [5, 10],
            "min_samples_split": [2, 5]
        },
        "Gradient Boosting": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5]
        }
    }
    
    grid = param_grids.get(name)
    if not grid:
        logger.warning(f"No grid configuration found for {name}. Skipping tuning.")
        return model, None
        
    logger.info(f"Running GridSearchCV with grid: {grid}")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )
    
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    tuning_time = time.time() - start_time
    
    best_tuned_model = grid_search.best_estimator_
    logger.info(f"Tuning complete in {tuning_time:.2f}s. Best parameters: {grid_search.best_params_}")
    
    # Compare untuned vs tuned on test set
    y_pred_base = model.predict(X_test)
    y_pred_tuned = best_tuned_model.predict(X_test)
    
    f1_base = f1_score(y_test, y_pred_base, zero_division=0)
    f1_tuned = f1_score(y_test, y_pred_tuned, zero_division=0)
    
    acc_base = accuracy_score(y_test, y_pred_base)
    acc_tuned = accuracy_score(y_test, y_pred_tuned)
    
    logger.info(f"[{name} Tuning Results]")
    logger.info(f"  Base  -> F1: {f1_base:.4f} | Accuracy: {acc_base:.4f}")
    logger.info(f"  Tuned -> F1: {f1_tuned:.4f} | Accuracy: {acc_tuned:.4f}")
    
    tuned_perf = {
        "F1 (Base)": f1_base,
        "F1 (Tuned)": f1_tuned,
        "Acc (Base)": acc_base,
        "Acc (Tuned)": acc_tuned,
        "Best Params": grid_search.best_params_
    }
    
    return best_tuned_model, tuned_perf


def perform_cross_validation(name, model, X, y, logger):
    """Run 5-Fold Stratified Cross Validation on the final selected model."""
    logger.info(f"--- Running 5-Fold Stratified CV on {name} ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    mean_score = scores.mean()
    std_score = scores.std()
    
    logger.info(f"CV Accuracy Scores: {scores}")
    logger.info(f"Mean Accuracy: {mean_score:.4f} (Std Dev: {std_score:.4f})")
    
    return mean_score, std_score


def plot_feature_importance(name, model, X, y, output_dir, logger):
    """Generate and save feature importance chart. Falls back to permutation importance if necessary."""
    logger.info(f"--- Generating Feature Importance for {name} ---")
    
    features = X.columns.tolist()
    importance_scores = None
    method = ""
    
    # 1. Check if model has feature_importances_ (Trees/Ensembles/XGBoost)
    if hasattr(model, "feature_importances_"):
        importance_scores = model.feature_importances_
        method = "Feature Importances (MDI)"
    # 2. Check if model has coefficients (Logistic Regression)
    elif hasattr(model, "coef_"):
        importance_scores = np.abs(model.coef_[0])
        method = "Coefficient Magnitudes"
    # 3. Fall back to Permutation Importance (SVM / kernels)
    else:
        logger.info(f"{name} does not support native feature importance. Falling back to Permutation Importance...")
        # Restrict samples to 1000 if test set is very large for speed
        X_sample = X
        y_sample = y
        if len(X) > 2000:
            X_sample = X.sample(2000, random_state=42)
            y_sample = y.loc[X_sample.index]
            
        perm = permutation_importance(model, X_sample, y_sample, scoring="f1", n_repeats=5, random_state=42, n_jobs=-1)
        importance_scores = perm.importances_mean
        method = "Permutation Importance (F1 Score)"
        
    # Plot top 15 features to avoid cluttering
    df_imp = pd.DataFrame({
        "Feature": features,
        "Importance": importance_scores
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    
    # Keep top 15
    df_imp_top = df_imp.head(15)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x="Importance",
        y="Feature",
        data=df_imp_top,
        palette="viridis",
        hue="Feature",
        legend=False
    )
    plt.title(f"Top 15 Feature Importances ({name}) - {method}", fontsize=13, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    
    imp_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(imp_path, dpi=150)
    plt.close()
    logger.info(f"Saved feature importance plot to {imp_path}")


def save_final_reports(best_name, best_model, X_test, y_test, df_results, reason, cv_mean, cv_std, output_dir, logger):
    """Save final test classification reports and comparative statistics files."""
    # 1. Save model_results.csv
    # Drop the model objects column first to save clean CSV
    df_csv = df_results.drop(columns=["object"])
    csv_path = os.path.join(output_dir, "model_results.csv")
    df_csv.to_csv(csv_path, index=False)
    logger.info(f"Saved comparative model results to {csv_path}")
    
    # 2. Save classification_report.txt
    y_pred = best_model.predict(X_test)
    class_rep = classification_report(y_test, y_pred, target_names=["Not Depressed", "Depressed"])
    
    report_content = []
    report_content.append("=" * 60)
    report_content.append("STUDENT DEPRESSION PREDICTION - MODEL TRAINING REPORT")
    report_content.append("=" * 60)
    report_content.append(f"Best Selected Model : {best_name}")
    report_content.append(f"Selection Reason    : {reason}")
    report_content.append(f"5-Fold CV Accuracy  : {cv_mean:.4f} (±{cv_std:.4f})")
    
    report_content.append("\n" + "-" * 40)
    report_content.append("TEST SET PERFORMANCE METRICS")
    report_content.append("-" * 40)
    
    # Extract metrics for best model
    best_metrics = df_csv[df_csv["Model"] == best_name].iloc[0]
    report_content.append(f"Accuracy  : {best_metrics['Accuracy']:.4f}")
    report_content.append(f"Precision : {best_metrics['Precision']:.4f}")
    report_content.append(f"Recall    : {best_metrics['Recall']:.4f}")
    report_content.append(f"F1 Score  : {best_metrics['F1 Score']:.4f}")
    report_content.append(f"ROC-AUC   : {best_metrics['ROC-AUC']:.4f}")
    
    report_content.append("\n" + "-" * 40)
    report_content.append("CLASSIFICATION REPORT")
    report_content.append("-" * 40)
    report_content.append(class_rep)
    
    report_content.append("\n" + "-" * 40)
    report_content.append("ALL COMPARED MODELS RANKED BY F1")
    report_content.append("-" * 40)
    df_ranked = df_csv.sort_values(by="F1 Score", ascending=False).reset_index(drop=True)
    report_content.append(df_ranked.to_string())
    
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_content))
        
    logger.info(f"Saved best model classification report to {report_path}")


def main():
    # 1. Setup logging
    logger = setup_logging()
    logger.info("Initializing Model Training & Evaluation Pipeline...")
    
    eval_dir = os.path.join("reports", "evaluation")
    model_dir = "model"
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        # 2. Load preprocessed datasets
        X_train, X_test, y_train, y_test = load_processed_data(logger)
        
        # 3. Load preprocessor, or build a fallback adapter from processed data
        preprocessor = load_preprocessor(X_train, logger)
        
        # 4. Fetch base models to evaluate
        base_models = get_base_models(logger)
        
        # 5. Train and evaluate all base models
        df_results = evaluate_models(base_models, X_train, X_test, y_train, y_test, eval_dir, logger)
        
        # 6. Select the best base model
        best_name, best_model, selection_reason = select_best_model(df_results, logger)
        
        # 7. Perform GridSearchCV hyperparameter tuning on Random Forest and Gradient Boosting
        tuned_models = {}
        tuning_performances = {}
        
        # Tune Random Forest
        rf_tuned_obj, rf_tuned_perf = tune_model(
            "Random Forest", 
            base_models["Random Forest"], 
            X_train, X_test, y_train, y_test, 
            logger
        )
        tuned_models["Random Forest"] = rf_tuned_obj
        tuning_performances["Random Forest"] = rf_tuned_perf
        
        # Tune Gradient Boosting
        gb_tuned_obj, gb_tuned_perf = tune_model(
            "Gradient Boosting", 
            base_models["Gradient Boosting"], 
            X_train, X_test, y_train, y_test, 
            logger
        )
        tuned_models["Gradient Boosting"] = gb_tuned_obj
        tuning_performances["Gradient Boosting"] = gb_tuned_perf
        
        # 8. Check if hyperparameter tuning has produced a better model than our current best_model
        # We check both tuned Random Forest and tuned Gradient Boosting
        final_best_name = best_name
        final_best_model = best_model
        
        for t_name in ["Random Forest", "Gradient Boosting"]:
            t_perf = tuning_performances[t_name]
            if t_perf:
                f1_tuned = t_perf["F1 (Tuned)"]
                # Get current F1 of the overall best model
                current_best_f1 = df_results[df_results["Model"] == final_best_name]["F1 Score"].values[0]
                
                # Check F1 score improvement
                if f1_tuned > current_best_f1:
                    logger.info(f"Tuned {t_name} (F1: {f1_tuned:.4f}) outperforms current best model {final_best_name} (F1: {current_best_f1:.4f}).")
                    final_best_name = f"Tuned {t_name}"
                    final_best_model = tuned_models[t_name]
                    selection_reason = f"Selected '{final_best_name}' because hyperparameter tuning yielded F1 Score improvement ({f1_tuned:.4f})."
                elif abs(f1_tuned - current_best_f1) < 0.01:
                    # Break tie with ROC-AUC if F1s are similar
                    # Predict probabilities for tuned
                    tuned_proba = tuned_models[t_name].predict_proba(X_test)[:, 1]
                    auc_tuned = roc_auc_score(y_test, tuned_proba)
                    current_best_auc = df_results[df_results["Model"] == final_best_name]["ROC-AUC"].values[0]
                    
                    if auc_tuned > current_best_auc:
                        logger.info(f"Tuned {t_name} (F1: {f1_tuned:.4f}, AUC: {auc_tuned:.4f}) tie-breaks current best model {final_best_name} (F1: {current_best_f1:.4f}, AUC: {current_best_auc:.4f}).")
                        final_best_name = f"Tuned {t_name}"
                        final_best_model = tuned_models[t_name]
                        selection_reason = (f"Selected '{final_best_name}' because hyperparameter tuning yielded F1 Score within 0.01 "
                                            f"and superior ROC-AUC score ({auc_tuned:.4f}).")
        
        logger.info(f"Final Selected Model for production: {final_best_name}")
        
        # 9. Perform 5-Fold Stratified CV on the final selected model
        cv_mean, cv_std = perform_cross_validation(final_best_name, final_best_model, X_train, y_train, logger)
        
        # 10. Generate and save feature importance plot
        plot_feature_importance(final_best_name, final_best_model, X_test, y_test, eval_dir, logger)
        
        # 11. Save final reports
        save_final_reports(
            final_best_name, final_best_model, X_test, y_test, 
            df_results, selection_reason, cv_mean, cv_std, 
            eval_dir, logger
        )
        
        # 12. Pipeline Wrapping & Saving (Preprocessor + Model)
        # We wrap them in a unified Pipeline so inference on raw inputs is self-contained.
        logger.info("Wrapping preprocessing pipeline and final classifier into a unified pipeline...")
        best_pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", final_best_model)
        ])
        
        best_model_path = os.path.join(model_dir, "best_model.joblib")
        preprocessor_path = os.path.join(model_dir, "preprocessor.joblib")
        joblib.dump(best_pipeline, best_model_path)
        joblib.dump(preprocessor, preprocessor_path)
        logger.info(f"Saved complete inference pipeline package to: {best_model_path}")
        logger.info(f"Saved inference preprocessor package to: {preprocessor_path}")
        
        # 13. Print final comparison summary table to console
        df_display = df_results.copy().drop(columns=["object"])
        
        # Add CV score to display df if matched
        print("\n" + "=" * 80)
        print("BASELINE MODEL COMPARISON SUMMARY")
        print("=" * 80)
        print(df_display.to_string(index=False))
        print("=" * 80)
        
        print("\n" + "=" * 80)
        print("TUNING RESULTS COMPARISON")
        print("=" * 80)
        for name in ["Random Forest", "Gradient Boosting"]:
            perf = tuning_performances[name]
            if perf:
                print(f"Model: {name}")
                print(f"  - Untuned F1: {perf['F1 (Base)']:.4f}  |  Tuned F1: {perf['F1 (Tuned)']:.4f}")
                print(f"  - Untuned Acc: {perf['Acc (Base)']:.4f} |  Tuned Acc: {perf['Acc (Tuned)']:.4f}")
                print(f"  - Best Parameters found: {perf['Best Params']}")
                print("-" * 50)
        print("=" * 80)
        
        print("\n" + "=" * 80)
        print("PRODUCTION MODEL SELECTED")
        print("=" * 80)
        print(f"Model Name        : {final_best_name}")
        print(f"5-Fold CV Accuracy: {cv_mean:.4f} (±{cv_std:.4f})")
        print(f"Selection Reason  : {selection_reason}")
        print("=" * 80 + "\n")
        
        logger.info("Model Training & Evaluation Pipeline completed successfully.")
        
    except Exception as e:
        logger.exception("An error occurred during model training and evaluation.")
        raise e


if __name__ == "__main__":
    main()
