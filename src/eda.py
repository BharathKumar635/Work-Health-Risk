"""
Exploratory Data Analysis (EDA) Pipeline
Project: AI-Powered Student Mental Health Risk Assessment System
Dataset: Student Depression Dataset (Kaggle)

This script performs a comprehensive EDA on the dataset, generating
visualization plots and a text-based summary report.
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging configuration
def setup_logging():
    """Configure professional logging for the EDA process."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join("reports", "eda", "eda_pipeline.log"), mode="w")
        ]
    )
    return logging.getLogger("EDA_Pipeline")

# Modern Plot Styling Config
def apply_plot_style():
    """Apply a modern, premium styling aesthetic to matplotlib/seaborn plots."""
    # Use clean whitegrid style
    sns.set_theme(style="whitegrid")
    
    # Custom matplotlib parameters for premium look
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",  # Light grey-blue slate background
        "axes.edgecolor": "#CBD5E1",  # Soft slate border
        "axes.labelcolor": "#1E293B",  # Deep charcoal labels
        "axes.labelsize": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.color": "#475569",      # Muted slate ticks
        "ytick.color": "#475569",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "grid.color": "#E2E8F0",       # Very light slate gridlines
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "sans-serif",
        "figure.titlesize": 16,
        "figure.titleweight": "bold"
    })

# Cohesive Palette Definition
# Modern, Harmonious Color Palette
PALETTE_PRIMARY = ["#4F46E5", "#06B6D4", "#F43F5E", "#10B981", "#F59E0B", "#8B5CF6"]
# Indigo, Cyan, Rose, Emerald, Amber, Violet
sns.set_palette(PALETTE_PRIMARY)


def ensure_directories():
    """Create the necessary report directories if they do not exist."""
    dirs = [
        os.path.join("reports", "eda"),
        os.path.join("reports", "evaluation")
    ]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created directory: {d}")


def load_dataset(file_path, logger):
    """Load dataset from path and return a pandas DataFrame."""
    logger.info(f"Attempting to load dataset from: {file_path}")
    if not os.path.exists(file_path):
        logger.error(f"Dataset file not found at: {file_path}")
        raise FileNotFoundError(f"Missing dataset file: {file_path}")
    
    df = pd.read_csv(file_path)
    logger.info(f"Successfully loaded dataset with shape: {df.shape}")
    return df


def inspect_schema(df, logger):
    """Perform initial inspection of dataset columns, types, and summary info."""
    logger.info("--- Data Schema & Summary Info ---")
    
    # Capture df.info() in a string
    import io
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    logger.info(f"Dataset Info:\n{info_str}")
    
    # Logs head and tail
    logger.info(f"First 5 Rows:\n{df.head().to_string()}")
    logger.info(f"Last 5 Rows:\n{df.tail().to_string()}")
    
    return info_str


def analyze_missing_and_duplicates(df, logger):
    """Analyze missing values and duplicate rows."""
    logger.info("--- Missing Value & Duplicate Row Analysis ---")
    
    # Missing values
    missing_counts = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_df = pd.DataFrame({
        "Missing Count": missing_counts,
        "Percentage (%)": missing_pct
    })
    missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(by="Missing Count", ascending=False)
    
    if len(missing_df) > 0:
        logger.info(f"Features with missing values:\n{missing_df.to_string()}")
    else:
        logger.info("No missing values found in the dataset.")
        
    # Duplicate rows
    duplicate_count = df.duplicated().sum()
    logger.info(f"Number of duplicate rows: {duplicate_count}")
    
    return missing_df, duplicate_count


def analyze_unique_values(df, logger):
    """Count and log unique values for all columns."""
    logger.info("--- Unique Values Counts ---")
    unique_counts = df.nunique()
    logger.info(f"Unique values count per feature:\n{unique_counts.to_string()}")
    return unique_counts


def plot_target_distribution(df, output_dir, logger):
    """Plot the target variable (Depression) distribution."""
    logger.info("Plotting target variable distribution...")
    plt.figure(figsize=(7, 5))
    
    # Calculate counts and percentages
    ax = sns.countplot(
        x="Depression", 
        data=df, 
        palette=["#06B6D4", "#F43F5E"]  # Teal for No (0), Rose for Yes (1)
    )
    
    total = len(df)
    for p in ax.patches:
        height = p.get_height()
        percentage = f"{100 * height / total:.1f}%"
        ax.annotate(
            f"{int(height):,}\n({percentage})", 
            (p.get_x() + p.get_width() / 2., height / 2.0),
            ha="center", va="center", 
            color="white", 
            weight="bold", 
            fontsize=10
        )
        
    plt.title("Distribution of Depression (Target Column)")
    plt.xlabel("Depression Status (0 = No, 1 = Yes)")
    plt.ylabel("Count")
    plt.xticks([0, 1], ["No Depression (0)", "Depressed (1)"])
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "target_distribution.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Saved target distribution plot to {save_path}")


def plot_numerical_distributions(df, output_dir, logger):
    """Plot distributions of numerical features."""
    logger.info("Plotting numerical features distributions...")
    
    # Identify numerical columns (excluding 'id' and 'Depression')
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "id" in num_cols:
        num_cols.remove("id")
    if "Depression" in num_cols:
        num_cols.remove("Depression")
        
    n_features = len(num_cols)
    if n_features == 0:
        logger.warning("No numerical features to plot.")
        return
        
    # Create grid plot
    cols = 3
    rows = (n_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    for i, col in enumerate(num_cols):
        # Drop missing values for histplot
        data_to_plot = df[col].dropna()
        
        # Histplot with KDE
        sns.histplot(
            data_to_plot,
            kde=True,
            ax=axes[i],
            color="#4F46E5",  # Indigo primary
            alpha=0.6,
            bins=20
        )
        axes[i].set_title(f"Distribution of {col}")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Density / Count")
        
    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.suptitle("Numerical Feature Distributions", y=0.99, fontsize=16)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "numerical_distributions.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Saved numerical distributions to {save_path}")


def plot_categorical_distributions(df, output_dir, logger):
    """Plot count plots for categorical columns, handling high cardinality elegantly."""
    logger.info("Plotting categorical features count plots...")
    
    # Identify categorical columns (object type)
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    
    for col in cat_cols:
        unique_vals = df[col].nunique()
        plt.figure(figsize=(10, 6))
        
        # If cardinality is high (e.g. City has 52 unique values, Degree has 28), 
        # plot top 10 and group the rest or just plot the top 12 by count.
        if unique_vals > 12:
            top_cats = df[col].value_counts().head(12).index
            data_subset = df[df[col].isin(top_cats)]
            
            # Horizontal count plot for high cardinality columns to fit labels easily
            sns.countplot(
                y=col, 
                data=data_subset,
                order=top_cats,
                palette="viridis"
            )
            plt.title(f"Top 12 Categories for {col}")
            plt.xlabel("Count")
            plt.ylabel(col)
        else:
            # Vertical count plot for standard columns
            sns.countplot(
                x=col, 
                data=df,
                order=df[col].value_counts().index,
                palette="Set2"
            )
            plt.title(f"Distribution of {col}")
            plt.xlabel(col)
            plt.ylabel("Count")
            plt.xticks(rotation=30, ha="right")
            
        plt.tight_layout()
        
        # Safe filename conversion
        safe_col_name = col.replace(" ", "_").replace("?", "").replace("/", "_")
        save_path = os.path.join(output_dir, f"cat_dist_{safe_col_name}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Saved categorical distribution plot for {col} to {save_path}")


def plot_correlation_heatmap(df, output_dir, logger):
    """Plot correlation heatmap for numerical features."""
    logger.info("Plotting correlation matrix...")
    
    # Get numerical features (excluding 'id')
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "id" in num_cols:
        num_cols.remove("id")
        
    if len(num_cols) <= 1:
        logger.warning("Not enough numerical columns to compute correlations.")
        return
        
    corr_matrix = df[num_cols].corr()
    
    plt.figure(figsize=(10, 8))
    
    # Elegant diverging color palette
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        cmap=cmap, 
        fmt=".2f", 
        linewidths=0.5, 
        vmin=-1, 
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.8}
    )
    
    plt.title("Correlation Matrix (Numerical Features)", pad=20)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "correlation_heatmap.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Saved correlation heatmap to {save_path}")


def plot_pairplot(df, output_dir, logger):
    """Plot pairplot of key numerical columns colored by the target 'Depression'."""
    logger.info("Plotting pairplot...")
    
    # Select key numerical columns to keep pairplot readable and fast
    # Age, CGPA, Academic Pressure, Study Satisfaction, Work/Study Hours
    key_features = ["Age", "CGPA", "Academic Pressure", "Study Satisfaction", "Work/Study Hours", "Depression"]
    
    # Filter features that are actually in the dataframe
    pairplot_features = [feat for feat in key_features if feat in df.columns]
    
    if len(pairplot_features) > 1:
        # Sample the dataframe if too large for speed (e.g. 5,000 samples for high-quality representation)
        sample_df = df[pairplot_features].dropna()
        if len(sample_df) > 5000:
            sample_df = sample_df.sample(5000, random_state=42)
            
        g = sns.pairplot(
            sample_df,
            hue="Depression",
            palette=["#06B6D4", "#F43F5E"],
            corner=True,
            plot_kws={"alpha": 0.4, "s": 15}
        )
        g.fig.suptitle("Pairplot of Key Numerical Features (Hue = Depression)", y=1.02, fontsize=16)
        
        save_path = os.path.join(output_dir, "pairplot.png")
        g.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Saved pairplot to {save_path}")
    else:
        logger.warning("Not enough key features to plot a pairplot.")


def plot_outliers(df, output_dir, logger):
    """Generate boxplots for numerical features to highlight outliers."""
    logger.info("Plotting outliers boxplots...")
    
    # Get numerical features (excluding 'id' and 'Depression')
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "id" in num_cols:
        num_cols.remove("id")
    if "Depression" in num_cols:
        num_cols.remove("Depression")
        
    n_features = len(num_cols)
    if n_features == 0:
        logger.warning("No numerical features for outlier boxplots.")
        return
        
    cols = 3
    rows = (n_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    for i, col in enumerate(num_cols):
        sns.boxplot(
            y=df[col].dropna(),
            ax=axes[i],
            color="#8B5CF6",  # Violet for outliers
            width=0.4
        )
        axes[i].set_title(f"Outlier Analysis: {col}")
        axes[i].set_ylabel(col)
        
    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.suptitle("Outlier Boxplots for Numerical Features", y=0.99, fontsize=16)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "outlier_boxplots.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Saved outlier boxplots to {save_path}")


def generate_summary_report(df, missing_df, duplicate_count, unique_counts, output_dir, logger):
    """Write text-based summary of dataset stats to eda_summary.txt."""
    logger.info("Generating text-based summary report...")
    summary_path = os.path.join(output_dir, "eda_summary.txt")
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "id" in num_cols:
        num_cols.remove("id")
    if "Depression" in num_cols:
        num_cols.remove("Depression")
        
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    
    # Calculate depression distribution percentages
    target_counts = df["Depression"].value_counts()
    target_pcts = df["Depression"].value_counts(normalize=True) * 100
    
    report_content = []
    report_content.append("=" * 60)
    report_content.append("STUDENT DEPRESSION DATASET - EXPLORATORY DATA ANALYSIS SUMMARY")
    report_content.append("=" * 60)
    report_content.append(f"Total Rows: {df.shape[0]}")
    report_content.append(f"Total Columns: {df.shape[1]}")
    report_content.append("\n" + "-" * 40)
    report_content.append("COLUMN DATA TYPES")
    report_content.append("-" * 40)
    for col, dtype in df.dtypes.items():
        report_content.append(f"{col:38} | {str(dtype)}")
        
    report_content.append("\n" + "-" * 40)
    report_content.append("MISSING VALUES ANALYSIS")
    report_content.append("-" * 40)
    if len(missing_df) > 0:
        report_content.append(missing_df.to_string())
    else:
        report_content.append("No missing values detected in the entire dataset.")
        
    report_content.append("\n" + "-" * 40)
    report_content.append("DUPLICATE ROWS ANALYSIS")
    report_content.append("-" * 40)
    report_content.append(f"Number of duplicate rows: {duplicate_count}")
    report_content.append(f"Duplicate Row Percentage: {(duplicate_count/len(df))*100:.2f}%")
    
    report_content.append("\n" + "-" * 40)
    report_content.append("TARGET VARIABLE DISTRIBUTION (Depression)")
    report_content.append("-" * 40)
    for val in target_counts.index:
        status = "Depressed" if val == 1 else "No Depression"
        report_content.append(f"{status:15} | Count: {target_counts[val]:5} | Percentage: {target_pcts[val]:.2f}%")
        
    report_content.append("\n" + "-" * 40)
    report_content.append("NUMERICAL FEATURES STATISTICAL SUMMARY")
    report_content.append("-" * 40)
    # Exclude ID
    desc_df = df[num_cols].describe().T
    report_content.append(desc_df.to_string())
    
    report_content.append("\n" + "-" * 40)
    report_content.append("CATEGORICAL FEATURES CARDINALITY SUMMARY")
    report_content.append("-" * 40)
    for col in cat_cols:
        report_content.append(f"Feature: {col:30} | Unique Categories: {unique_counts[col]:3}")
        
    report_content.append("\n" + "=" * 60)
    report_content.append("KEY FINDINGS & OUTLIERS")
    report_content.append("=" * 60)
    # Highlight missing values or duplicates if present
    if len(missing_df) > 0:
        report_content.append("[INFO] Missing values present. Cleaning will be required.")
    if duplicate_count > 0:
        report_content.append(f"[INFO] Duplicate entries detected ({duplicate_count} rows). Deduplication is required.")
        
    # Analyze outliers based on describe interquartile range (IQR)
    outliers_detected = []
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        col_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        if len(col_outliers) > 0:
            outliers_detected.append(f" - {col}: {len(col_outliers)} potential outliers detected (outside range {lower_bound:.2f} to {upper_bound:.2f}).")
            
    if outliers_detected:
        report_content.append("[INFO] Outliers detected:")
        report_content.extend(outliers_detected)
    else:
        report_content.append("[INFO] No statistical outliers found using the 1.5*IQR rule.")
        
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_content))
        
    logger.info(f"Summary report written to: {summary_path}")


def main():
    # Setup folders
    ensure_directories()
    
    # Setup logging
    logger = setup_logging()
    logger.info("Initializing Exploratory Data Analysis (EDA) Pipeline...")
    
    # Apply plot styles
    apply_plot_style()
    
    # Define dataset path
    dataset_path = os.path.join("dataset", "Student Depression Dataset.csv")
    output_dir = os.path.join("reports", "eda")
    
    try:
        # 1. Dataset loading
        df = load_dataset(dataset_path, logger)
        
        # 2. Dataset information, 3. Shape, 4. Data types, 5. First 5 rows, 6. Last 5 rows
        inspect_schema(df, logger)
        
        # 7. Missing value analysis, 8. Duplicate row analysis
        missing_df, duplicate_count = analyze_missing_and_duplicates(df, logger)
        
        # 9. Unique values
        unique_counts = analyze_unique_values(df, logger)
        
        # 10. Target variable distribution
        plot_target_distribution(df, output_dir, logger)
        
        # 11. Numerical feature distributions
        plot_numerical_distributions(df, output_dir, logger)
        
        # 12. Countplots for categorical columns
        plot_categorical_distributions(df, output_dir, logger)
        
        # 13. Correlation heatmap
        plot_correlation_heatmap(df, output_dir, logger)
        
        # 14. Pairplot
        plot_pairplot(df, output_dir, logger)
        
        # 15. Outlier detection
        plot_outliers(df, output_dir, logger)
        
        # 16. Summary report
        generate_summary_report(df, missing_df, duplicate_count, unique_counts, output_dir, logger)
        
        logger.info("EDA Pipeline completed successfully. All charts and reports have been generated.")
        
    except Exception as e:
        logger.exception("An error occurred during the EDA pipeline execution.")
        raise e


if __name__ == "__main__":
    main()
